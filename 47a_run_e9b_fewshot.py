#!/usr/bin/env python3
"""
Phase 4 Step 47a (3-GPU Parallel): Complete Few-Shot Learning Curve for Frozen DisorderNet-Encode (E9b_lam0p3)
at {5%, 10%, 25%, 50%} training labels x 3 seeds (42, 123, 2026).

Uses the 100% BIT-IDENTICAL training, leakage-group subsampling (`rng(10000 + seed)`),
optimizer (`enc lr=1e-4, head lr=5e-4`), loss, and `val_loss` early-stopping protocol
of `22_train_eval_flex_te.py` so `E9b_lam0p3` is strictly apples-to-apples comparable with
`E1_flex` (From scratch), `E6` (Ordered SSL), and `E7` (Disordered SSL).

Saves checkpoints & predictions to:
  `/data/disorderGNN/phase2/thermal_expansion/phase3_e9_runs/E9b_lam0p3_fewshot/frac_{005,010,025,050}/seed_{42,123,2026}/`
and ensemble report to:
  `/data/disorderGNN/phase2/thermal_expansion/phase3_e9_fewshot_report.json`
"""

import json
import math
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from importlib.machinery import SourceFileLoader
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader

from disnet.data import DynamicEdgeBatchSampler
from disnet.flex_models import FlexThermalExpansionModel
from disnet.te_models import SCALE_MK, TEGraphStore, ThermalExpansionDataset

ROOT = Path("/data/disorderGNN")
TE_DIR = ROOT / "phase2/thermal_expansion"
PRE_CKPT = ROOT / "frozen_models/DisorderNet-Encode/e9b_lam0p3_seed42.pt"
OUT_ROOT = TE_DIR / "phase3_e9_runs/E9b_lam0p3_fewshot"
FRACS = [0.05, 0.10, 0.25, 0.50]
SEEDS = [42, 123, 2026]


def run_seed_worker(args):
    seed, gpu = args
    m22 = SourceFileLoader("m22", str(ROOT / "22_train_eval_flex_te.py")).load_module()
    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")

    df = pq.read_table(TE_DIR / "te_index.parquet").to_pandas()
    store = TEGraphStore(TE_DIR / "te_graphs.npz")
    s_df = pq.read_table(TE_DIR / "sealed_csd2025/sealed_index.parquet").to_pandas()
    s_store = TEGraphStore(TE_DIR / "sealed_csd2025/sealed_graphs.npz")
    f_df = pq.read_table(TE_DIR / "fresh_pre2021_holdout/fresh_index.parquet").to_pandas()
    f_store = TEGraphStore(TE_DIR / "fresh_pre2021_holdout/fresh_graphs.npz")

    df_tr_full = df[df["split"] == "train"].reset_index(drop=True)
    df_va = df[df["split"] == "val"].reset_index(drop=True)
    df_go = df[df["split"] == "gold_best210"].reset_index(drop=True)

    ds_va = ThermalExpansionDataset(df_va, store, use_tier_weights=True)
    va_sampler = DynamicEdgeBatchSampler(ds_va.edge_counts, max_edges=180000, max_batch_size=64, shuffle=False, seed=0)
    va_loader = DataLoader(ds_va, batch_sampler=va_sampler, num_workers=2, collate_fn=ds_va.collate, pin_memory=True)

    for frac in FRACS:
        ftag = f"frac_{int(round(frac * 100)):03d}"
        out_dir = OUT_ROOT / ftag / f"seed_{seed}"
        out_dir.mkdir(parents=True, exist_ok=True)
        best_path = out_dir / "best_model.pt"
        sum_path = out_dir / "run_summary.json"
        if sum_path.exists() and (out_dir / "preds_sealed_csd2025.npz").exists():
            print(f"  [SKIP] E9b {ftag} s{seed} already done", flush=True)
            continue

        t0 = time.time()
        m22.seed_everything(seed)
        df_tr = m22.subsample_train_by_group(df_tr_full, frac, seed)

        model = FlexThermalExpansionModel(hidden_dim=128, num_layers=4, num_rbf=32, cutoff=6.0, tensor_channels=64, dropout=0.1)
        model.load_pretrained_encoder(PRE_CKPT, freeze=False)
        model = model.to(device)

        enc_p = list(model.encoder.parameters())
        enc_ids = {id(p) for p in enc_p}
        head_p = [p for p in model.parameters() if id(p) not in enc_ids]
        optimizer = torch.optim.AdamW([
            {"params": enc_p, "lr": 1e-4, "weight_decay": 1e-4},
            {"params": head_p, "lr": 5e-4, "weight_decay": 1e-4},
        ])

        epochs, patience, warmup = 120, 20, 5
        def lr_lambda(ep):
            if ep < warmup:
                return float(ep + 1) / float(warmup)
            prog = float(ep - warmup) / max(1.0, float(epochs - warmup))
            return max(0.02, 0.5 * (1.0 + math.cos(math.pi * prog)))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        ds_tr = ThermalExpansionDataset(df_tr, store, use_tier_weights=True)
        best_va, best_ep, no_imp = float("inf"), 0, 0

        for ep in range(1, epochs + 1):
            model.train()
            tr_sampler = DynamicEdgeBatchSampler(ds_tr.edge_counts, max_edges=180000, max_batch_size=64, shuffle=True, seed=seed * 1000 + ep)
            tr_loader = DataLoader(ds_tr, batch_sampler=tr_sampler, num_workers=2, collate_fn=ds_tr.collate, pin_memory=True)
            for batch in tr_loader:
                b_dev = m22.move_batch(batch, device)
                optimizer.zero_grad(set_to_none=True)
                sc_h, ten_h = model(b_dev)
                loss, _, _ = m22.compute_batch_loss(sc_h, ten_h, b_dev)
                if not torch.isfinite(loss):
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()

            model.eval()
            va_sum, va_n = 0.0, 0
            with torch.no_grad():
                for batch in va_loader:
                    bs = batch["batch_size"]
                    b_dev = m22.move_batch(batch, device)
                    sc_h, ten_h = model(b_dev)
                    loss, _, _ = m22.compute_batch_loss(sc_h, ten_h, b_dev)
                    va_sum += float(loss.item()) * bs
                    va_n += bs
            va_l = va_sum / max(1, va_n)
            if va_l < best_va - 1e-5:
                best_va, best_ep, no_imp = va_l, ep, 0
                torch.save({"epoch": ep, "val_loss": va_l, "model_state_dict": model.state_dict()}, best_path)
            else:
                no_imp += 1
                if no_imp >= patience:
                    break

        ckpt = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])

        eval_out = {}
        for sp_name, sp_df, sp_store in [
            ("val", df_va, store),
            ("gold_best210", df_go, store),
            ("sealed_csd2025", s_df, s_store),
            ("fresh_pre2021_holdout", f_df, f_store),
        ]:
            p_sc, p_ten, gt_ten = m22.predict_split(model, sp_df, sp_store, device)
            np.savez_compressed(
                out_dir / f"preds_{sp_name}.npz",
                sample_id=sp_df["sample_id"].to_numpy(dtype=str),
                pred_scalars=p_sc,
                pred_tensor=p_ten,
                gt_tensor=gt_ten,
            )
            eval_out[sp_name] = m22.compute_full_te_metrics(sp_df, p_sc, p_ten, gt_ten)

        summary = {
            "model": "E9b_lam0p3",
            "frac": frac,
            "n_train": int(len(df_tr)),
            "seed": seed,
            "best_epoch": best_ep,
            "best_val_loss": round(float(best_va), 5),
            "elapsed_seconds": round(time.time() - t0, 2),
            **eval_out,
        }
        sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"  [E9b {ftag} s{seed} gpu{gpu}] ({time.time()-t0:.0f}s, ep={best_ep:02d}) "
            f"VAL={eval_out['val']['alpha_V']['mae']:.2f} | "
            f"GOLD210={eval_out['gold_best210']['alpha_V']['mae']:.2f} | "
            f"SEALED192={eval_out['sealed_csd2025']['alpha_V']['mae']:.2f} | "
            f"FRESH69={eval_out['fresh_pre2021_holdout']['alpha_V']['mae']:.2f}",
            flush=True,
        )
    return seed


def aggregate_report():
    m22 = SourceFileLoader("m22", str(ROOT / "22_train_eval_flex_te.py")).load_module()
    df = pq.read_table(TE_DIR / "te_index.parquet").to_pandas()
    s_df = pq.read_table(TE_DIR / "sealed_csd2025/sealed_index.parquet").to_pandas()
    f_df = pq.read_table(TE_DIR / "fresh_pre2021_holdout/fresh_index.parquet").to_pandas()
    splits = {
        "val": df[df["split"] == "val"].reset_index(drop=True),
        "gold_best210": df[df["split"] == "gold_best210"].reset_index(drop=True),
        "sealed_csd2025": s_df,
        "fresh_pre2021_holdout": f_df,
    }
    report = {"model": "E9b_lam0p3", "checkpoint": str(PRE_CKPT), "fractions": {}}
    for frac in FRACS:
        ftag = f"frac_{int(round(frac * 100)):03d}"
        report["fractions"][ftag] = {}
        for sp_name, sp_df in splits.items():
            scs, tens = [], []
            gt = None
            for seed in SEEDS:
                z = np.load(OUT_ROOT / ftag / f"seed_{seed}" / f"preds_{sp_name}.npz")
                scs.append(z["pred_scalars"])
                tens.append(z["pred_tensor"])
                gt = z["gt_tensor"]
            avg_sc = np.mean(scs, axis=0)
            avg_ten = np.mean(tens, axis=0)
            met = m22.compute_full_te_metrics(sp_df, avg_sc, avg_ten, gt)
            # Also compute 2,000-resample bootstrap 95% CI on alpha_V MAE
            y_v = sp_df["pub_alpha_V"].to_numpy(dtype=np.float64)
            ae = np.abs(avg_sc[:, 0].astype(np.float64) - y_v)
            rng = np.random.default_rng(42)
            idx = rng.integers(0, len(ae), size=(2000, len(ae)))
            b_mae = ae[idx].mean(axis=1)
            report["fractions"][ftag][sp_name] = {
                "alpha_V_mae": met["alpha_V"]["mae"],
                "alpha_V_mae_ci95": [round(float(np.percentile(b_mae, 2.5)), 3), round(float(np.percentile(b_mae, 97.5)), 3)],
                "tensor_comp6_mae": met["tensor_3x3"]["comp6_mae"],
                "nte_auroc": met["screening"]["nte_lt_0"]["auroc"],
            }
    out_p = TE_DIR / "phase3_e9_fewshot_report.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved E9b few-shot ensemble report -> {out_p}", flush=True)
    for ftag, d in report["fractions"].items():
        print(f"  {ftag}: SEALED192={d['sealed_csd2025']['alpha_V_mae']:.2f} {d['sealed_csd2025']['alpha_V_mae_ci95']} | GOLD210={d['gold_best210']['alpha_V_mae']:.2f} | FRESH69={d['fresh_pre2021_holdout']['alpha_V_mae']:.2f}", flush=True)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()
    t0 = time.time()
    if args.aggregate_only:
        aggregate_report()
        return
    if args.seed is not None:
        print(f"[47a] Running E9b_lam0p3 few-shot seed={args.seed} on gpu={args.gpu}...", flush=True)
        run_seed_worker((args.seed, args.gpu))
        print(f"[47a] Seed {args.seed} finished in {time.time() - t0:.1f}s", flush=True)
        return
    for s in SEEDS:
        run_seed_worker((s, args.gpu))
    aggregate_report()


if __name__ == "__main__":
    main()
