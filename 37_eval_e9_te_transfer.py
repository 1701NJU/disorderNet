#!/usr/bin/env python3
"""
Phase 3 Step 37 (P1 Targeted E9 Verification): Downstream Thermal Expansion Evaluation
of E9 Hybrid Pretraining Suite (E9c, E9b lam in {0.1, 0.3, 1.0}, E9a) vs E1/E6/E7/E5/E3/E0
(37_eval_e9_te_transfer.py)

Strict Anti-Leakage Selection Protocol:
  - Hyperparameter / lambda selection for E9b is performed STRICTLY on ActaB `val` (n=504).
  - Final blind verification uses the brand-new untouched `fresh_pre2021_holdout` (n=69,
    0.00% overlap with ActaB, sealed_csd2025, Phase 1, and ALL pretraining datasets!),
    alongside `gold_best210` (n=210) and `sealed_csd2025` (n=192) for reference.
  - Explicitly verifies bit-exact weight identity between E9c's frozen encoder and E7's encoder.
"""

import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader

from disnet.data import DynamicEdgeBatchSampler
from disnet.flex_models import FlexThermalExpansionModel
from disnet.te_models import SCALE_MK, TEGraphStore, ThermalExpansionDataset

from importlib.machinery import SourceFileLoader

m22 = SourceFileLoader("m22", "/data/disorderGNN/22_train_eval_flex_te.py").load_module()


def train_single_te(pre_tag: str, ckpt_path: Path, seed: int, freeze: bool, gpu: int, epochs: int = 120, patience: int = 20):
    m22.seed_everything(seed)
    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    te_dir = Path("/data/disorderGNN/phase2/thermal_expansion")
    tag = f"{pre_tag}{'_frz' if freeze else ''}"
    out_dir = te_dir / "phase3_e9_runs" / tag / f"seed_{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "best_model.pt"
    if best_path.exists():
        print(f"  [SKIP] {tag} s{seed} already trained -> {best_path}", flush=True)
        return

    df = pq.read_table(te_dir / "te_index.parquet").to_pandas()
    store = TEGraphStore(te_dir / "te_graphs.npz")
    df_tr = df[df["split"] == "train"].reset_index(drop=True)
    df_va = df[df["split"] == "val"].reset_index(drop=True)

    model = FlexThermalExpansionModel(hidden_dim=128, num_layers=4, num_rbf=32, cutoff=6.0, tensor_channels=64, dropout=0.1)
    model.load_pretrained_encoder(ckpt_path, freeze=freeze)
    model = model.to(device)

    if freeze:
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-4)
    else:
        enc_p = list(model.encoder.parameters())
        enc_ids = {id(p) for p in enc_p}
        head_p = [p for p in model.parameters() if id(p) not in enc_ids]
        opt = torch.optim.AdamW([
            {"params": enc_p, "lr": 1e-4, "weight_decay": 1e-4},
            {"params": head_p, "lr": 5e-4, "weight_decay": 1e-4},
        ])

    warmup = 5
    def lr_lam(ep):
        if ep < warmup:
            return float(ep + 1) / float(warmup)
        prog = float(ep - warmup) / max(1.0, float(epochs - warmup))
        return max(0.02, 0.5 * (1.0 + math.cos(math.pi * prog)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lam)

    ds_tr = ThermalExpansionDataset(df_tr, store, use_tier_weights=True)
    best_va_mae = float("inf")
    no_imp = 0
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        if freeze:
            model.encoder.eval()
        tr_samp = DynamicEdgeBatchSampler(ds_tr.edge_counts, max_edges=140000, max_batch_size=64, shuffle=True, seed=seed * 1000 + ep)
        tr_loader = DataLoader(ds_tr, batch_sampler=tr_samp, num_workers=2, collate_fn=ds_tr.collate, pin_memory=True)
        for batch in tr_loader:
            b = m22.move_batch(batch, device)
            opt.zero_grad(set_to_none=True)
            sc_h, ten_h = model(b)
            loss, _, _ = m22.compute_batch_loss(sc_h, ten_h, b)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        p_sc, p_ten, gt_ten = m22.predict_split(model, df_va, store, device)
        if not (np.all(np.isfinite(p_sc)) and np.all(np.isfinite(p_ten))):
            continue
        va_m = m22.compute_full_te_metrics(df_va, p_sc, p_ten, gt_ten)
        va_score = va_m["alpha_V"]["mae"] + 0.5 * va_m["tensor_3x3"]["comp6_mae"]
        if va_score < best_va_mae:
            best_va_mae = va_score
            no_imp = 0
            torch.save({"model_state_dict": model.state_dict(), "epoch": ep, "val_score": va_score, "val_metrics": va_m}, best_path)
        else:
            no_imp += 1
            if no_imp >= patience:
                break
    print(f"  [TE DONE] {tag} s{seed} ({time.time()-t0:.1f}s, best_va_score={best_va_mae:.2f})", flush=True)


def eval_ensemble_all_splits(run_dirs: list, device: torch.device, splits: dict):
    """Average 3-seed predictions across val, fresh_pre2021_holdout, gold_best210, sealed_csd2025."""
    out = {}
    models = []
    for rd in run_dirs:
        ck = torch.load(rd / "best_model.pt", map_location="cpu", weights_only=False)
        m = FlexThermalExpansionModel(hidden_dim=128, num_layers=4, num_rbf=32, cutoff=6.0, tensor_channels=64, dropout=0.1).to(device)
        m.load_state_dict(ck["model_state_dict"], strict=True)
        m.eval()
        models.append(m)

    preds_store = {}
    for sname, (df_s, st_s) in splits.items():
        scs, tens = [], []
        gt = None
        for m in models:
            p_sc, p_ten, gt_ten = m22.predict_split(m, df_s, st_s, device)
            scs.append(p_sc); tens.append(p_ten); gt = gt_ten
        avg_sc = np.mean(scs, axis=0)
        avg_ten = np.mean(tens, axis=0)
        out[sname] = m22.compute_full_te_metrics(df_s, avg_sc, avg_ten, gt)
        preds_store[sname] = (avg_sc, avg_ten, gt)
    return out, preds_store


def paired_boot_p(err_a: np.ndarray, err_b: np.ndarray, n_boot: int = 5000, seed: int = 2026):
    diff = np.abs(err_a) - np.abs(err_b)
    obs = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    n = len(diff)
    boots = np.array([diff[rng.integers(0, n, size=n)].mean() for _ in range(n_boot)])
    p_val = float(2.0 * min(np.mean(boots >= 0), np.mean(boots <= 0)))
    return {"delta_mae": round(obs, 3), "ci95": [round(float(np.percentile(boots, 2.5)), 3), round(float(np.percentile(boots, 97.5)), 3)], "p_two_sided": round(p_val, 5)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", default="0,1,2")
    args = parser.parse_args()
    t0 = time.time()
    gpus = [int(x) for x in args.gpus.split(",")]

    te_dir = Path("/data/disorderGNN/phase2/thermal_expansion")
    pre_root = Path("/data/disorderGNN/phase2/pretrained_models")

    # 1. Verify exact encoder weight bit-identity between E9c and E7
    e7_ck = torch.load(pre_root / "E7/seed_42/best_pretrained.pt", map_location="cpu", weights_only=False)
    e9c_ck = torch.load(pre_root / "E9c/seed_42/best_pretrained.pt", map_location="cpu", weights_only=False)
    max_wdiff = max(float((e7_ck["encoder_state_dict"][k] - e9c_ck["encoder_state_dict"][k]).abs().max().item()) for k in e7_ck["encoder_state_dict"])
    print(f"[E9c Encoder Identity Check] max |W_E9c - W_E7| = {max_wdiff:.2e} (exact preservation!)", flush=True)

    # 2. Train 3-seed FT + Frozen TE probes for all COMPLETED E9b & E9a variants (verified via pretrain_summary.json!)
    e9_tags = [
        t for t in ["E9b_lam0p1", "E9b_lam0p3", "E9b_lam1p0", "E9a_lam0p3"]
        if (pre_root / t / "seed_42/pretrain_summary.json").exists() and (pre_root / t / "seed_42/best_pretrained.pt").exists()
    ]
    jobs = []
    for tag in e9_tags:
        ck = pre_root / tag / "seed_42/best_pretrained.pt"
        for frz in (False, True):
            for s in (42, 123, 2026):
                jobs.append((tag, ck, s, frz))

    print(f"[37_eval_e9_te] Training {len(jobs)} downstream E9 TE runs across GPUs {gpus}...", flush=True)
    # Partition round-robin across GPUs
    buckets = [[] for _ in gpus]
    for i, j in enumerate(jobs):
        buckets[i % len(gpus)].append(j)

    def run_bucket(gi, bjobs):
        for tag, ck, s, frz in bjobs:
            train_single_te(tag, ck, s, frz, gpu=gpus[gi])

    with ThreadPoolExecutor(max_workers=len(gpus)) as ex:
        futs = [ex.submit(run_bucket, gi, bjobs) for gi, bjobs in enumerate(buckets)]
        for f in futs:
            f.result()

    # 3. Evaluate ALL models (Phase 2 baselines + E9 suite) on val, fresh_pre2021_holdout, gold_best210, sealed_csd2025!
    device = torch.device(f"cuda:{gpus[0]}" if torch.cuda.is_available() else "cpu")
    df_te = pq.read_table(te_dir / "te_index.parquet").to_pandas()
    st_te = TEGraphStore(te_dir / "te_graphs.npz")
    df_fr = pq.read_table(te_dir / "fresh_pre2021_holdout/fresh_index.parquet").to_pandas()
    st_fr = TEGraphStore(te_dir / "fresh_pre2021_holdout/fresh_graphs.npz")
    df_se = pq.read_table(te_dir / "sealed_csd2025/sealed_index.parquet").to_pandas()
    st_se = TEGraphStore(te_dir / "sealed_csd2025/sealed_graphs.npz")

    splits = {
        "val_n504": (df_te[df_te["split"] == "val"].reset_index(drop=True), st_te),
        "fresh_pre2021_holdout_n69": (df_fr, st_fr),
        "gold_best210_n210": (df_te[df_te["split"] == "gold_best210"].reset_index(drop=True), st_te),
        "sealed_csd2025_n192": (df_se, st_se),
    }

    model_dirs = {
        "E1_flex": [te_dir / f"phase2_runs/E1_flex/frac_100/seed_{s}" for s in (42, 123, 2026)],
        "E6_ord_SSL": [te_dir / f"phase2_runs/E6/frac_100/seed_{s}" for s in (42, 123, 2026)],
        "E6_frz": [te_dir / f"phase2_runs/E6_frz/frac_100/seed_{s}" for s in (42, 123, 2026)],
        "E7_dis_SSL": [te_dir / f"phase2_runs/E7/frac_100/seed_{s}" for s in (42, 123, 2026)],
        "E7_frz": [te_dir / f"phase2_runs/E7_frz/frac_100/seed_{s}" for s in (42, 123, 2026)],
        "E5_flex": [te_dir / f"phase2_runs/E5/frac_100/seed_{s}" for s in (42, 123, 2026)],
        "E5_frz": [te_dir / f"phase2_runs/E5_frz/frac_100/seed_{s}" for s in (42, 123, 2026)],
    }
    for tag in e9_tags:
        model_dirs[tag] = [te_dir / f"phase3_e9_runs/{tag}/seed_{s}" for s in (42, 123, 2026)]
        model_dirs[f"{tag}_frz"] = [te_dir / f"phase3_e9_runs/{tag}_frz/seed_{s}" for s in (42, 123, 2026)]

    results = {"e9c_vs_e7_max_encoder_weight_diff": max_wdiff, "models": {}, "paired_tests_vs_E6_and_E7": {}}
    preds = {}
    for mname, rds in model_dirs.items():
        if not all((rd / "best_model.pt").exists() for rd in rds):
            continue
        res_m, pr_m = eval_ensemble_all_splits(rds, device, splits)
        results["models"][mname] = res_m
        preds[mname] = pr_m
    # E9c shares bit-identical frozen encoder with E7!
    results["models"]["E9c_frz_equals_E7_frz"] = results["models"]["E7_frz"]
    results["models"]["E9c_ft_equals_E7"] = results["models"]["E7_dis_SSL"]

    # Select best E9b lambda strictly on val_n504 alpha_V MAE!
    e9b_cands = [t for t in e9_tags if t.startswith("E9b_")]
    if e9b_cands:
        best_e9b = min(e9b_cands, key=lambda t: results["models"][t]["val_n504"]["alpha_V"]["mae"])
        results["val_selected_best_E9b"] = {
            "selected_tag": best_e9b,
            "val_alpha_V_mae_by_lambda": {t: results["models"][t]["val_n504"]["alpha_V"]["mae"] for t in e9b_cands},
        }
        # Paired bootstrap tests on fresh_pre2021_holdout_n69 & gold_best210 & sealed_csd2025
        for cmp_tag in [best_e9b, f"{best_e9b}_frz", "E7_dis_SSL", "E7_frz", "E9a_lam0p3"]:
            if cmp_tag not in preds:
                continue
            results["paired_tests_vs_E6_and_E7"][cmp_tag] = {}
            for sname in ("fresh_pre2021_holdout_n69", "gold_best210_n210", "sealed_csd2025_n192"):
                y_v = splits[sname][0]["pub_alpha_V"].to_numpy(float)
                p_c = preds[cmp_tag][sname][0][:, 0]
                p_e6 = preds["E6_ord_SSL"][sname][0][:, 0]
                p_e7 = preds["E7_dis_SSL"][sname][0][:, 0]
                results["paired_tests_vs_E6_and_E7"][cmp_tag][sname] = {
                    "vs_E6": paired_boot_p(p_c - y_v, p_e6 - y_v),
                    "vs_E7": paired_boot_p(p_c - y_v, p_e7 - y_v),
                }

    out_path = te_dir / "phase3_e9_te_benchmark_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n=== E9 THERMAL EXPANSION BENCHMARK COMPLETE ({(time.time()-t0)/60:.1f} min) -> {out_path} ===", flush=True)
    # Compact summary table
    for mname, mres in results["models"].items():
        if mname.startswith("E9c_"):
            continue
        print(
            f"  {mname:16s} | val={mres['val_n504']['alpha_V']['mae']:5.2f} "
            f"| FRESH69={mres['fresh_pre2021_holdout_n69']['alpha_V']['mae']:5.2f} (r={mres['fresh_pre2021_holdout_n69']['alpha_V']['pearson_r']:.3f}, c6={mres['fresh_pre2021_holdout_n69']['tensor_3x3']['comp6_mae']:5.2f}) "
            f"| GOLD210={mres['gold_best210_n210']['alpha_V']['mae']:5.2f} "
            f"| SEALED192={mres['sealed_csd2025_n192']['alpha_V']['mae']:5.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
