#!/usr/bin/env python3
"""
Phase 2 Steps P2-A06 & P2-A07: Downstream Anisotropic Thermal Expansion Transfer,
Directional Principal-Axis Angle Analysis, NTE AUPRC, Sealed CSD-2025 Evaluation,
and Few-Shot Learning Curves ({5%, 10%, 25%, 50%, 100%})
(22_train_eval_flex_te.py)

Trains and evaluates `FlexThermalExpansionModel` initialized from any pretrained model in:
  - E1_flex   : Randomly initialized FlexPaiNNBackbone (exact architecture parity scratch baseline)
  - E6        : Matched 59k Ordered-Crystal SSL (E_ord)
  - E7        : 59k Disordered-Crystal Single-Conformer SSL (E_dis-SSL)
  - E8        : 59k Geometric Fluctuation Covariance (E_geo, equal-weight C_geo)
  - E5_nodist : 59k Occupancy-Weighted Covariance + Entropy (NO D3 distillation)
  - E5        : 59k Full DisorderNet-Flex (Occupancy Cov + Entropy + D3 distillation)

Also supports `--frac` in {0.05, 0.10, 0.25, 0.50, 1.00} for P2-A07 few-shot learning curves
(deterministic leakage-group stratified subsampling identical across all models!).
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

from disnet.data import DynamicEdgeBatchSampler
from disnet.flex_models import FlexThermalExpansionModel
from disnet.te_models import SCALE_MK, TEGraphStore, ThermalExpansionDataset


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def move_batch(batch: dict, device: torch.device) -> dict:
    return {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


def compute_full_te_metrics(df_sub: pd.DataFrame, pred_sc: np.ndarray, pred_ten: np.ndarray, gt_ten: np.ndarray, eig_gap_thr: float = 20.0):
    """
    Compute ALL Section 5 acceptance metrics:
      - alpha_V, alpha_min, alpha_mid, alpha_max, anisotropy (MAE, MedAE, r, rho)
      - Full 3x3 Tensor comp6 MAE & Frobenius MAE
      - NTE AUROC AND NTE AUPRC (both <0 and <-10 MK^-1) + High-Anisotropy AUROC/AUPRC
      - Principal-axis unsigned angle error (deg, [0, 90]) on well-separated eigenvalues
        (gap >= eig_gap_thr MK^-1) vs near-degenerate crystals reported separately!
    """
    y_sc = df_sub[["pub_alpha_V", "pub_alpha_min", "pub_alpha_mid", "pub_alpha_max"]].to_numpy(dtype=np.float64)
    p_sc = pred_sc.astype(np.float64)

    out = {"n": int(len(df_sub)), "n_groups": int(df_sub["leakage_group_id"].nunique())}
    for j, nm in enumerate(["alpha_V", "alpha_min", "alpha_mid", "alpha_max"]):
        err = p_sc[:, j] - y_sc[:, j]
        out[nm] = {
            "mae": round(float(np.mean(np.abs(err))), 3),
            "med_ae": round(float(np.median(np.abs(err))), 3),
            "rmse": round(float(np.sqrt(np.mean(err ** 2))), 3),
            "pearson_r": round(float(pearsonr(y_sc[:, j], p_sc[:, j])[0]) if np.std(p_sc[:, j]) > 1e-9 else 0.0, 4),
            "spearman_rho": round(float(spearmanr(y_sc[:, j], p_sc[:, j])[0]) if np.std(p_sc[:, j]) > 1e-9 else 0.0, 4),
        }

    y_an = y_sc[:, 3] - y_sc[:, 1]
    p_an = p_sc[:, 3] - p_sc[:, 1]
    out["anisotropy"] = {
        "mae": round(float(np.mean(np.abs(p_an - y_an))), 3),
        "med_ae": round(float(np.median(np.abs(p_an - y_an))), 3),
        "pearson_r": round(float(pearsonr(y_an, p_an)[0]) if np.std(p_an) > 1e-9 else 0.0, 4),
    }

    def safe_cls(y_bin, score):
        pos = int(np.sum(y_bin))
        if pos == 0 or pos == len(y_bin):
            return {"auroc": None, "auprc": None, "pos_rate": round(pos / max(1, len(y_bin)), 4)}
        return {
            "auroc": round(float(roc_auc_score(y_bin, score)), 4),
            "auprc": round(float(average_precision_score(y_bin, score)), 4),
            "pos_rate": round(pos / len(y_bin), 4),
        }

    out["screening"] = {
        "nte_lt_0": safe_cls((y_sc[:, 1] < 0.0).astype(int), -p_sc[:, 1]),
        "strong_nte_lt_neg10": safe_cls((y_sc[:, 1] < -10.0).astype(int), -p_sc[:, 1]),
        "high_aniso_gt_150": safe_cls((y_an > 150.0).astype(int), p_an),
    }

    tv = df_sub["tensor_valid"].to_numpy(dtype=bool)
    if pred_ten is not None and gt_ten is not None and np.any(tv):
        pt = pred_ten[tv].astype(np.float64)
        gt = gt_ten[tv].astype(np.float64)
        idx_i, idx_j = [0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]
        diff6 = pt[:, idx_i, idx_j] - gt[:, idx_i, idx_j]
        frob = np.sqrt(np.sum((pt - gt) ** 2, axis=(-2, -1)))

        pe, pvec = np.linalg.eigh(pt)  # ascending eigenvalues (M, 3), eigenvectors (M, 3, 3) cols
        ge, gvec = np.linalg.eigh(gt)

        # Principal-axis direction angle error in degrees [0, 90]
        # Random 3D unit-vector baseline: mean=57.30 deg, median=60.00 deg
        gap_min = ge[:, 1] - ge[:, 0]
        gap_max = ge[:, 2] - ge[:, 1]
        ang_min = np.degrees(np.arccos(np.clip(np.abs(np.sum(pvec[:, :, 0] * gvec[:, :, 0], axis=-1)), 0.0, 1.0)))
        ang_max = np.degrees(np.arccos(np.clip(np.abs(np.sum(pvec[:, :, 2] * gvec[:, :, 2], axis=-1)), 0.0, 1.0)))

        sep_min = gap_min >= eig_gap_thr
        sep_max = gap_max >= eig_gap_thr

        out["tensor_3x3"] = {
            "n_valid": int(np.sum(tv)),
            "comp6_mae": round(float(np.mean(np.abs(diff6))), 3),
            "comp6_med_ae": round(float(np.median(np.abs(diff6))), 3),
            "frob_mae": round(float(np.mean(frob)), 3),
            "frob_rmse": round(float(np.sqrt(np.mean(frob ** 2))), 3),
            "eig_min_mae": round(float(np.mean(np.abs(pe[:, 0] - ge[:, 0]))), 3),
            "eig_max_mae": round(float(np.mean(np.abs(pe[:, 2] - ge[:, 2]))), 3),
            "eig_min_r": round(float(pearsonr(ge[:, 0], pe[:, 0])[0]), 4),
            "eig_max_r": round(float(pearsonr(ge[:, 2], pe[:, 2])[0]), 4),
            "trace_r": round(float(pearsonr(np.sum(ge, axis=-1), np.sum(pe, axis=-1))[0]), 4),
            # Principal-axis direction angles (well-separated >= 20 MK^-1 vs near-degenerate < 20 MK^-1)
            "angle_min_sep_n": int(np.sum(sep_min)),
            "angle_min_sep_mean_deg": round(float(np.mean(ang_min[sep_min])), 2) if np.any(sep_min) else None,
            "angle_min_sep_med_deg": round(float(np.median(ang_min[sep_min])), 2) if np.any(sep_min) else None,
            "angle_min_degen_n": int(np.sum(~sep_min)),
            "angle_min_degen_mean_deg": round(float(np.mean(ang_min[~sep_min])), 2) if np.any(~sep_min) else None,
            "angle_max_sep_n": int(np.sum(sep_max)),
            "angle_max_sep_mean_deg": round(float(np.mean(ang_max[sep_max])), 2) if np.any(sep_max) else None,
            "angle_max_sep_med_deg": round(float(np.median(ang_max[sep_max])), 2) if np.any(sep_max) else None,
            "angle_max_degen_n": int(np.sum(~sep_max)),
            "angle_max_degen_mean_deg": round(float(np.mean(ang_max[~sep_max])), 2) if np.any(~sep_max) else None,
        }
    return out


def compute_batch_loss(sc_hat, ten_hat, batch):
    y_sc = batch["y_scalars"] / SCALE_MK
    y_ten = batch["y_tensor"] / SCALE_MK
    w = batch["sample_weight"]
    tv = batch["tensor_valid"]

    l_sc_per = F.smooth_l1_loss(sc_hat, y_sc, beta=1.0, reduction="none").mean(dim=-1)
    l_sc = torch.sum(l_sc_per * w) / torch.sum(w).clamp(min=1e-6)

    if torch.any(tv):
        # Explicitly decompose tensor loss into isotropic trace + anisotropic deviatoric (weight 2.0 on deviatoric!)
        eye3 = torch.eye(3, device=ten_hat.device, dtype=torch.float32).unsqueeze(0)
        th, tg = ten_hat[tv], y_ten[tv]
        tr_h = th[:, 0, 0] + th[:, 1, 1] + th[:, 2, 2]
        tr_g = tg[:, 0, 0] + tg[:, 1, 1] + tg[:, 2, 2]
        dev_h = th - (tr_h / 3.0).view(-1, 1, 1) * eye3
        dev_g = tg - (tr_g / 3.0).view(-1, 1, 1) * eye3
        w_tv = w[tv]
        l_tr = torch.sum(F.smooth_l1_loss(tr_h, tr_g, beta=1.0, reduction="none") * w_tv) / torch.sum(w_tv).clamp(min=1e-6)
        l_dev = torch.sum(F.smooth_l1_loss(dev_h, dev_g, beta=0.75, reduction="none").mean(dim=(-2, -1)) * w_tv) / torch.sum(w_tv).clamp(min=1e-6)
        l_ten = 0.5 * l_tr + 2.0 * l_dev
    else:
        l_ten = torch.tensor(0.0, device=sc_hat.device)

    return l_sc + l_ten, l_sc, l_ten


@torch.no_grad()
def predict_split(model, df_sub, store, device, max_edges=180000):
    model.eval()
    ds = ThermalExpansionDataset(df_sub, store, use_tier_weights=False)
    sampler = DynamicEdgeBatchSampler(ds.edge_counts, max_edges=max_edges, max_batch_size=64, shuffle=False, seed=0)
    loader = DataLoader(ds, batch_sampler=sampler, num_workers=2, collate_fn=ds.collate, pin_memory=True)
    N = len(df_sub)
    p_sc = np.empty((N, 4), dtype=np.float32)
    p_ten = np.empty((N, 3, 3), dtype=np.float32)
    gt_ten = np.empty((N, 3, 3), dtype=np.float32)
    pos = 0
    for batch in loader:
        bs = batch["batch_size"]
        gt_ten[pos : pos + bs] = batch["y_tensor"].numpy()
        sc_h, ten_h = model(move_batch(batch, device))
        p_sc[pos : pos + bs] = sc_h.cpu().numpy() * SCALE_MK
        p_ten[pos : pos + bs] = ten_h.cpu().numpy() * SCALE_MK
        pos += bs
    assert pos == N
    return p_sc, p_ten, gt_ten


def subsample_train_by_group(df_tr: pd.DataFrame, frac: float, seed: int) -> pd.DataFrame:
    """Deterministic leakage-group subsampling for P2-A07 few-shot learning curve."""
    if frac >= 0.999:
        return df_tr.reset_index(drop=True)
    gids = np.sort(df_tr["leakage_group_id"].unique())
    rng = np.random.default_rng(10000 + seed)  # identical group subset across all models for a given (frac, seed)!
    n_keep = max(10, int(round(len(gids) * frac)))
    chosen_g = set(rng.choice(gids, size=n_keep, replace=False).tolist())
    return df_tr[df_tr["leakage_group_id"].isin(chosen_g)].reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description="Downstream Thermal Expansion & Few-Shot Transfer for Phase-2 Pretrained Suite.")
    parser.add_argument("--model", required=True, choices=["E1_flex", "E6", "E7", "E8", "E5_nodist", "E5"])
    parser.add_argument("--pretrain-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--frac", type=float, default=1.0)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--te-dir", default="/data/disorderGNN/phase2/thermal_expansion")
    parser.add_argument("--pre-root", default="/data/disorderGNN/phase2/pretrained_models")
    args = parser.parse_args()

    seed_everything(args.seed)
    t0 = time.time()
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    te_dir = Path(args.te_dir).resolve()
    sealed_dir = te_dir / "sealed_csd2025"

    df = pq.read_table(te_dir / "te_index.parquet").to_pandas()
    store = TEGraphStore(te_dir / "te_graphs.npz")
    s_df = pq.read_table(sealed_dir / "sealed_index.parquet").to_pandas()
    s_store = TEGraphStore(sealed_dir / "sealed_graphs.npz")

    df_tr_full = df[df["split"] == "train"].reset_index(drop=True)
    df_tr = subsample_train_by_group(df_tr_full, args.frac, args.seed)
    df_va = df[df["split"] == "val"].reset_index(drop=True)
    df_te = df[df["split"] == "test_general"].reset_index(drop=True)
    df_go = df[df["split"] == "gold_best210"].reset_index(drop=True)

    model = FlexThermalExpansionModel(hidden_dim=128, num_layers=4, num_rbf=32, cutoff=6.0, tensor_channels=64, dropout=0.1)
    if args.model != "E1_flex":
        ckpt_p = Path(args.pre_root) / args.model / f"seed_{args.pretrain_seed}" / "best_pretrained.pt"
        assert ckpt_p.exists(), f"Missing pretrained checkpoint: {ckpt_p}"
        model.load_pretrained_encoder(ckpt_p, freeze=args.freeze)
    model = model.to(device)

    tag = f"{args.model}{'_frz' if args.freeze else ''}"
    frac_tag = f"frac_{int(round(args.frac * 100)):03d}"
    out_dir = te_dir / "phase2_runs" / tag / frac_tag / f"seed_{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "best_model.pt"

    if args.freeze:
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-4)
    elif args.model != "E1_flex":
        enc_p = list(model.encoder.parameters())
        enc_ids = {id(p) for p in enc_p}
        head_p = [p for p in model.parameters() if id(p) not in enc_ids]
        optimizer = torch.optim.AdamW(
            [{"params": enc_p, "lr": 1e-4, "weight_decay": 1e-4}, {"params": head_p, "lr": 5e-4, "weight_decay": 1e-4}]
        )
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)

    warmup = 5
    def lr_lambda(ep):
        if ep < warmup:
            return float(ep + 1) / float(warmup)
        prog = float(ep - warmup) / max(1.0, float(args.epochs - warmup))
        return max(0.02, 0.5 * (1.0 + math.cos(math.pi * prog)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    ds_tr = ThermalExpansionDataset(df_tr, store, use_tier_weights=True)
    ds_va = ThermalExpansionDataset(df_va, store, use_tier_weights=True)
    va_sampler = DynamicEdgeBatchSampler(ds_va.edge_counts, max_edges=180000, max_batch_size=64, shuffle=False, seed=0)
    va_loader = DataLoader(ds_va, batch_sampler=va_sampler, num_workers=2, collate_fn=ds_va.collate, pin_memory=True)

    best_va = float("inf")
    best_ep = 0
    no_imp = 0

    for ep in range(1, args.epochs + 1):
        model.train()
        tr_sampler = DynamicEdgeBatchSampler(ds_tr.edge_counts, max_edges=180000, max_batch_size=64, shuffle=True, seed=args.seed * 1000 + ep)
        tr_loader = DataLoader(ds_tr, batch_sampler=tr_sampler, num_workers=2, collate_fn=ds_tr.collate, pin_memory=True)
        for batch in tr_loader:
            b_dev = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            sc_h, ten_h = model(b_dev)
            loss, _, _ = compute_batch_loss(sc_h, ten_h, b_dev)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        va_sum, va_n = 0.0, 0
        with torch.no_grad():
            for batch in va_loader:
                bs = batch["batch_size"]
                b_dev = move_batch(batch, device)
                sc_h, ten_h = model(b_dev)
                loss, _, _ = compute_batch_loss(sc_h, ten_h, b_dev)
                va_sum += float(loss.item()) * bs
                va_n += bs
        va_l = va_sum / max(1, va_n)
        if va_l < best_va - 1e-5:
            best_va = va_l
            best_ep = ep
            no_imp = 0
            torch.save({"epoch": ep, "val_loss": va_l, "model_state_dict": model.state_dict()}, best_path)
        else:
            no_imp += 1
            if no_imp >= args.patience:
                break

    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    eval_out = {}
    for sp_name, sp_df, sp_store in [
        ("val", df_va, store),
        ("test_general", df_te, store),
        ("gold_best210", df_go, store),
        ("sealed_csd2025", s_df, s_store),
    ]:
        p_sc, p_ten, gt_ten = predict_split(model, sp_df, sp_store, device)
        np.savez_compressed(
            out_dir / f"preds_{sp_name}.npz",
            sample_id=sp_df["sample_id"].to_numpy(dtype=str),
            pred_scalars=p_sc,
            pred_tensor=p_ten,
            gt_tensor=gt_ten,
        )
        eval_out[sp_name] = compute_full_te_metrics(sp_df, p_sc, p_ten, gt_ten)

    summary = {
        "model": tag,
        "base_model": args.model,
        "frac": args.frac,
        "n_train": int(len(df_tr)),
        "seed": args.seed,
        "best_epoch": best_ep,
        "best_val_loss": round(float(best_va), 5),
        "elapsed_seconds": round(time.time() - t0, 2),
        **eval_out,
    }
    with open(out_dir / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    va_m = eval_out["val"]
    s_m = eval_out["sealed_csd2025"]
    g_m = eval_out["gold_best210"]
    print(
        f"[{tag:10s} {frac_tag} s{args.seed}] ({time.time()-t0:.0f}s, ep={best_ep:02d}) "
        f"VAL: aV={va_m['alpha_V']['mae']:.1f} T6={va_m['tensor_3x3']['comp6_mae']:.1f} | "
        f"GOLD210: aV={g_m['alpha_V']['mae']:.1f} T6={g_m['tensor_3x3']['comp6_mae']:.1f} Frob={g_m['tensor_3x3']['frob_mae']:.1f} "
        f"NTE={g_m['screening']['nte_lt_0']['auroc']}/{g_m['screening']['nte_lt_0']['auprc']} | "
        f"SEALED192: aV={s_m['alpha_V']['mae']:.1f} T6={s_m['tensor_3x3']['comp6_mae']:.1f} Frob={s_m['tensor_3x3']['frob_mae']:.1f} "
        f"angMin={s_m['tensor_3x3']['angle_min_sep_mean_deg']} angMax={s_m['tensor_3x3']['angle_max_sep_mean_deg']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
