#!/usr/bin/env python3
"""
Phase 2 Minimal-Cost Transfer Probe on Anisotropic Thermal Expansion
(15_train_te_models.py)

Trains and evaluates any model in {E0, E1, E2, E3}:
  - E0: XGBoost + 74 crystal/molecular/3D periodic stiffness-tensor descriptors
  - E1: Randomly initialized PaiNN + SO(3)-equivariant Neumann tensor head (full training)
  - E2: Phase-1 D3 single-structure PaiNN encoder (FROZEN) + head training only
  - E3: Phase-1 D3 single-structure PaiNN encoder (FULL FINE-TUNING, discriminative LR)

Evaluates on:
  1. `gold_best210` (Bond 2021 curated 210 multi-T high-confidence set, 100% held out)
  2. `gold_best210_unseen_D3` (186 gold crystals strictly unseen in D3 Phase-1 pretraining)
  3. `test_general` (595 held-out ActaB crystals, 0 leakage groups shared with train/val/gold)
  4. `test_general_unseen_D3` (530 test_general crystals strictly unseen in D3 pretraining)

Metrics:
  - alpha_V, alpha_min, alpha_max, anisotropy (alpha_max - alpha_min): MAE, Median AE, Pearson r, Spearman rho
  - Full 3x3 symmetric thermal expansion tensor (on tensor_valid crystals):
      * 6-component elementwise MAE (MK^-1) & Frobenius RMSE (MK^-1)
      * Eigenvalue MAE (X1, X2, X3) directly from eigvalsh(alpha_hat)
  - Functional screening AUROC: NTE (alpha_min < 0), Strong NTE (alpha_min < -10),
    High Anisotropy (alpha_max - alpha_min > 150)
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
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
import xgboost as xgb

from disnet.data import DynamicEdgeBatchSampler
from disnet.te_models import SCALE_MK, TEGraphStore, ThermalExpansionDataset, ThermalExpansionPaiNN


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def move_batch(batch: dict, device: torch.device) -> dict:
    return {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


def compute_te_metrics(df_sub: pd.DataFrame, pred_sc: np.ndarray, pred_ten: np.ndarray = None, gt_ten: np.ndarray = None):
    """Compute comprehensive scalar, tensor, and functional-screening metrics (units: MK^-1)."""
    y_sc = df_sub[["pub_alpha_V", "pub_alpha_min", "pub_alpha_mid", "pub_alpha_max"]].to_numpy(dtype=np.float64)
    p_sc = pred_sc.astype(np.float64)
    names = ["alpha_V", "alpha_min", "alpha_mid", "alpha_max"]

    out = {"n": int(len(df_sub))}
    for j, nm in enumerate(names):
        err = p_sc[:, j] - y_sc[:, j]
        pr = float(pearsonr(y_sc[:, j], p_sc[:, j])[0]) if np.std(p_sc[:, j]) > 1e-9 else 0.0
        sr = float(spearmanr(y_sc[:, j], p_sc[:, j])[0]) if np.std(p_sc[:, j]) > 1e-9 else 0.0
        out[nm] = {
            "mae": round(float(np.mean(np.abs(err))), 3),
            "med_ae": round(float(np.median(np.abs(err))), 3),
            "rmse": round(float(np.sqrt(np.mean(err ** 2))), 3),
            "pearson_r": round(pr, 4),
            "spearman_rho": round(sr, 4),
        }

    # Anisotropy = alpha_max - alpha_min
    y_an = y_sc[:, 3] - y_sc[:, 1]
    p_an = p_sc[:, 3] - p_sc[:, 1]
    out["anisotropy"] = {
        "mae": round(float(np.mean(np.abs(p_an - y_an))), 3),
        "med_ae": round(float(np.median(np.abs(p_an - y_an))), 3),
        "pearson_r": round(float(pearsonr(y_an, p_an)[0]) if np.std(p_an) > 1e-9 else 0.0, 4),
        "spearman_rho": round(float(spearmanr(y_an, p_an)[0]) if np.std(p_an) > 1e-9 else 0.0, 4),
    }

    # Functional materials screening AUROC (NTE, Strong NTE, High Anisotropy)
    def safe_auc(y_bin, score):
        if len(np.unique(y_bin)) < 2:
            return None
        return round(float(roc_auc_score(y_bin, score)), 4)

    out["screening_auroc"] = {
        "nte_alpha_min_lt_0": safe_auc((y_sc[:, 1] < 0.0).astype(int), -p_sc[:, 1]),
        "strong_nte_lt_neg10": safe_auc((y_sc[:, 1] < -10.0).astype(int), -p_sc[:, 1]),
        "high_aniso_gt_150": safe_auc((y_an > 150.0).astype(int), p_an),
    }

    # Full 3x3 symmetric tensor metrics (when provided)
    if pred_ten is not None and gt_ten is not None:
        tv = df_sub["tensor_valid"].to_numpy(dtype=bool)
        if np.any(tv):
            pt = pred_ten[tv].astype(np.float64)
            gt = gt_ten[tv].astype(np.float64)
            # 6 unique symmetric components: xx, yy, zz, xy, xz, yz
            idx_i = [0, 1, 2, 0, 0, 1]
            idx_j = [0, 1, 2, 1, 2, 2]
            diff6 = pt[:, idx_i, idx_j] - gt[:, idx_i, idx_j]
            frob = np.sqrt(np.sum((pt - gt) ** 2, axis=(-2, -1)))
            # Eigenvalues directly from predicted 3x3 tensor vs ground-truth 3x3 tensor & published
            p_eigs = np.sort(np.linalg.eigvalsh(pt), axis=-1)
            g_eigs = np.sort(np.linalg.eigvalsh(gt), axis=-1)
            p_tr = pt[:, 0, 0] + pt[:, 1, 1] + pt[:, 2, 2]
            g_tr = gt[:, 0, 0] + gt[:, 1, 1] + gt[:, 2, 2]
            out["tensor_3x3"] = {
                "n_valid": int(np.sum(tv)),
                "comp6_mae": round(float(np.mean(np.abs(diff6))), 3),
                "comp6_med_ae": round(float(np.median(np.abs(diff6))), 3),
                "frob_mae": round(float(np.mean(frob)), 3),
                "frob_rmse": round(float(np.sqrt(np.mean(frob ** 2))), 3),
                "tensor_eig_min_mae": round(float(np.mean(np.abs(p_eigs[:, 0] - g_eigs[:, 0]))), 3),
                "tensor_eig_mid_mae": round(float(np.mean(np.abs(p_eigs[:, 1] - g_eigs[:, 1]))), 3),
                "tensor_eig_max_mae": round(float(np.mean(np.abs(p_eigs[:, 2] - g_eigs[:, 2]))), 3),
                "tensor_eig_min_r": round(float(pearsonr(g_eigs[:, 0], p_eigs[:, 0])[0]), 4),
                "tensor_eig_max_r": round(float(pearsonr(g_eigs[:, 2], p_eigs[:, 2])[0]), 4),
                "tensor_trace_mae": round(float(np.mean(np.abs(p_tr - g_tr))), 3),
                "tensor_trace_r": round(float(pearsonr(g_tr, p_tr)[0]), 4),
            }
    return out


def verify_so3_and_neumann(model: ThermalExpansionPaiNN, batch: dict, device: torch.device):
    """Unit-test exact SO(3) equivariance and Neumann point-group symmetry on real crystals."""
    model.eval()
    b0 = move_batch(batch, device)
    with torch.no_grad():
        sc0, ten0 = model(b0)

    # Check Neumann's Principle: R_g alpha R_g^T == alpha
    pg = b0["pg_rots"].float()
    pg_b = b0["pg_batch"]
    rot_ten = torch.einsum("gij,gjk,glk->gil", pg, ten0[pg_b], pg)
    neumann_err = float(torch.max(torch.abs(rot_ten - ten0[pg_b])).item())

    # Check exact SO(3) equivariance under random rotation Q
    rng = np.random.default_rng(12345)
    A = rng.standard_normal((3, 3))
    Q, _ = np.linalg.qr(A)
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    Qt = torch.tensor(Q, device=device, dtype=torch.float32)

    b_rot = dict(b0)
    b_rot["pos"] = b0["pos"] @ Qt.T
    b_rot["pg_rots"] = torch.einsum("ij,gjk,lk->gil", Qt, b0["pg_rots"].float(), Qt)
    with torch.no_grad():
        sc1, ten1 = model(b_rot)

    ten0_rot = torch.einsum("ij,bjk,lk->bil", Qt, ten0, Qt)
    sc_err = float(torch.max(torch.abs(sc1 - sc0)).item())
    ten_err = float(torch.max(torch.abs(ten1 - ten0_rot)).item())
    print(f"  [Equivariance check] scalar_inv_err={sc_err:.2e} | tensor_SO3_err={ten_err:.2e} | Neumann_err={neumann_err:.2e}", flush=True)
    assert sc_err < 1e-4 and ten_err < 1e-4 and neumann_err < 1e-4, "Equivariance / Neumann violation!"


def run_e0_xgboost(te_dir: Path, seeds: list):
    """Train & evaluate E0 (XGBoost + 74 crystal/3D-packing/stiffness-tensor descriptors) across 3 seeds."""
    df = pq.read_table(te_dir / "te_index.parquet").to_pandas()
    e0_df = pq.read_table(te_dir / "te_e0_features.parquet").to_pandas()
    feat_cols = [c for c in e0_df.columns if c not in ("sample_idx", "sample_id")]
    X_all = e0_df[feat_cols].to_numpy(dtype=np.float32)
    X_all = np.nan_to_num(X_all, nan=0.0, posinf=0.0, neginf=0.0)

    tier_w_map = {"tier_1_gold": 1.0, "tier_2_multiT_clean": 1.0, "tier_3_twoT_clean": 0.65, "tier_4_noisy_extreme": 0.15}
    w_all = np.array([tier_w_map.get(t, 0.5) for t in df["quality_tier"]], dtype=np.float32)

    tr_mask = (df["split"] == "train").to_numpy()
    va_mask = (df["split"] == "val").to_numpy()
    te_mask = (df["split"] == "test_general").to_numpy()
    go_mask = (df["split"] == "gold_best210").to_numpy()

    target_cols = ["pub_alpha_V", "pub_alpha_min", "pub_alpha_mid", "pub_alpha_max"]

    for seed in seeds:
        t0 = time.time()
        out_dir = te_dir / "runs" / "E0" / f"seed_{seed}"
        out_dir.mkdir(parents=True, exist_ok=True)
        preds = {sp: np.zeros((int(m.sum()), 4), dtype=np.float32) for sp, m in [("val", va_mask), ("test_general", te_mask), ("gold_best210", go_mask)]}
        feat_imp = {}
        for j, tcol in enumerate(target_cols):
            y = df[tcol].to_numpy(dtype=np.float32)
            reg = xgb.XGBRegressor(
                n_estimators=1500,
                max_depth=6,
                learning_rate=0.03,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_weight=5.0,
                reg_alpha=1.0,
                reg_lambda=5.0,
                objective="reg:pseudohubererror",
                huber_slope=100.0,
                early_stopping_rounds=60,
                random_state=seed + j * 17,
                n_jobs=16,
                tree_method="hist",
            )
            reg.fit(
                X_all[tr_mask], y[tr_mask],
                sample_weight=w_all[tr_mask],
                eval_set=[(X_all[va_mask], y[va_mask])],
                sample_weight_eval_set=[w_all[va_mask]],
                verbose=False,
            )
            preds["val"][:, j] = reg.predict(X_all[va_mask])
            preds["test_general"][:, j] = reg.predict(X_all[te_mask])
            preds["gold_best210"][:, j] = reg.predict(X_all[go_mask])
            imp = reg.feature_importances_
            top_k = np.argsort(imp)[-10:][::-1]
            feat_imp[tcol] = [(feat_cols[k], round(float(imp[k]), 4)) for k in top_k]

        for sp, mask in [("val", va_mask), ("test_general", te_mask), ("gold_best210", go_mask)]:
            np.savez_compressed(
                out_dir / f"preds_{sp}.npz",
                sample_id=df.loc[mask, "sample_id"].to_numpy(dtype=str),
                pred_scalars=preds[sp],
            )

        df_go = df[go_mask].reset_index(drop=True)
        df_te = df[te_mask].reset_index(drop=True)
        unseen_go = (~df_go["overlap_d3_train"]).to_numpy()
        summary = {
            "model": "E0",
            "seed": seed,
            "n_features": len(feat_cols),
            "elapsed_seconds": round(time.time() - t0, 2),
            "gold_best210": compute_te_metrics(df_go, preds["gold_best210"]),
            "gold_best210_unseen_D3": compute_te_metrics(df_go[unseen_go], preds["gold_best210"][unseen_go]),
            "test_general": compute_te_metrics(df_te, preds["test_general"]),
            "top_features": feat_imp,
        }
        with open(out_dir / "run_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        g = summary["gold_best210"]
        tg = summary["test_general"]
        print(
            f"[E0 s{seed}] ({time.time()-t0:.1f}s) "
            f"GOLD(210): aV={g['alpha_V']['mae']:.1f}(r={g['alpha_V']['pearson_r']:.3f}) "
            f"aMin={g['alpha_min']['mae']:.1f}(r={g['alpha_min']['pearson_r']:.3f}) "
            f"aMax={g['alpha_max']['mae']:.1f}(r={g['alpha_max']['pearson_r']:.3f}) "
            f"NTE_AUC={g['screening_auroc']['nte_alpha_min_lt_0']} | "
            f"TEST(595): aV={tg['alpha_V']['mae']:.1f}(r={tg['alpha_V']['pearson_r']:.3f})",
            flush=True,
        )


@torch.no_grad()
def predict_neural(model, df_sub, store, device, max_edges=180000):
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
        b_dev = move_batch(batch, device)
        sc_hat, ten_hat = model(b_dev)
        p_sc[pos : pos + bs] = sc_hat.cpu().numpy() * SCALE_MK
        p_ten[pos : pos + bs] = ten_hat.cpu().numpy() * SCALE_MK
        pos += bs
    assert pos == N
    return p_sc, p_ten, gt_ten


def compute_batch_loss(sc_hat, ten_hat, batch):
    y_sc = batch["y_scalars"] / SCALE_MK
    y_ten = batch["y_tensor"] / SCALE_MK
    w = batch["sample_weight"]  # (B,)
    tv = batch["tensor_valid"]  # (B,)

    # Huber loss (beta=1.0 => 100 MK^-1) robust to occasional 2-point experimental outliers
    l_sc_per = F.smooth_l1_loss(sc_hat, y_sc, beta=1.0, reduction="none").mean(dim=-1)  # (B,)
    l_sc = torch.sum(l_sc_per * w) / torch.sum(w).clamp(min=1e-6)

    if torch.any(tv):
        l_ten_per = F.smooth_l1_loss(ten_hat[tv], y_ten[tv], beta=1.0, reduction="none").mean(dim=(-2, -1))
        w_tv = w[tv]
        l_ten = torch.sum(l_ten_per * w_tv) / torch.sum(w_tv).clamp(min=1e-6)
    else:
        l_ten = torch.tensor(0.0, device=sc_hat.device)

    return l_sc + 1.5 * l_ten, l_sc, l_ten


def run_neural(model_name: str, seed: int, gpu: int, te_dir: Path, epochs: int, patience: int):
    seed_everything(seed)
    t0 = time.time()
    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")

    df = pq.read_table(te_dir / "te_index.parquet").to_pandas()
    store = TEGraphStore(te_dir / "te_graphs.npz")

    df_tr = df[df["split"] == "train"].reset_index(drop=True)
    df_va = df[df["split"] == "val"].reset_index(drop=True)
    df_te = df[df["split"] == "test_general"].reset_index(drop=True)
    df_go = df[df["split"] == "gold_best210"].reset_index(drop=True)

    model = ThermalExpansionPaiNN(hidden_dim=128, num_layers=4, num_rbf=32, cutoff=6.0, tensor_channels=64, dropout=0.1)
    if model_name in ("E2", "E3"):
        d3_ckpt = Path(f"/data/disorderGNN/phase1/runs/D3/seed_{seed}/best_model.pt")
        assert d3_ckpt.exists(), f"Missing D3 checkpoint: {d3_ckpt}"
        model.load_d3_encoder(d3_ckpt, freeze=(model_name == "E2"))
        print(f"[{model_name} s{seed}] Loaded D3 encoder from {d3_ckpt} (freeze={model_name=='E2'})", flush=True)
    else:
        print(f"[{model_name} s{seed}] Randomly initialized PaiNN encoder", flush=True)
    model = model.to(device)

    n_tot = sum(p.numel() for p in model.parameters())
    n_tr_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{model_name} s{seed}] device={device} | params_total={n_tot:,} | params_trainable={n_tr_p:,}", flush=True)

    ds_tr = ThermalExpansionDataset(df_tr, store, use_tier_weights=True)
    ds_va = ThermalExpansionDataset(df_va, store, use_tier_weights=True)

    # Equivariance + Neumann self-test on first 8 validation crystals
    test_b = ds_va.collate(list(range(min(8, len(ds_va)))))
    verify_so3_and_neumann(model, test_b, device)

    # Optimizer with clean discriminative LR for E3 fine-tuning
    if model_name == "E2":
        head_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(head_params, lr=1e-3, weight_decay=1e-4)
    elif model_name == "E3":
        enc_params = list(model.encoder.parameters())
        enc_ids = {id(p) for p in enc_params}
        head_params = [p for p in model.parameters() if id(p) not in enc_ids]
        optimizer = torch.optim.AdamW(
            [
                {"params": enc_params, "lr": 1e-4, "weight_decay": 1e-4},
                {"params": head_params, "lr": 5e-4, "weight_decay": 1e-4},
            ]
        )
    else:  # E1 scratch
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)

    warmup_ep = 5
    def lr_lambda(ep):
        if ep < warmup_ep:
            return float(ep + 1) / float(warmup_ep)
        prog = float(ep - warmup_ep) / max(1.0, float(epochs - warmup_ep))
        return max(0.02, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    out_dir = te_dir / "runs" / model_name / f"seed_{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "best_model.pt"

    va_sampler = DynamicEdgeBatchSampler(ds_va.edge_counts, max_edges=180000, max_batch_size=64, shuffle=False, seed=0)
    va_loader = DataLoader(ds_va, batch_sampler=va_sampler, num_workers=2, collate_fn=ds_va.collate, pin_memory=True)

    best_val_loss = float("inf")
    best_ep = 0
    no_imp = 0

    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        tr_sampler = DynamicEdgeBatchSampler(ds_tr.edge_counts, max_edges=180000, max_batch_size=64, shuffle=True, seed=seed * 1000 + ep)
        tr_loader = DataLoader(ds_tr, batch_sampler=tr_sampler, num_workers=2, collate_fn=ds_tr.collate, pin_memory=True)

        tr_loss_sum, tr_n = 0.0, 0
        for batch in tr_loader:
            bs = batch["batch_size"]
            b_dev = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            sc_hat, ten_hat = model(b_dev)
            loss, _, _ = compute_batch_loss(sc_hat, ten_hat, b_dev)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_loss_sum += float(loss.item()) * bs
            tr_n += bs
        scheduler.step()

        # Validation
        model.eval()
        va_loss_sum, va_n = 0.0, 0
        va_sc_preds, va_sc_trues = [], []
        with torch.no_grad():
            for batch in va_loader:
                bs = batch["batch_size"]
                b_dev = move_batch(batch, device)
                sc_hat, ten_hat = model(b_dev)
                loss, _, _ = compute_batch_loss(sc_hat, ten_hat, b_dev)
                va_loss_sum += float(loss.item()) * bs
                va_n += bs
                va_sc_preds.append(sc_hat.cpu().numpy() * SCALE_MK)
                va_sc_trues.append(batch["y_scalars"].numpy())
        va_loss = va_loss_sum / max(1, va_n)
        vp = np.concatenate(va_sc_preds, axis=0)
        vt = np.concatenate(va_sc_trues, axis=0)
        va_mae_v = float(np.mean(np.abs(vp[:, 0] - vt[:, 0])))
        va_mae_min = float(np.mean(np.abs(vp[:, 1] - vt[:, 1])))
        va_mae_max = float(np.mean(np.abs(vp[:, 3] - vt[:, 3])))

        star = ""
        if va_loss < best_val_loss - 1e-5:
            best_val_loss = va_loss
            best_ep = ep
            no_imp = 0
            star = "*"
            torch.save({"epoch": ep, "val_loss": va_loss, "model_state_dict": model.state_dict()}, best_path)
        else:
            no_imp += 1

        if ep <= 5 or ep % 5 == 0 or star == "*" or no_imp >= patience:
            print(
                f"[{model_name} s{seed}] ep={ep:03d} ({time.time()-ep_t0:.1f}s) "
                f"trL={tr_loss_sum/tr_n:.4f} vaL={va_loss:.4f}{star} "
                f"vaMAE: aV={va_mae_v:.1f} aMin={va_mae_min:.1f} aMax={va_mae_max:.1f}",
                flush=True,
            )
        if no_imp >= patience:
            print(f"[{model_name} s{seed}] Early stopping at ep={ep} (best={best_ep}, vaL={best_val_loss:.4f})", flush=True)
            break

    # Load best checkpoint and evaluate on val, test_general, gold_best210
    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    eval_out = {}
    for sp_name, sp_df in [("val", df_va), ("test_general", df_te), ("gold_best210", df_go)]:
        p_sc, p_ten, gt_ten = predict_neural(model, sp_df, store, device)
        np.savez_compressed(
            out_dir / f"preds_{sp_name}.npz",
            sample_id=sp_df["sample_id"].to_numpy(dtype=str),
            pred_scalars=p_sc,
            pred_tensor=p_ten,
            gt_tensor=gt_ten,
        )
        eval_out[sp_name] = compute_te_metrics(sp_df, p_sc, p_ten, gt_ten)
        if sp_name in ("gold_best210", "test_general"):
            unseen = (~sp_df["overlap_d3_train"]).to_numpy()
            eval_out[f"{sp_name}_unseen_D3"] = compute_te_metrics(sp_df[unseen], p_sc[unseen], p_ten[unseen], gt_ten[unseen])

    summary = {
        "model": model_name,
        "seed": seed,
        "best_epoch": best_ep,
        "best_val_loss": round(float(best_val_loss), 5),
        "elapsed_seconds": round(time.time() - t0, 2),
        **eval_out,
    }
    with open(out_dir / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    g = eval_out["gold_best210"]
    tg = eval_out["test_general"]
    print(
        f"\n[{model_name} s{seed}] FINAL ({time.time()-t0:.1f}s, best_ep={best_ep}): "
        f"GOLD(210): aV={g['alpha_V']['mae']:.1f}(r={g['alpha_V']['pearson_r']:.3f}) "
        f"aMin={g['alpha_min']['mae']:.1f}(r={g['alpha_min']['pearson_r']:.3f}) "
        f"aMax={g['alpha_max']['mae']:.1f}(r={g['alpha_max']['pearson_r']:.3f}) "
        f"T3x3_MAE={g['tensor_3x3']['comp6_mae']:.1f} NTE_AUC={g['screening_auroc']['nte_alpha_min_lt_0']} | "
        f"TEST(595): aV={tg['alpha_V']['mae']:.1f}(r={tg['alpha_V']['pearson_r']:.3f}) "
        f"T3x3_MAE={tg['tensor_3x3']['comp6_mae']:.1f}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description="Train Phase-2 Thermal Expansion Transfer Probe (E0..E3).")
    parser.add_argument("--model", required=True, choices=["E0", "E1", "E2", "E3"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026], help="For E0 batch mode")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--te-dir", default="/data/disorderGNN/phase2/thermal_expansion")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=20)
    args = parser.parse_args()

    te_dir = Path(args.te_dir).resolve()
    if args.model == "E0":
        run_e0_xgboost(te_dir, args.seeds)
    else:
        run_neural(args.model, args.seed, args.gpu, te_dir, args.epochs, args.patience)


if __name__ == "__main__":
    main()
