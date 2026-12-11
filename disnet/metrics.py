#!/usr/bin/env python3
"""
Unified Evaluation Metrics & Cluster-Bootstrap Suite (`disnet/metrics.py`)

Computes all Phase-1 acceptance and publication metrics:
  - Occupancy MAE, RMSE, Pearson r, Spearman rho
  - Soft-label Cross-Entropy: -p_A log(p_hat_A) - (1-p_A) log(1-p_hat_A)
  - Brier Score: mean((p_hat_A - p_A)^2)
  - Dominant-conformer identification accuracy (on p_A != 0.5; also stratified by |p_A - 0.5| > 0.01)
  - Calibration ECE and occupancy-bin calibration table
  - Conformer-swap consistency error: max |p_hat(A,B) + p_hat(B,A) - 1|
  - Leakage-group-level cluster bootstrap (95% CI and paired difference p-value)
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import pearsonr, spearmanr


def soft_ce(p_true: np.ndarray, p_pred: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    p = np.clip(p_pred.astype(np.float64), eps, 1.0 - eps)
    y = p_true.astype(np.float64)
    return -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))


def compute_calibration(p_true: np.ndarray, p_pred: np.ndarray, n_bins: int = 10) -> Dict:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins_info = []
    ece = 0.0
    n = max(1, len(p_true))
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b < n_bins - 1:
            mask = (p_pred >= lo) & (p_pred < hi)
        else:
            mask = (p_pred >= lo) & (p_pred <= hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            bins_info.append({"bin": f"[{lo:.1f},{hi:.1f}]", "count": 0, "mean_pred": None, "mean_true": None, "mae": None})
            continue
        mp = float(np.mean(p_pred[mask]))
        mt = float(np.mean(p_true[mask]))
        mae_b = float(np.mean(np.abs(p_pred[mask] - p_true[mask])))
        ece += (cnt / n) * abs(mp - mt)
        bins_info.append({
            "bin": f"[{lo:.1f},{hi:.1f}]",
            "count": cnt,
            "mean_pred": round(mp, 4),
            "mean_true": round(mt, 4),
            "gap": round(mp - mt, 4),
            "mae": round(mae_b, 4),
        })
    return {"ece": round(float(ece), 5), "bins": bins_info}


def compute_metrics(
    p_true: np.ndarray,
    p_pred: np.ndarray,
    p_pred_swapped: Optional[np.ndarray] = None,
    occ_spread: Optional[np.ndarray] = None,
) -> Dict:
    y = np.asarray(p_true, dtype=np.float64)
    p = np.clip(np.asarray(p_pred, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    n = len(y)
    if n == 0:
        return {"n": 0}

    err = p - y
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    brier = float(np.mean(err ** 2))
    ce = float(np.mean(soft_ce(y, p)))

    # Correlations (handle constant predictions safely)
    if np.std(p) < 1e-12 or np.std(y) < 1e-12:
        pr, sr = 0.0, 0.0
    else:
        pr = float(pearsonr(y, p)[0])
        sr = float(spearmanr(y, p)[0])

    # Dominant conformer accuracy on strict non-equal pairs (|p_A - 0.5| > 1e-4)
    # Note: for ties (p_hat == 0.5 exactly, e.g. B0 constant 0.5), credit 0.5 (random tie-break)
    neq = np.abs(y - 0.5) > 1e-4
    if np.any(neq):
        y_gt = y[neq] > 0.5
        p_gt = p[neq] > 0.5
        p_eq = np.abs(p[neq] - 0.5) <= 1e-12
        correct = np.where(p_eq, 0.5, (p_gt == y_gt).astype(np.float64))
        dom_acc = float(np.mean(correct))
        n_neq = int(np.sum(neq))
    else:
        dom_acc = float("nan")
        n_neq = 0

    # Also accuracy on non-degenerate (occ_spread > 0.02, i.e., |p_A - 0.5| > 0.01)
    nd_mask = (occ_spread > 0.02) if occ_spread is not None else (np.abs(y - 0.5) > 0.01)
    if np.any(nd_mask):
        y_gt_nd = y[nd_mask] > 0.5
        p_gt_nd = p[nd_mask] > 0.5
        p_eq_nd = np.abs(p[nd_mask] - 0.5) <= 1e-12
        dom_acc_nd = float(np.mean(np.where(p_eq_nd, 0.5, (p_gt_nd == y_gt_nd).astype(np.float64))))
        mae_nd = float(np.mean(np.abs(err[nd_mask])))
        n_nd = int(np.sum(nd_mask))
    else:
        dom_acc_nd, mae_nd, n_nd = float("nan"), float("nan"), 0

    swap_max_err = None
    swap_mean_err = None
    if p_pred_swapped is not None:
        ps = np.asarray(p_pred_swapped, dtype=np.float64)
        sdiff = np.abs(p + ps - 1.0)
        swap_max_err = float(np.max(sdiff))
        swap_mean_err = float(np.mean(sdiff))

    cal = compute_calibration(y, p, n_bins=10)

    return {
        "n": int(n),
        "mae": round(mae, 5),
        "rmse": round(rmse, 5),
        "brier": round(brier, 5),
        "soft_ce": round(ce, 5),
        "pearson_r": round(pr, 5),
        "spearman_rho": round(sr, 5),
        "dom_acc_all_neq": round(dom_acc, 5),
        "n_neq": n_neq,
        "dom_acc_nondegen": round(dom_acc_nd, 5),
        "mae_nondegen": round(mae_nd, 5),
        "n_nondegen": n_nd,
        "ece": cal["ece"],
        "swap_max_err": swap_max_err,
        "swap_mean_err": swap_mean_err,
        "calibration_bins": cal["bins"],
    }


def cluster_bootstrap_ci(
    p_true: np.ndarray,
    p_pred: np.ndarray,
    group_ids: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict:
    """Leakage-group-level cluster bootstrap for MAE, Pearson r, Brier, Soft-CE, and Dom-Acc."""
    rng = np.random.default_rng(seed)
    uniq_g, inv = np.unique(group_ids, return_inverse=True)
    n_g = len(uniq_g)
    # Precompute per-group sums/counts for fast O(n_g) bootstrap!
    y = np.asarray(p_true, dtype=np.float64)
    p = np.clip(np.asarray(p_pred, dtype=np.float64), 1e-7, 1.0 - 1e-7)

    ae = np.abs(p - y)
    se = (p - y) ** 2
    ce = soft_ce(y, p)
    neq = (np.abs(y - 0.5) > 1e-4).astype(np.float64)
    p_eq = np.abs(p - 0.5) <= 1e-12
    acc_hit = np.where(p_eq, 0.5, ((p > 0.5) == (y > 0.5)).astype(np.float64)) * neq

    g_n = np.bincount(inv, minlength=n_g).astype(np.float64)
    g_ae = np.bincount(inv, weights=ae, minlength=n_g)
    g_se = np.bincount(inv, weights=se, minlength=n_g)
    g_ce = np.bincount(inv, weights=ce, minlength=n_g)
    g_neq = np.bincount(inv, weights=neq, minlength=n_g)
    g_acc = np.bincount(inv, weights=acc_hit, minlength=n_g)
    # For Pearson r: sufficient statistics sum(y), sum(p), sum(y^2), sum(p^2), sum(y*p)
    g_y = np.bincount(inv, weights=y, minlength=n_g)
    g_p = np.bincount(inv, weights=p, minlength=n_g)
    g_y2 = np.bincount(inv, weights=y * y, minlength=n_g)
    g_p2 = np.bincount(inv, weights=p * p, minlength=n_g)
    g_yp = np.bincount(inv, weights=y * p, minlength=n_g)

    b_mae, b_brier, b_ce, b_acc, b_r = [], [], [], [], []
    for _ in range(n_boot):
        w = rng.multinomial(n_g, np.full(n_g, 1.0 / n_g))
        N = float(np.dot(w, g_n))
        b_mae.append(float(np.dot(w, g_ae) / N))
        b_brier.append(float(np.dot(w, g_se) / N))
        b_ce.append(float(np.dot(w, g_ce) / N))
        N_neq = float(np.dot(w, g_neq))
        b_acc.append(float(np.dot(w, g_acc) / max(1.0, N_neq)))
        sy = float(np.dot(w, g_y))
        sp = float(np.dot(w, g_p))
        sy2 = float(np.dot(w, g_y2))
        sp2 = float(np.dot(w, g_p2))
        syp = float(np.dot(w, g_yp))
        num = N * syp - sy * sp
        den = np.sqrt(max(0.0, (N * sy2 - sy * sy) * (N * sp2 - sp * sp)))
        b_r.append(float(num / den) if den > 1e-12 else 0.0)

    def ci(arr):
        a = np.asarray(arr)
        return [round(float(np.percentile(a, 2.5)), 5), round(float(np.percentile(a, 97.5)), 5)]

    return {
        "n_groups": int(n_g),
        "n_boot": int(n_boot),
        "mae_95ci": ci(b_mae),
        "brier_95ci": ci(b_brier),
        "soft_ce_95ci": ci(b_ce),
        "dom_acc_95ci": ci(b_acc),
        "pearson_r_95ci": ci(b_r),
    }


def paired_cluster_bootstrap(
    p_true: np.ndarray,
    p_pred_a: np.ndarray,
    p_pred_b: np.ndarray,
    group_ids: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict:
    """
    Paired cluster bootstrap testing model A minus model B (negative delta_mae => A is better than B).
    """
    rng = np.random.default_rng(seed)
    uniq_g, inv = np.unique(group_ids, return_inverse=True)
    n_g = len(uniq_g)
    y = np.asarray(p_true, dtype=np.float64)
    pa = np.clip(np.asarray(p_pred_a, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    pb = np.clip(np.asarray(p_pred_b, dtype=np.float64), 1e-7, 1.0 - 1e-7)

    g_n = np.bincount(inv, minlength=n_g).astype(np.float64)
    g_dae = np.bincount(inv, weights=np.abs(pa - y) - np.abs(pb - y), minlength=n_g)
    g_dce = np.bincount(inv, weights=soft_ce(y, pa) - soft_ce(y, pb), minlength=n_g)
    g_dbrier = np.bincount(inv, weights=(pa - y) ** 2 - (pb - y) ** 2, minlength=n_g)

    neq = (np.abs(y - 0.5) > 1e-4).astype(np.float64)
    acc_a = np.where(np.abs(pa - 0.5) <= 1e-12, 0.5, ((pa > 0.5) == (y > 0.5)).astype(np.float64)) * neq
    acc_b = np.where(np.abs(pb - 0.5) <= 1e-12, 0.5, ((pb > 0.5) == (y > 0.5)).astype(np.float64)) * neq
    g_neq = np.bincount(inv, weights=neq, minlength=n_g)
    g_dacc = np.bincount(inv, weights=acc_a - acc_b, minlength=n_g)

    mae_b = float(np.mean(np.abs(pb - y)))
    obs_dmae = float(np.mean(np.abs(pa - y)) - mae_b)

    d_mae, d_ce, d_brier, d_acc = [], [], [], []
    for _ in range(n_boot):
        w = rng.multinomial(n_g, np.full(n_g, 1.0 / n_g))
        N = float(np.dot(w, g_n))
        d_mae.append(float(np.dot(w, g_dae) / N))
        d_ce.append(float(np.dot(w, g_dce) / N))
        d_brier.append(float(np.dot(w, g_dbrier) / N))
        d_acc.append(float(np.dot(w, g_dacc) / max(1.0, float(np.dot(w, g_neq)))))

    d_mae = np.asarray(d_mae)
    d_ce = np.asarray(d_ce)
    d_brier = np.asarray(d_brier)
    d_acc = np.asarray(d_acc)

    # Two-sided bootstrap p-value
    p_mae = float(2.0 * min(np.mean(d_mae >= 0.0), np.mean(d_mae <= 0.0)))
    p_ce = float(2.0 * min(np.mean(d_ce >= 0.0), np.mean(d_ce <= 0.0)))
    p_acc = float(2.0 * min(np.mean(d_acc >= 0.0), np.mean(d_acc <= 0.0)))

    return {
        "delta_mae": round(obs_dmae, 5),
        "rel_mae_reduction_pct": round(-100.0 * obs_dmae / max(1e-9, mae_b), 2),
        "delta_mae_95ci": [round(float(np.percentile(d_mae, 2.5)), 5), round(float(np.percentile(d_mae, 97.5)), 5)],
        "p_value_mae": round(p_mae, 5),
        "delta_soft_ce": round(float(np.mean(soft_ce(y, pa) - soft_ce(y, pb))), 5),
        "delta_soft_ce_95ci": [round(float(np.percentile(d_ce, 2.5)), 5), round(float(np.percentile(d_ce, 97.5)), 5)],
        "p_value_soft_ce": round(p_ce, 5),
        "delta_brier": round(float(np.mean((pa - y) ** 2 - (pb - y) ** 2)), 5),
        "delta_dom_acc": round(float(np.sum(acc_a - acc_b) / max(1.0, float(np.sum(neq)))), 5),
        "delta_dom_acc_95ci": [round(float(np.percentile(d_acc, 2.5)), 5), round(float(np.percentile(d_acc, 97.5)), 5)],
        "p_value_dom_acc": round(p_acc, 5),
    }
