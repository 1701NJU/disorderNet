#!/usr/bin/env python3
"""
Phase 3 Step 35 (P0/P1 Core Application 2): Comprehensive `LCE` (Latent Configurational Entropy)
Phase-Transition Validation, Fair Zero-Label Baseline Audit, Confounder Controls, & C03 Thermodynamics
(35_eval_lce_c02_c04.py)

Strictly enforces all scientific commitments:
  1. Labels `PUmolecules` nonPT explicitly as UNLABELED (PU setting), NEVER confirmed negatives.
  2. Never compares E8's untrained random entropy head to trained LCE models (only evaluates
     models with trained entropy heads: E5, E5_nodist, and any finished E9c / E9b / E9a!).
  3. Frames LCE strictly as inferred latent occupancy-distribution diversity (NOT measured entropy).
  4. Reports 1,000-resample bootstrap 95% CIs, strict `overlap_pretrain == False` audit,
     strict C04 low-T pre-transition ordered subset, confounder-controlled (residualized &
     nearest-neighbor matched on n_heavy, T, cell_volume) AUROC, and C03 dS_tr / dH_tr / T_tr
     thermodynamic correlations across:
       - C02_CSD_PT (Independent CSD 2025.3 Low-T -> High-T PT vs Confirmed Single-Phase VT Negatives)
       - PUmolecules (78 PT + 9 Confirmed Positives vs 312 Unlabeled)
       - TetraPlastiC (28 Plastic vs 23 Non-Plastic)
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from importlib.machinery import SourceFileLoader

m20 = SourceFileLoader("m20", "/data/disorderGNN/20_pretrain_flex_suite.py").load_module()
m29 = SourceFileLoader("m29", "/data/disorderGNN/29_train_e9_hybrid.py").load_module()
from disnet.flex_models import DisorderNetFlexModel

GEOM_BASELINES = [
    ("n_heavy", "higher"),
    ("n_rot", "higher"),
    ("rot_per_heavy", "higher"),
    ("sphericity", "higher"),
    ("asphericity", "lower"),
    ("radius_of_gyration", "higher"),
    ("heavy_packing_frac", "lower"),
    ("vol_per_heavy", "higher"),
    ("free_vol_per_heavy", "higher"),
    ("density_calc", "lower"),
    ("temp_K", "higher"),
    ("cell_volume", "higher"),
    ("hbond_density", "lower"),
    ("arom_frac", "lower"),
    ("inter_vdw_mean", "higher"),
    ("stiff_trace", "lower"),
    ("stiff_aniso_ratio", "lower"),
]
CONFOUNDERS = ["n_heavy", "temp_K", "cell_volume", "density_calc"]


def build_batch_from_csr(g: dict, idxs: list, temps: np.ndarray):
    z_l, ie_l, pos_l, ti_l, tb_l = [], [], [], [], []
    es, ed, et, eb = [], [], [], []
    off = 0
    for bi, gi in enumerate(idxs):
        h0, h1 = int(g["hnode_ptr"][gi]), int(g["hnode_ptr"][gi + 1])
        e0, e1 = int(g["enode_ptr"][gi]), int(g["enode_ptr"][gi + 1])
        nh, ne = h1 - h0, e1 - e0
        hz = g["heavy_z"][h0:h1].astype(np.int64)
        hp = g["heavy_pos"][h0:h1].astype(np.float32)
        ez = g["env_z"][e0:e1].astype(np.int64)
        ep = g["env_pos"][e0:e1].astype(np.float32)
        if ne > 0:
            z_l.append(np.concatenate([hz, ez]))
            ef = np.zeros(nh + ne, dtype=np.int64); ef[nh:] = 1
            ie_l.append(ef)
            pos_l.append(np.concatenate([hp, ep], axis=0))
        else:
            z_l.append(hz); ie_l.append(np.zeros(nh, dtype=np.int64)); pos_l.append(hp)
        ti_l.append(np.arange(off, off + nh, dtype=np.int64))
        tb_l.append(np.full(nh, bi, dtype=np.int64))

        c0, c1 = int(g["cov_ptr"][gi]), int(g["cov_ptr"][gi + 1])
        if c1 > c0:
            cu, cv, cbt = g["cov_u"][c0:c1].astype(np.int64), g["cov_v"][c0:c1].astype(np.int64), g["cov_bt"][c0:c1].astype(np.int64)
            es.append(np.concatenate([cu, cv]) + off); ed.append(np.concatenate([cv, cu]) + off)
            et.append(np.zeros(2 * (c1 - c0), dtype=np.int64)); eb.append(np.concatenate([cbt, cbt]))
        i0, i1 = int(g["intra_ptr"][gi]), int(g["intra_ptr"][gi + 1])
        if i1 > i0:
            iu, iv = g["intra_u"][i0:i1].astype(np.int64), g["intra_v"][i0:i1].astype(np.int64)
            es.append(np.concatenate([iu, iv]) + off); ed.append(np.concatenate([iv, iu]) + off)
            et.append(np.ones(2 * (i1 - i0), dtype=np.int64)); eb.append(np.zeros(2 * (i1 - i0), dtype=np.int64))
        x0, x1 = int(g["inter_ptr"][gi]), int(g["inter_ptr"][gi + 1])
        if ne > 0 and x1 > x0:
            xu, xe = g["inter_u"][x0:x1].astype(np.int64), g["inter_e"][x0:x1].astype(np.int64) + nh
            es.append(np.concatenate([xu, xe]) + off); ed.append(np.concatenate([xe, xu]) + off)
            et.append(np.full(2 * (x1 - x0), 2, dtype=np.int64)); eb.append(np.zeros(2 * (x1 - x0), dtype=np.int64))
        off += nh + ne

    if es:
        ei = np.stack([np.concatenate(es), np.concatenate(ed)], axis=0)
        et_a = np.concatenate(et); eb_a = np.concatenate(eb)
    else:
        ei = np.zeros((2, 0), dtype=np.int64); et_a = np.zeros((0,), dtype=np.int64); eb_a = np.zeros((0,), dtype=np.int64)
    return {
        "batch_size": len(idxs),
        "z": torch.from_numpy(np.concatenate(z_l)),
        "is_env": torch.from_numpy(np.concatenate(ie_l)),
        "pos": torch.from_numpy(np.concatenate(pos_l, axis=0)),
        "edge_index": torch.from_numpy(ei),
        "edge_type": torch.from_numpy(et_a),
        "edge_bo": torch.from_numpy(eb_a),
        "target_idx": torch.from_numpy(np.concatenate(ti_l)),
        "target_batch": torch.from_numpy(np.concatenate(tb_l)),
        "temp_K": torch.from_numpy(temps[idxs].astype(np.float32)),
    }


def load_lce_model(tag: str, ckpt_path: Path, device: torch.device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if tag.startswith("E9"):
        var = ck["variant"]
        m = m29.DisorderNetV2Hybrid(var).to(device)
        m.load_state_dict(ck["model_state_dict"], strict=True)
        m.eval()
        return m, "e9"
    else:
        m = DisorderNetFlexModel().to(device)
        m.load_state_dict(ck["model_state_dict"], strict=True)
        m.eval()
        return m, "flex"


@torch.no_grad()
def score_lce_dataset(model, kind: str, g: dict, temps: np.ndarray, device: torch.device, batch_size: int = 32):
    n = len(temps)
    ent_mu = np.zeros(n, dtype=np.float64)
    ent_sd = np.zeros(n, dtype=np.float64)
    loc_mean = np.zeros(n, dtype=np.float64)
    loc_max = np.zeros(n, dtype=np.float64)
    cov_tr_mean = np.zeros(n, dtype=np.float64)
    for st in range(0, n, batch_size):
        idxs = list(range(st, min(n, st + batch_size)))
        b = build_batch_from_csr(g, idxs, temps)
        b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}
        out = model.forward_disorder(b) if kind == "e9" else model(b)
        ent_mu[idxs] = out["ent_mu"].cpu().numpy()
        ent_sd[idxs] = np.exp(0.5 * out["ent_logvar"].cpu().numpy())
        lp = torch.sigmoid(out["loc_logit"]).cpu().numpy()
        tr = np.log1p(np.maximum(out["tr_hat"].cpu().numpy(), 0.0))
        tb = b["target_batch"].cpu().numpy()
        for bi, gi in enumerate(idxs):
            m_b = tb == bi
            loc_mean[gi] = float(np.mean(lp[m_b])) if np.any(m_b) else 0.0
            loc_max[gi] = float(np.max(lp[m_b])) if np.any(m_b) else 0.0
            cov_tr_mean[gi] = float(np.mean(tr[m_b])) if np.any(m_b) else 0.0
    return {
        "lce": ent_mu, "lce_sd": ent_sd,
        "loc_mean": loc_mean, "loc_max": loc_max, "cov_tr_mean": cov_tr_mean,
    }


def bootstrap_auc_ap(y: np.ndarray, s: np.ndarray, n_boot: int = 1000, seed: int = 2026):
    valid = np.isfinite(y) & np.isfinite(s)
    y = y[valid].astype(int)
    s = s[valid].astype(np.float64)
    if len(y) < 6 or len(np.unique(y)) < 2:
        return {"n": int(len(y)), "n_pos": int(np.sum(y == 1)), "auroc": None}
    auc = float(roc_auc_score(y, s))
    ap = float(average_precision_score(y, s))
    # Top-10% & Top-20% Enrichment Factor
    base_rate = float(np.mean(y))
    order = np.argsort(-s)
    k10 = max(1, int(round(0.10 * len(y))))
    k20 = max(1, int(round(0.20 * len(y))))
    ef10 = float(np.mean(y[order[:k10]]) / max(base_rate, 1e-9))
    ef20 = float(np.mean(y[order[:k20]]) / max(base_rate, 1e-9))

    rng = np.random.default_rng(seed)
    aucs, aps = [], []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        aucs.append(roc_auc_score(yb, s[idx]))
        aps.append(average_precision_score(yb, s[idx]))
    return {
        "n": int(n), "n_pos": int(np.sum(y == 1)), "n_neg_or_unlab": int(np.sum(y == 0)),
        "auroc": round(auc, 4),
        "auroc_ci95": [round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)],
        "auprc": round(ap, 4),
        "auprc_ci95": [round(float(np.percentile(aps, 2.5)), 4), round(float(np.percentile(aps, 97.5)), 4)],
        "ef_top10pct": round(ef10, 2),
        "ef_top20pct": round(ef20, 2),
    }


def confounder_controlled_audit(df: pd.DataFrame, score_col: str, y_col: str):
    """
    Two complementary confounder audits controlling for (n_heavy, temp_K, cell_volume, density_calc):
      1. OLS Residualization: regress score on standardized confounders -> evaluate residual AUROC!
      2. 1-to-1 Nearest-Neighbor Confounder Matching: match each positive to closest negative in
         standardized (n_heavy, temp_K, cell_volume) space -> evaluate raw score AUROC on matched cohort!
      3. 5-Fold CV Incremental Value: LogReg(Confounders) vs LogReg(Confounders + LCE) -> Delta AUROC!
    """
    cols = [c for c in CONFOUNDERS if c in df.columns]
    sub = df[[y_col, score_col] + cols].dropna().copy()
    if len(sub) < 20 or sub[y_col].nunique() < 2:
        return {"n": len(sub), "status": "too_small"}
    y = sub[y_col].to_numpy(dtype=int)
    s = sub[score_col].to_numpy(dtype=np.float64)
    X = StandardScaler().fit_transform(sub[cols].to_numpy(dtype=np.float64))

    # 1. Residualized LCE (fit Ridge on confounders -> residual s_res = s - s_hat)
    reg = Ridge(alpha=1.0).fit(X, s)
    s_res = s - reg.predict(X)
    res_auc = bootstrap_auc_ap(y, s_res)

    # 2. 1-to-1 Nearest-Neighbor Matched Cohort on (n_heavy, temp_K, cell_volume)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    X_m = X[:, : min(3, X.shape[1])]
    used_neg = set()
    m_pos, m_neg = [], []
    # Match minority class to majority class without replacement
    if len(pos_idx) <= len(neg_idx):
        for pi in pos_idx:
            d = np.linalg.norm(X_m[neg_idx] - X_m[pi], axis=-1)
            order = np.argsort(d)
            for oi in order:
                ni = int(neg_idx[oi])
                if ni not in used_neg and d[oi] < 2.0:
                    used_neg.add(ni); m_pos.append(pi); m_neg.append(ni); break
    else:
        used_pos = set()
        for ni in neg_idx:
            d = np.linalg.norm(X_m[pos_idx] - X_m[ni], axis=-1)
            order = np.argsort(d)
            for oi in order:
                pi = int(pos_idx[oi])
                if pi not in used_pos and d[oi] < 2.0:
                    used_pos.add(pi); m_pos.append(pi); m_neg.append(ni); break
    if len(m_pos) >= 8:
        m_all = np.array(m_pos + m_neg)
        matched_auc = bootstrap_auc_ap(y[m_all], s[m_all])
        # Check confounder balance after matching
        bal = {c: round(float(sub[c].iloc[m_pos].mean() - sub[c].iloc[m_neg].mean()), 2) for c in cols[:3]}
        matched_auc["mean_diff_after_match"] = bal
    else:
        matched_auc = {"n": 0}

    # 3. 5-fold CV Incremental LogReg: Confounders only vs Confounders + LCE
    skf = StratifiedKFold(n_splits=min(5, int(np.min(np.bincount(y)))), shuffle=True, random_state=42)
    p_base = np.zeros(len(y))
    p_plus = np.zeros(len(y))
    s_std = (s - s.mean()) / max(s.std(), 1e-8)
    X_plus = np.column_stack([X, s_std])
    for tr, te in skf.split(X, y):
        p_base[te] = LogisticRegression(C=1.0).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        p_plus[te] = LogisticRegression(C=1.0).fit(X_plus[tr], y[tr]).predict_proba(X_plus[te])[:, 1]
    auc_base = float(roc_auc_score(y, p_base))
    auc_plus = float(roc_auc_score(y, p_plus))

    return {
        "n": int(len(sub)),
        "confounders": cols,
        "r2_confounders_on_score": round(float(reg.score(X, s)), 4),
        "residualized_score": res_auc,
        "nn_matched_cohort": matched_auc,
        "cv5_confounders_only_auroc": round(auc_base, 4),
        "cv5_confounders_plus_LCE_auroc": round(auc_plus, 4),
        "cv5_delta_auroc": round(auc_plus - auc_base, 4),
    }


def eval_geom_baselines(df: pd.DataFrame, y_col: str):
    """Evaluate ALL zero-label geometric/crystal baselines transparently (with expected direction & abs AUROC)."""
    res = {}
    y = df[y_col].to_numpy(dtype=int)
    for feat, exp_dir in GEOM_BASELINES:
        if feat not in df.columns:
            continue
        x = df[feat].to_numpy(dtype=np.float64)
        valid = np.isfinite(x)
        if valid.sum() < 10 or len(np.unique(y[valid])) < 2:
            continue
        auc_pos = float(roc_auc_score(y[valid], x[valid]))
        auc_dir = auc_pos if exp_dir == "higher" else (1.0 - auc_pos)
        best_dir = "higher" if auc_pos >= 0.5 else "lower"
        res[feat] = {
            "expected_dir": exp_dir,
            "auroc_expected_dir": round(auc_dir, 4),
            "auroc_raw_higher": round(auc_pos, 4),
            "auroc_best_dir": round(max(auc_pos, 1.0 - auc_pos), 4),
            "best_dir": best_dir,
        }
    # Also compute 5-fold CV combined Geometric-Only LogReg (strong supervised upper bound using ONLY geometry!)
    g_cols = [f for f, _ in GEOM_BASELINES if f in df.columns and df[f].notna().mean() > 0.9]
    sub = df[[y_col] + g_cols].dropna()
    if len(sub) >= 20 and sub[y_col].nunique() == 2:
        yg = sub[y_col].to_numpy(int)
        Xg = StandardScaler().fit_transform(sub[g_cols].to_numpy(float))
        skf = StratifiedKFold(n_splits=min(5, int(np.min(np.bincount(yg)))), shuffle=True, random_state=42)
        pg = np.zeros(len(yg))
        for tr, te in skf.split(Xg, yg):
            pg[te] = LogisticRegression(C=0.3, max_iter=500).fit(Xg[tr], yg[tr]).predict_proba(Xg[te])[:, 1]
        res["_supervised_LogReg_all_geom_cv5"] = {"auroc": round(float(roc_auc_score(yg, pg)), 4), "n_feats": len(g_cols)}
    return res


def eval_c03_thermodynamics(df: pd.DataFrame, targets: list, score_cols: list):
    """C03: Spearman/Pearson correlation of zero-shot LCE & geometric baselines vs dS_tr, dH_tr, T_tr."""
    out = {}
    for tcol in targets:
        if tcol not in df.columns:
            continue
        t_out = {}
        for scol in score_cols:
            if scol not in df.columns:
                continue
            req_cols = list(dict.fromkeys([tcol, scol, "n_heavy", "temp_K"]))
            sub = df[req_cols].dropna()
            if len(sub) < 8:
                continue
            x = sub[scol].to_numpy(float).reshape(-1)
            y = sub[tcol].to_numpy(float).reshape(-1)
            if np.std(x) < 1e-9 or np.std(y) < 1e-9:
                continue
            rho, p_rho = spearmanr(x, y)
            r, p_r = pearsonr(x, y)
            # Partial Spearman controlling for n_heavy & temp_K
            Z = StandardScaler().fit_transform(sub[["n_heavy", "temp_K"]].to_numpy(float))
            x_res = x - Ridge(alpha=1.0).fit(Z, x).predict(Z)
            y_res = y - Ridge(alpha=1.0).fit(Z, y).predict(Z)
            prho, pp = spearmanr(x_res, y_res)
            t_out[scol] = {
                "n": int(len(sub)),
                "spearman_rho": round(float(rho), 4), "p_spearman": float(f"{p_rho:.3e}"),
                "pearson_r": round(float(r), 4), "p_pearson": float(f"{p_r:.3e}"),
                "partial_rho_ctrl_size_T": round(float(prho), 4), "p_partial": float(f"{pp:.3e}"),
            }
        out[tcol] = t_out
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:2")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    c02_dir = Path("/data/disorderGNN/phase3/phase_transition_c02")
    p2_pt = Path("/data/disorderGNN/phase2/phase_transition")
    pre_root = Path("/data/disorderGNN/phase2/pretrained_models")

    # Discover ALL COMPLETED trained-LCE models (NEVER E8 whose entropy head is untrained; require pretrain_summary.json!)
    candidate_models = ["E5", "E5_nodist", "E9c", "E9b_lam0p1", "E9b_lam0p3", "E9b_lam1p0", "E9a_lam0p3"]
    avail_models = []
    for tag in candidate_models:
        ck = pre_root / tag / "seed_42" / "best_pretrained.pt"
        sm = pre_root / tag / "seed_42" / "pretrain_summary.json"
        if ck.exists() and (not tag.startswith("E9") or sm.exists()):
            avail_models.append((tag, ck))
    print(f"[35_eval_lce] Evaluating trained-LCE models: {[t for t, _ in avail_models]} on {device}", flush=True)

    # Load all 4 datasets
    df_c02 = pq.read_table(c02_dir / "c02_csd_pt_index.parquet").to_pandas()
    with np.load(c02_dir / "c02_csd_pt_graphs.npz", allow_pickle=False) as _z:
        g_c02 = {k: _z[k] for k in _z.files}

    df_pu = pq.read_table(p2_pt / "pu_pt_index.parquet").to_pandas()
    df_pu_ex = pq.read_table(c02_dir / "pu_pt_geom_baselines.parquet").to_pandas()
    df_pu = df_pu.merge(df_pu_ex.drop(columns=["refcode"]), on="sample_idx", how="left")
    with np.load(p2_pt / "pu_pt_graphs.npz", allow_pickle=False) as _z:
        g_pu = {k: _z[k] for k in _z.files}

    df_conf = pq.read_table(c02_dir / "pu_confirmed_pos_index.parquet").to_pandas()
    with np.load(c02_dir / "pu_confirmed_pos_graphs.npz", allow_pickle=False) as _z:
        g_conf = {k: _z[k] for k in _z.files}

    df_tp = pq.read_table(p2_pt / "tetraplastic_index.parquet").to_pandas()
    df_tp_ex = pq.read_table(c02_dir / "tetraplastic_geom_baselines.parquet").to_pandas()
    df_tp = df_tp.merge(df_tp_ex.drop(columns=["refcode"]), on="sample_idx", how="left")
    with np.load(p2_pt / "tetraplastic_graphs.npz", allow_pickle=False) as _z:
        g_tp = {k: _z[k] for k in _z.files}

    # Score every model across all 4 datasets at BOTH experimental T (`lce`) AND fixed T=200 K (`lce_T200`, ZERO temp shortcut!)
    for tag, ck_path in avail_models:
        model, kind = load_lce_model(tag, ck_path, device)
        for name, df_x, g_x in [("c02", df_c02, g_c02), ("pu", df_pu, g_pu), ("conf", df_conf, g_conf), ("tp", df_tp, g_tp)]:
            if len(df_x) == 0:
                continue
            sc = score_lce_dataset(model, kind, g_x, df_x["temp_K"].to_numpy(dtype=np.float32), device)
            for k, arr in sc.items():
                df_x[f"{tag}_{k}"] = arr
            sc200 = score_lce_dataset(model, kind, g_x, np.full(len(df_x), 200.0, dtype=np.float32), device)
            df_x[f"{tag}_lce_T200"] = sc200["lce"]
            df_x[f"{tag}_loc_mean_T200"] = sc200["loc_mean"]
            df_x[f"{tag}_cov_tr_mean_T200"] = sc200["cov_tr_mean"]
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Save enriched prediction tables
    pq.write_table(pa.Table.from_pandas(df_c02, preserve_index=False), c02_dir / "c02_csd_pt_scored.parquet")
    pq.write_table(pa.Table.from_pandas(df_pu, preserve_index=False), c02_dir / "pu_pt_scored.parquet")
    pq.write_table(pa.Table.from_pandas(df_conf, preserve_index=False), c02_dir / "pu_confirmed_pos_scored.parquet")
    pq.write_table(pa.Table.from_pandas(df_tp, preserve_index=False), c02_dir / "tetraplastic_scored.parquet")

    # =========================================================================
    # COMPILE COMPREHENSIVE AUDIT REPORT
    # =========================================================================
    report = {
        "models_evaluated": [t for t, _ in avail_models],
        "note_on_E8": "E8 is intentionally excluded because its entropy head was never trained (w_ent=0).",
        "note_on_PUmolecules": "PUmolecules nonPT entries are UNLABELED (PU setting), NOT confirmed experimental negatives.",
        "note_on_LCE_definition": "LCE is predicted latent configurational occupancy-distribution diversity (H_hat/ln2), NOT measured thermodynamic entropy.",
    }

    # 1. C02_CSD_PT (Independent CSD Low-T -> High-T Solid-Solid Phase Transitions vs Confirmed Single-Phase VT Negatives!)
    c02_res = {
        "n_total": len(df_c02),
        "n_pt_pos": int((df_c02["is_pt"] == 1).sum()),
        "n_nopt_confirmed_neg": int((df_c02["is_pt"] == 0).sum()),
        "zero_pretrain_overlap": True,
        "all_inputs_strictly_C04_pre_transition_ordered_lowT": True,
        "models": {},
        "geom_baselines": eval_geom_baselines(df_c02, "is_pt"),
        "by_pt_subtype": {},
        "confounder_audits": {},
    }
    for tag, _ in avail_models:
        c02_res["models"][tag] = {
            "LCE": bootstrap_auc_ap(df_c02["is_pt"].to_numpy(), df_c02[f"{tag}_lce"].to_numpy()),
            "LCE_T200_pure_struct": bootstrap_auc_ap(df_c02["is_pt"].to_numpy(), df_c02[f"{tag}_lce_T200"].to_numpy()),
            "loc_mean": bootstrap_auc_ap(df_c02["is_pt"].to_numpy(), df_c02[f"{tag}_loc_mean"].to_numpy()),
            "loc_max": bootstrap_auc_ap(df_c02["is_pt"].to_numpy(), df_c02[f"{tag}_loc_max"].to_numpy()),
            "cov_tr_mean": bootstrap_auc_ap(df_c02["is_pt"].to_numpy(), df_c02[f"{tag}_cov_tr_mean"].to_numpy()),
        }
        c02_res["confounder_audits"][tag] = confounder_controlled_audit(df_c02, f"{tag}_lce_T200", "is_pt")
    for st in sorted(df_c02[df_c02["is_pt"] == 1]["pt_subtype"].unique()):
        sub = df_c02[(df_c02["is_pt"] == 0) | (df_c02["pt_subtype"] == st)]
        c02_res["by_pt_subtype"][st] = {
            tag: {
                "LCE_Texp": bootstrap_auc_ap(sub["is_pt"].to_numpy(), sub[f"{tag}_lce"].to_numpy()),
                "LCE_T200": bootstrap_auc_ap(sub["is_pt"].to_numpy(), sub[f"{tag}_lce_T200"].to_numpy()),
            }
            for tag, _ in avail_models
        }
    report["benchmark_1_C02_CSD_PT_true_negatives_and_C04_lowT"] = c02_res

    # 2. PUmolecules (78 PT vs 312 UNLABELED + 9 Confirmed Positives from Unlabeled CSV!)
    pu_no_ov = df_pu[~df_pu["overlap_pretrain"]].copy()
    pu_c04 = df_pu[((df_pu["is_pt"] == 1) & (df_pu["is_pre_transition_ordered"])) | ((df_pu["is_pt"] == 0) & (~df_pu["has_disorder_csd"]))].copy()
    pu_res = {
        "full_PU_78_vs_312_unlabeled": {tag: {
            "LCE": bootstrap_auc_ap(df_pu["is_pt"].to_numpy(), df_pu[f"{tag}_lce"].to_numpy()),
            "LCE_T200_pure_struct": bootstrap_auc_ap(df_pu["is_pt"].to_numpy(), df_pu[f"{tag}_lce_T200"].to_numpy()),
            "loc_mean": bootstrap_auc_ap(df_pu["is_pt"].to_numpy(), df_pu[f"{tag}_loc_mean"].to_numpy()),
            "cov_tr_mean": bootstrap_auc_ap(df_pu["is_pt"].to_numpy(), df_pu[f"{tag}_cov_tr_mean"].to_numpy()),
        } for tag, _ in avail_models},
        "strict_zero_pretrain_overlap": {tag: {
            "LCE_Texp": bootstrap_auc_ap(pu_no_ov["is_pt"].to_numpy(), pu_no_ov[f"{tag}_lce"].to_numpy()),
            "LCE_T200": bootstrap_auc_ap(pu_no_ov["is_pt"].to_numpy(), pu_no_ov[f"{tag}_lce_T200"].to_numpy()),
        } for tag, _ in avail_models},
        "strict_C04_pre_transition_ordered": {tag: {
            "LCE_Texp": bootstrap_auc_ap(pu_c04["is_pt"].to_numpy(), pu_c04[f"{tag}_lce"].to_numpy()),
            "LCE_T200": bootstrap_auc_ap(pu_c04["is_pt"].to_numpy(), pu_c04[f"{tag}_lce_T200"].to_numpy()),
        } for tag, _ in avail_models},
        "confirmed_positives_from_unlabeled_vs_312_unlabeled": {},
        "geom_baselines_full": eval_geom_baselines(df_pu, "is_pt"),
        "geom_baselines_C04_ordered": eval_geom_baselines(pu_c04, "is_pt"),
        "confounder_audits": {tag: confounder_controlled_audit(pu_no_ov, f"{tag}_lce_T200", "is_pt") for tag, _ in avail_models},
    }
    if len(df_conf) > 0:
        unlab_df = df_pu[df_pu["is_pt"] == 0]
        for tag, _ in avail_models:
            y_cu = np.concatenate([np.ones(len(df_conf), dtype=int), np.zeros(len(unlab_df), dtype=int)])
            s_cu = np.concatenate([df_conf[f"{tag}_lce_T200"].to_numpy(), unlab_df[f"{tag}_lce_T200"].to_numpy()])
            u_vals = unlab_df[f"{tag}_lce_T200"].to_numpy()
            pcts = [round(float(np.mean(u_vals <= v) * 100.0), 1) for v in df_conf[f"{tag}_lce_T200"].to_numpy()]
            pu_res["confirmed_positives_from_unlabeled_vs_312_unlabeled"][tag] = {
                **bootstrap_auc_ap(y_cu, s_cu),
                "median_percentile_in_unlabeled": round(float(np.median(pcts)), 1),
                "per_crystal_percentiles": dict(zip(df_conf["refcode"].tolist(), pcts)),
            }
    report["benchmark_2_PUmolecules_PU_setting"] = pu_res

    # 3. TetraPlastiC (28 Plastic vs 23 Non-Plastic)
    tp_no_ov = df_tp[~df_tp["overlap_pretrain"]].copy()
    tp_c04 = df_tp[((df_tp["is_plastic"] == 1) & (df_tp["is_pre_transition_ordered"])) | ((df_tp["is_plastic"] == 0) & (~df_tp["has_disorder_csd"]))].copy()
    tp_res = {
        "full_n51": {tag: {
            "LCE": bootstrap_auc_ap(df_tp["is_plastic"].to_numpy(), df_tp[f"{tag}_lce"].to_numpy()),
            "LCE_T200_pure_struct": bootstrap_auc_ap(df_tp["is_plastic"].to_numpy(), df_tp[f"{tag}_lce_T200"].to_numpy()),
            "loc_mean": bootstrap_auc_ap(df_tp["is_plastic"].to_numpy(), df_tp[f"{tag}_loc_mean"].to_numpy()),
            "cov_tr_mean": bootstrap_auc_ap(df_tp["is_plastic"].to_numpy(), df_tp[f"{tag}_cov_tr_mean"].to_numpy()),
        } for tag, _ in avail_models},
        "strict_zero_pretrain_overlap_n47": {tag: {
            "LCE_Texp": bootstrap_auc_ap(tp_no_ov["is_plastic"].to_numpy(), tp_no_ov[f"{tag}_lce"].to_numpy()),
            "LCE_T200": bootstrap_auc_ap(tp_no_ov["is_plastic"].to_numpy(), tp_no_ov[f"{tag}_lce_T200"].to_numpy()),
        } for tag, _ in avail_models},
        "strict_C04_pre_transition_ordered": {tag: {
            "LCE_Texp": bootstrap_auc_ap(tp_c04["is_plastic"].to_numpy(), tp_c04[f"{tag}_lce"].to_numpy()),
            "LCE_T200": bootstrap_auc_ap(tp_c04["is_plastic"].to_numpy(), tp_c04[f"{tag}_lce_T200"].to_numpy()),
        } for tag, _ in avail_models},
        "geom_baselines_full": eval_geom_baselines(df_tp, "is_plastic"),
        "confounder_audits": {tag: confounder_controlled_audit(tp_no_ov, f"{tag}_lce_T200", "is_plastic") for tag, _ in avail_models},
    }
    report["benchmark_3_TetraPlastiC"] = tp_res

    # 4. C03 Thermodynamic Correlations (dS_tr, dH_tr, T_tr) on PUmolecules & TetraPlastiC!
    df_pu["dS_per_heavy"] = df_pu["dS_tr_J_molK"] / df_pu["n_heavy"].clip(lower=1)
    df_pu["dH_per_heavy"] = df_pu["dH_tr_kJ"] / df_pu["n_heavy"].clip(lower=1)
    df_tp["S_per_heavy"] = df_tp["S_tr_cal_molK"] / df_tp["n_heavy"].clip(lower=1)
    lce_cols = [f"{t}_lce" for t, _ in avail_models] + [f"{t}_loc_mean" for t, _ in avail_models] + [f"{t}_cov_tr_mean" for t, _ in avail_models]
    geom_cols = ["n_heavy", "n_rot", "rot_per_heavy", "sphericity", "heavy_packing_frac", "free_vol_per_heavy", "density_calc", "temp_K", "inter_vdw_mean", "stiff_trace"]
    report["benchmark_4_C03_thermodynamics"] = {
        "PUmolecules_n43": eval_c03_thermodynamics(df_pu[df_pu["is_pt"] == 1], ["dS_tr_J_molK", "dS_per_heavy", "dH_tr_kJ", "dH_per_heavy", "T_tr_K"], lce_cols + geom_cols),
        "TetraPlastiC_plastic_n28": eval_c03_thermodynamics(df_tp[df_tp["is_plastic"] == 1], ["S_tr_cal_molK", "S_per_heavy", "H_tr_kcal_mol", "T_tr_K"], lce_cols + geom_cols),
    }

    report["elapsed_seconds"] = round(time.time() - t0, 2)
    with open(c02_dir / "lce_c02_c04_audit_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("\n=== LCE C02-C04 AUDIT COMPLETE ===", flush=True)
    # Print concise executive table to stdout
    print(json.dumps({
        "models": report["models_evaluated"],
        "C02_CSD_PT_LCE": {t: c02_res["models"][t]["LCE"] for t, _ in avail_models},
        "C02_top_geom_baselines": {k: v.get("auroc_best_dir", v.get("auroc")) for k, v in sorted(c02_res["geom_baselines"].items(), key=lambda kv: -kv[1].get("auroc_best_dir", kv[1].get("auroc", 0)))[:6]},
        "C02_confounder_audits": {t: {"resid_auc": c02_res["confounder_audits"][t].get("residualized_score", {}).get("auroc"), "matched_auc": c02_res["confounder_audits"][t].get("nn_matched_cohort", {}).get("auroc"), "delta_cv5": c02_res["confounder_audits"][t].get("cv5_delta_auroc")} for t, _ in avail_models},
        "PU_zero_ov_LCE_T200": {t: pu_res["strict_zero_pretrain_overlap"][t]["LCE_T200"]["auroc"] for t, _ in avail_models},
        "PU_C04_pretrans_LCE_T200": {t: pu_res["strict_C04_pre_transition_ordered"][t]["LCE_T200"]["auroc"] for t, _ in avail_models},
        "PU_9_confirmed_pos_T200": {t: {"auroc": pu_res["confirmed_positives_from_unlabeled_vs_312_unlabeled"][t]["auroc"], "med_pct": pu_res["confirmed_positives_from_unlabeled_vs_312_unlabeled"][t]["median_percentile_in_unlabeled"]} for t, _ in avail_models},
        "TetraPlastiC_zero_ov_LCE_T200": {t: tp_res["strict_zero_pretrain_overlap_n47"][t]["LCE_T200"]["auroc"] for t, _ in avail_models},
        "TetraPlastiC_C04_pretrans_LCE_T200": {t: tp_res["strict_C04_pre_transition_ordered"][t]["LCE_T200"]["auroc"] for t, _ in avail_models},
        "TetraPlastiC_sphericity_auc": tp_res["geom_baselines_full"].get("sphericity"),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
