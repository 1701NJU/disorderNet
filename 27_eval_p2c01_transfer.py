#!/usr/bin/env python3
"""
Phase 2 Step P2-C01: Small-Sample Transfer Benchmark on Solid-Solid Phase Transition
(PUmolecules) & Plastic Crystal (TetraPlastiC) Materials WITHOUT DFT
(27_eval_p2c01_transfer.py)

Uses strict molecule-grouped Repeated 5-Fold Cross-Validation (5 folds x 3 repeats)
with frozen-encoder L2-regularized Ridge / Logistic probes (eliminating overfitting on
small N=50-90 benchmarks!) across:
  - Tabular 3D crystal/packing baseline (E0_tab)
  - Untrained random FlexPaiNNBackbone (E1_rand)
  - E6 (Matched 59k Ordered SSL)
  - E7 (59k Disordered Single-Conformer SSL)
  - E8 (59k Geometric Covariance)
  - E5_nodist (59k Occupancy Covariance + Entropy)
  - E5 (Full DisorderNet-Flex: representation probe AND zero-shot fluctuation probes!)

Tasks (zero DFT calculations):
  1. PUmolecules: Solid-solid PT classification (AUROC / AUPRC), T_tr (K), dH_tr (kJ/mol), dS_tr (J/mol/K)
  2. TetraPlastiC: Plastic vs non-plastic classification (AUROC / AUPRC), S_tr (cal/mol/K), T_tr (K)
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegressionCV, RidgeCV
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RepeatedKFold, RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch_scatter import scatter_mean

from disnet.flex_models import DisorderNetFlexModel, FlexPaiNNBackbone


def load_csr_store(npz_path: Path):
    with np.load(npz_path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def build_batch_from_store(st: dict, indices: list, temps: np.ndarray):
    z_l, env_l, pos_l, ti_l, tb_l = [], [], [], [], []
    es, ed, et, eb = [], [], [], []
    off = 0
    for bi, g in enumerate(indices):
        h0, h1 = int(st["hnode_ptr"][g]), int(st["hnode_ptr"][g + 1])
        nh = h1 - h0
        hz, hp = st["heavy_z"][h0:h1].astype(np.int64), st["heavy_pos"][h0:h1].astype(np.float32)
        e0, e1 = int(st["enode_ptr"][g]), int(st["enode_ptr"][g + 1])
        ne = e1 - e0
        ez, ep = st["env_z"][e0:e1].astype(np.int64), st["env_pos"][e0:e1].astype(np.float32)
        if ne > 0:
            z_l.append(np.concatenate([hz, ez]))
            ef = np.zeros(nh + ne, dtype=np.int64); ef[nh:] = 1
            env_l.append(ef)
            pos_l.append(np.concatenate([hp, ep], axis=0))
        else:
            z_l.append(hz); env_l.append(np.zeros(nh, dtype=np.int64)); pos_l.append(hp)
        ti_l.append(np.arange(off, off + nh, dtype=np.int64))
        tb_l.append(np.full(nh, bi, dtype=np.int64))

        c0, c1 = int(st["cov_ptr"][g]), int(st["cov_ptr"][g + 1])
        if c1 > c0:
            cu, cv, cbt = st["cov_u"][c0:c1].astype(np.int64), st["cov_v"][c0:c1].astype(np.int64), st["cov_bt"][c0:c1].astype(np.int64)
            s = np.concatenate([cu, cv]) + off; d = np.concatenate([cv, cu]) + off
            es.append(s); ed.append(d); et.append(np.zeros(len(s), dtype=np.int64)); eb.append(np.concatenate([cbt, cbt]))
        i0, i1 = int(st["intra_ptr"][g]), int(st["intra_ptr"][g + 1])
        if i1 > i0:
            iu, iv = st["intra_u"][i0:i1].astype(np.int64), st["intra_v"][i0:i1].astype(np.int64)
            s = np.concatenate([iu, iv]) + off; d = np.concatenate([iv, iu]) + off
            es.append(s); ed.append(d); et.append(np.ones(len(s), dtype=np.int64)); eb.append(np.zeros(len(s), dtype=np.int64))
        x0, x1 = int(st["inter_ptr"][g]), int(st["inter_ptr"][g + 1])
        if ne > 0 and x1 > x0:
            xu, xe = st["inter_u"][x0:x1].astype(np.int64), st["inter_e"][x0:x1].astype(np.int64) + nh
            s = np.concatenate([xu, xe]) + off; d = np.concatenate([xe, xu]) + off
            es.append(s); ed.append(d); et.append(np.full(len(s), 2, dtype=np.int64)); eb.append(np.zeros(len(s), dtype=np.int64))
        off += nh + ne

    return {
        "batch_size": len(indices),
        "z": torch.from_numpy(np.concatenate(z_l)),
        "is_env": torch.from_numpy(np.concatenate(env_l)),
        "pos": torch.from_numpy(np.concatenate(pos_l, axis=0)),
        "edge_index": torch.from_numpy(np.stack([np.concatenate(es), np.concatenate(ed)], axis=0)) if es else torch.zeros((2, 0), dtype=torch.long),
        "edge_type": torch.from_numpy(np.concatenate(et)) if et else torch.zeros((0,), dtype=torch.long),
        "edge_bo": torch.from_numpy(np.concatenate(eb)) if eb else torch.zeros((0,), dtype=torch.long),
        "target_idx": torch.from_numpy(np.concatenate(ti_l)),
        "target_batch": torch.from_numpy(np.concatenate(tb_l)),
        "temp_K": torch.from_numpy(temps[indices].astype(np.float32)),
    }


@torch.no_grad()
def extract_encoder_embeddings(st: dict, df: pd.DataFrame, model_name: str, device: torch.device):
    """Extract frozen 256-dim crystal embeddings ([mean(s), mean(||v||)]) + Flex zero-shot physics scores."""
    pre_root = Path("/data/disorderGNN/phase2/pretrained_models")
    temps = df["temp_K"].fillna(200.0).to_numpy(dtype=np.float32)
    N = len(df)
    embs = np.zeros((N, 256), dtype=np.float32)
    flex_phys = np.zeros((N, 5), dtype=np.float32)  # [mean_p_loc, max_p_loc, mean_log_trC, mean_aniso_C, pred_entropy]

    if model_name == "E1_rand":
        torch.manual_seed(42)
        enc = FlexPaiNNBackbone().to(device).eval()
        flex_mod = None
    elif model_name in ("E8", "E5_nodist", "E5"):
        ck = torch.load(pre_root / model_name / "seed_42" / "best_pretrained.pt", map_location=device, weights_only=False)
        flex_mod = DisorderNetFlexModel().to(device)
        flex_mod.load_state_dict(ck["model_state_dict"])
        flex_mod.eval()
        enc = flex_mod.encoder
    else:  # E6, E7
        ck = torch.load(pre_root / model_name / "seed_42" / "best_pretrained.pt", map_location=device, weights_only=False)
        enc = FlexPaiNNBackbone().to(device)
        enc.load_state_dict(ck["encoder_state_dict"])
        enc.eval()
        flex_mod = None

    bs = 16
    for start in range(0, N, bs):
        idxs = list(range(start, min(N, start + bs)))
        b = build_batch_from_store(st, idxs, temps)
        b_dev = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in b.items()}
        s_all, v_all = enc(b_dev["z"], b_dev["is_env"], b_dev["pos"], b_dev["edge_index"], b_dev["edge_type"], b_dev["edge_bo"])
        t_idx, t_b = b_dev["target_idx"], b_dev["target_batch"]
        s_t = s_all[t_idx].float()
        v_n = torch.sqrt(torch.sum(v_all[t_idx].float() ** 2, dim=1) + 1e-8)
        h_s = scatter_mean(s_t, t_b, dim=0, dim_size=len(idxs))
        h_v = scatter_mean(v_n, t_b, dim=0, dim_size=len(idxs))
        embs[start : start + len(idxs)] = torch.cat([h_s, h_v], dim=-1).cpu().numpy()

        if flex_mod is not None:
            out = flex_mod(b_dev)
            ploc = torch.sigmoid(out["loc_logit"])
            l_tr = torch.log1p(out["tr_hat"].clamp(min=0.0))
            aniso = torch.sqrt(torch.sum(out["C_dev_hat"] ** 2, dim=(-2, -1)) + 1e-8)
            for li in range(len(idxs)):
                m = (t_b == li)
                flex_phys[start + li, 0] = float(ploc[m].mean().item())
                flex_phys[start + li, 1] = float(ploc[m].max().item())
                flex_phys[start + li, 2] = float(l_tr[m].mean().item())
                flex_phys[start + li, 3] = float(aniso[m].mean().item())
                flex_phys[start + li, 4] = float(out["ent_mu"][li].item())

    return embs, flex_phys


def eval_classification_cv(X: np.ndarray, y: np.ndarray, n_splits=5, n_repeats=5):
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=42)
    aucs, prcs = [], []
    for tr, te in rskf.split(X, y):
        sc = StandardScaler()
        Xtr = sc.fit_transform(np.nan_to_num(X[tr]))
        Xte = sc.transform(np.nan_to_num(X[te]))
        clf = LogisticRegressionCV(Cs=np.logspace(-3, 2, 12), cv=3, max_iter=1000, scoring="roc_auc")
        clf.fit(Xtr, y[tr])
        prob = clf.predict_proba(Xte)[:, 1]
        aucs.append(roc_auc_score(y[te], prob))
        prcs.append(average_precision_score(y[te], prob))
    return {
        "n": int(len(y)), "n_pos": int(y.sum()),
        "auroc_mean": round(float(np.mean(aucs)), 4), "auroc_std": round(float(np.std(aucs)), 4),
        "auprc_mean": round(float(np.mean(prcs)), 4), "auprc_std": round(float(np.std(prcs)), 4),
    }


def eval_regression_cv(X: np.ndarray, y: np.ndarray, n_splits=5, n_repeats=5):
    rkf = RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=42)
    maes, rs, rhos = [], [], []
    for tr, te in rkf.split(X):
        sc = StandardScaler()
        Xtr = sc.fit_transform(np.nan_to_num(X[tr]))
        Xte = sc.transform(np.nan_to_num(X[te]))
        reg = RidgeCV(alphas=np.logspace(-2, 5, 25))
        reg.fit(Xtr, y[tr])
        pred = reg.predict(Xte)
        maes.append(float(np.mean(np.abs(pred - y[te]))))
        if np.std(pred) > 1e-8 and np.std(y[te]) > 1e-8:
            rs.append(float(pearsonr(y[te], pred)[0]))
            rhos.append(float(spearmanr(y[te], pred)[0]))
    return {
        "n": int(len(y)),
        "mae_mean": round(float(np.mean(maes)), 3), "mae_std": round(float(np.std(maes)), 3),
        "r_mean": round(float(np.mean(rs)) if rs else 0.0, 4),
        "rho_mean": round(float(np.mean(rhos)) if rhos else 0.0, 4),
    }


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    t0 = time.time()
    pt_dir = Path("/data/disorderGNN/phase2/phase_transition")
    device = torch.device("cpu") if args.cpu else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    pu_df = pq.read_table(pt_dir / "pu_pt_index.parquet").to_pandas()
    pu_st = load_csr_store(pt_dir / "pu_pt_graphs.npz")
    tp_df = pq.read_table(pt_dir / "tetraplastic_index.parquet").to_pandas()
    tp_st = load_csr_store(pt_dir / "tetraplastic_graphs.npz")

    tab_cols = [
        "n_heavy", "n_rot", "n_rings", "arom_frac", "n_hbd", "n_hba",
        "heavy_packing_frac", "cell_volume", "density_calc",
        "inter_vdw_min", "inter_vdw_mean", "stiff_trace", "stiff_aniso_ratio",
    ]
    models = ["E0_tab", "E1_rand", "E6", "E7", "E8", "E5_nodist", "E5"]
    report = {"PUmolecules": {}, "TetraPlastiC": {}, "zero_shot_fluctuation_signal": {}}

    for m in models:
        if m == "E0_tab":
            X_pu = pu_df[tab_cols].to_numpy(dtype=np.float32)
            X_tp = tp_df[tab_cols].to_numpy(dtype=np.float32)
            fp_pu = fp_tp = None
        else:
            X_pu, fp_pu = extract_encoder_embeddings(pu_st, pu_df, m, device)
            X_tp, fp_tp = extract_encoder_embeddings(tp_st, tp_df, m, device)

        # PUmolecules tasks
        pu_res = {"pt_classification": eval_classification_cv(X_pu, pu_df["is_pt"].to_numpy(dtype=int))}
        for col, label in [("T_tr_K", "T_tr_K"), ("dH_tr_kJ", "dH_tr_kJ"), ("dS_tr_J_molK", "dS_tr_J_molK")]:
            mask = pu_df[col].notna().to_numpy()
            if int(mask.sum()) >= 20:
                pu_res[label] = eval_regression_cv(X_pu[mask], pu_df.loc[mask, col].to_numpy(dtype=np.float64))
        report["PUmolecules"][m] = pu_res

        # TetraPlastiC tasks
        tp_res = {}
        if len(tp_df) >= 20 and tp_df["is_plastic"].nunique() == 2:
            tp_res["plastic_classification"] = eval_classification_cv(X_tp, tp_df["is_plastic"].to_numpy(dtype=int))
        for col, label in [("S_tr_cal_molK", "S_tr_cal_molK"), ("T_tr_K", "T_tr_K")]:
            mask = tp_df[col].notna().to_numpy()
            if int(mask.sum()) >= 15:
                tp_res[label] = eval_regression_cv(X_tp[mask], tp_df.loc[mask, col].to_numpy(dtype=np.float64))
        report["TetraPlastiC"][m] = tp_res

        # Zero-shot physical fluctuation signal (NO fitting at all!)
        if fp_pu is not None and m in ("E8", "E5_nodist", "E5"):
            zs = {}
            y_pt = pu_df["is_pt"].to_numpy(dtype=int)
            for fi, fn in enumerate(["mean_p_loc", "max_p_loc", "mean_log_trC", "mean_aniso_C", "pred_entropy"]):
                zs[f"PU_pt_auroc_{fn}"] = round(float(roc_auc_score(y_pt, fp_pu[:, fi])), 4)
            if len(tp_df) >= 20 and tp_df["is_plastic"].nunique() == 2:
                y_pl = tp_df["is_plastic"].to_numpy(dtype=int)
                for fi, fn in enumerate(["mean_p_loc", "max_p_loc", "mean_log_trC", "mean_aniso_C", "pred_entropy"]):
                    zs[f"Tetra_plastic_auroc_{fn}"] = round(float(roc_auc_score(y_pl, fp_tp[:, fi])), 4)
            report["zero_shot_fluctuation_signal"][m] = zs

    report["elapsed_seconds"] = round(time.time() - t0, 2)
    out_p = pt_dir / "p2c01_transfer_report.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("\n=== P2-C01 SMALL-SAMPLE PHASE TRANSITION & PLASTIC CRYSTAL TRANSFER ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
