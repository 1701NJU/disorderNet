#!/usr/bin/env python3
"""
Phase 3 Step 33 (P0/P1 Core Application 1): Evaluate `CrystalSwitch-Bench`
  - CS-2: Multi-Environment Ranking (M >= 3) on Ordered (4 axes + non-switching controls) & Disordered Tiers
  - CS-3a: Strict Cross-Environment Blind Conformer Transfer (target env conformer hidden!)
  - CS-3b: Pure De Novo RDKit-MMFF94 Blind Conformer Templates (ZERO experimental conformers!)
  - Baselines: 3-seed D3 vs 3-seed D1 (isolated) vs Steric_minDist vs Soft-Core VdW Repulsion Energy
  - P1 Controlled Environment Ablations (model sensitivity Delta S_AB, NOT raw interaction energy!)
    decomposing Direct Partner vs Host-Self-Packing vs H-Bond vs pi-pi contributions + design-rule stats!
(33_eval_crystalswitch_bench.py)
"""

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from scipy.spatial import cKDTree
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import roc_auc_score

from importlib.machinery import SourceFileLoader

m13 = SourceFileLoader("m13", "/data/disorderGNN/13_build_thermal_expansion_dataset.py").load_module()
m23 = SourceFileLoader("m23", "/data/disorderGNN/23_routeB_align_and_eval_switching.py").load_module()
from disnet.models import build_model

CUTOFF = 6.0


def load_ensemble(model_name: str, device: torch.device):
    models = []
    for seed in (42, 123, 2026):
        ckpt = Path(f"/data/disorderGNN/phase1/runs/{model_name}/seed_{seed}/best_model.pt")
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        m = build_model(model_name).to(device)
        m.load_state_dict(ck["model_state_dict"], strict=True)
        m.eval()
        models.append(m)
    return models


@torch.no_grad()
def predict_d_ens(models, batch, device):
    b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
    vals = []
    for m in models:
        out = m(b)
        val = out["delta"] if isinstance(out, dict) else out
        vals.append(float(val.reshape(-1)[0].item()))
    return float(np.mean(vals))


def steric_metrics(hz: np.ndarray, posA: np.ndarray, posB: np.ndarray, ez: np.ndarray, epos: np.ndarray, flex_mask: np.ndarray):
    """
    Compute BOTH:
      1. Raw minimum intermolecular distance difference (min_d_A - min_d_B) on flexible atoms
      2. Physics-based Soft-Core VdW Repulsion Energy difference: E_vdw(B) - E_vdw(A)
         where E_vdw(X) = sum_{i in flex, j in env} max(0, 0.90*(r_i + r_j) - d_ij)^2
         (positive score favors A, negative favors B — stronger steric baseline!)
      3. Direct H-bond (<3.3 A polar-polar) & pi-pi (<4.2 A arom-arom) contact counts for A vs B
    """
    if len(ez) == 0 or not np.any(flex_mask):
        return 10.0, 10.0, 0.0, 0.0
    pA = posA[flex_mask].astype(np.float64)
    pB = posB[flex_mask].astype(np.float64)
    r_flex = np.array([m13.VDW_RADII.get(int(z), 1.80) for z in hz[flex_mask]], dtype=np.float64)
    r_env = np.array([m13.VDW_RADII.get(int(z), 1.80) for z in ez], dtype=np.float64)

    dA_mat = np.linalg.norm(pA[:, None, :] - epos[None, :, :], axis=-1)
    dB_mat = np.linalg.norm(pB[:, None, :] - epos[None, :, :], axis=-1)
    min_dA = float(np.min(dA_mat))
    min_dB = float(np.min(dB_mat))

    # VdW soft-core overlap energy
    r_sum = 0.90 * (r_flex[:, None] + r_env[None, :])
    ovA = np.maximum(0.0, r_sum - dA_mat)
    ovB = np.maximum(0.0, r_sum - dB_mat)
    eA = float(np.sum(ovA * ovA))
    eB = float(np.sum(ovB * ovB))
    return min_dA, min_dB, float(min_dA - min_dB), float(eB - eA)


def contact_counts_ab(hz: np.ndarray, harom: np.ndarray, pos: np.ndarray, ez: np.ndarray, epos: np.ndarray, earom: np.ndarray, flex_mask: np.ndarray):
    """Count flexible-moiety H-bond (<3.3 A) & pi-pi (<4.2 A) contacts for conformer `pos`."""
    if len(ez) == 0:
        return 0, 0
    pf = pos[flex_mask].astype(np.float64)
    zf = hz[flex_mask]
    af = harom[flex_mask]
    pol_h = np.isin(zf, [7, 8, 9, 16])
    pol_e = np.isin(ez, [7, 8, 9, 16, 17])
    n_hb = 0
    if np.any(pol_h) and np.any(pol_e):
        d = np.linalg.norm(pf[pol_h][:, None, :] - epos[pol_e][None, :, :], axis=-1)
        n_hb = int(np.sum((d >= 2.2) & (d <= 3.3)))
    n_pi = 0
    if np.any(af > 0) and np.any(earom > 0):
        d = np.linalg.norm(pf[af > 0][:, None, :] - epos[earom > 0][None, :, :], axis=-1)
        n_pi = int(np.sum((d >= 3.0) & (d <= 4.2)))
    return n_hb, n_pi


def ndcg_at_k(rels: np.ndarray, scores: np.ndarray, k: int = 3) -> float:
    order = np.argsort(-scores)
    r_ord = rels[order][:k]
    r_ideal = np.sort(rels)[::-1][:k]
    discounts = 1.0 / np.log2(np.arange(2, len(r_ord) + 2))
    dcg = float(np.sum((2.0 ** r_ord - 1.0) * discounts))
    idcg = float(np.sum((2.0 ** r_ideal - 1.0) * discounts))
    return dcg / idcg if idcg > 1e-12 else 0.0


def eval_family_ranking(df_envs: pd.DataFrame, score_col: str, label_col: str = "true_label"):
    """
    Symmetric multi-environment ranking metrics across families (M >= 3):
      - Evaluates BOTH target=A (rank descending by score) AND target=B (rank ascending by score)
      - Computes Top-1 Hit, MRR, NDCG@3, within-family AUROC, per-env binary Acc, bilateral fam Acc
      - Plus 1,000-resample family-clustered bootstrap 95% CIs!
    """
    fam_stats = []
    for fid, grp in df_envs.groupby("fam_id", sort=False):
        y = grp[label_col].to_numpy(dtype=np.float64)
        s = grp[score_col].to_numpy(dtype=np.float64)
        if len(y) < 2 or len(np.unique(y)) < 2:
            continue

        # Target A: rel = y (1 for A, 0 for B), higher score better
        ordA = np.argsort(-s)
        top1_A = float(y[ordA[0]] == 1.0)
        posA = np.where(y[ordA] == 1.0)[0]
        mrr_A = 1.0 / (float(posA[0]) + 1.0) if len(posA) else 0.0
        ndcg3_A = ndcg_at_k(y, s, k=3)

        # Target B: rel = 1 - y (1 for B, 0 for A), lower score better (higher -s)
        yB = 1.0 - y
        ordB = np.argsort(s)
        top1_B = float(yB[ordB[0]] == 1.0)
        posB = np.where(yB[ordB] == 1.0)[0]
        mrr_B = 1.0 / (float(posB[0]) + 1.0) if len(posB) else 0.0
        ndcg3_B = ndcg_at_k(yB, -s, k=3)

        auc = float(roc_auc_score(y.astype(int), s))
        env_acc = float(np.mean((s > 0) == (y == 1.0)))
        # Bilateral reversal: max score on A envs > 0 AND min score on B envs < 0
        bilat = float((np.max(s[y == 1.0]) > 0.0) and (np.min(s[y == 0.0]) < 0.0))
        fam_stats.append({
            "fam_id": fid, "n_envs": len(y),
            "top1": 0.5 * (top1_A + top1_B),
            "mrr": 0.5 * (mrr_A + mrr_B),
            "ndcg3": 0.5 * (ndcg3_A + ndcg3_B),
            "auroc": auc,
            "env_acc": env_acc,
            "bilateral": bilat,
            "n_correct_envs": float(np.sum((s > 0) == (y == 1.0))),
        })
    if not fam_stats:
        return {"n_fams": 0, "n_envs": 0}
    fs = pd.DataFrame(fam_stats)
    rng = np.random.default_rng(2026)
    n_f = len(fs)
    out = {"n_fams": int(n_f), "n_envs": int(fs["n_envs"].sum())}
    for m in ("top1", "mrr", "ndcg3", "auroc", "bilateral"):
        arr = fs[m].to_numpy()
        boots = np.array([arr[rng.integers(0, n_f, size=n_f)].mean() for _ in range(1000)])
        out[m] = round(float(arr.mean()), 4)
        out[f"{m}_ci95"] = [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)]
    # Micro per-environment accuracy with family-cluster bootstrap CI
    nc = fs["n_correct_envs"].to_numpy()
    ne = fs["n_envs"].to_numpy()
    boots_e = []
    for _ in range(1000):
        idx = rng.integers(0, n_f, size=n_f)
        boots_e.append(nc[idx].sum() / ne[idx].sum())
    out["env_acc"] = round(float(nc.sum() / ne.sum()), 4)
    out["env_acc_ci95"] = [round(float(np.percentile(boots_e, 2.5)), 4), round(float(np.percentile(boots_e, 97.5)), 4)]
    return out


def eval_disordered_multienv(df_denv: pd.DataFrame, score_col: str):
    """Evaluate quantitative continuous occupancy ranking across M >= 3 disordered environments."""
    fams = []
    pair_correct, pair_total = 0, 0
    for fid, grp in df_denv.groupby("fam_id", sort=False):
        y = grp["logit_A_exp"].to_numpy(dtype=np.float64)
        p = grp["p_A_exp"].to_numpy(dtype=np.float64)
        s = grp[score_col].to_numpy(dtype=np.float64)
        if len(y) < 3 or np.std(y) < 1e-6:
            continue
        rho = float(spearmanr(y, s)[0]) if np.std(s) > 1e-9 else 0.0
        tau = float(kendalltau(y, s)[0]) if np.std(s) > 1e-9 else 0.0
        top1_A = float(np.argmax(s) == np.argmax(y))
        top1_B = float(np.argmin(s) == np.argmin(y))
        # Normalized gain in [0, 1] for continuous NDCG@3
        relA = (p - p.min()) / max(p.max() - p.min(), 1e-6)
        relB = (p.max() - p) / max(p.max() - p.min(), 1e-6)
        ndcg3 = 0.5 * (ndcg_at_k(relA, s, k=3) + ndcg_at_k(relB, -s, k=3))
        # Pairwise shift direction accuracy for pairs with |dp| >= 0.05
        for i in range(len(p)):
            for j in range(i + 1, len(p)):
                if abs(p[i] - p[j]) >= 0.05:
                    pair_total += 1
                    if (p[i] - p[j]) * (s[i] - s[j]) > 0:
                        pair_correct += 1
        p_hat = 1.0 / (1.0 + np.exp(-np.clip(s, -20.0, 20.0)))
        mae_p = float(np.mean(np.abs(p_hat - p)))
        fams.append({"rho": rho, "tau": tau, "top1": 0.5 * (top1_A + top1_B), "ndcg3": ndcg3, "mae_p": mae_p})
    if not fams:
        return {"n_fams": 0}
    fdf = pd.DataFrame(fams)
    return {
        "n_fams": len(fdf),
        "mean_spearman_rho": round(float(fdf["rho"].mean()), 4),
        "median_spearman_rho": round(float(fdf["rho"].median()), 4),
        "mean_kendall_tau": round(float(fdf["tau"].mean()), 4),
        "top1_hit": round(float(fdf["top1"].mean()), 4),
        "ndcg3": round(float(fdf["ndcg3"].mean()), 4),
        "pairwise_shift_acc_dp0p05": round(float(pair_correct / max(pair_total, 1)), 4),
        "n_pairs_dp0p05": int(pair_total),
        "mae_pA": round(float(fdf["mae_p"].mean()), 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:2")
    args = parser.parse_args()

    t0 = time.time()
    cs_dir = Path("/data/disorderGNN/phase3/crystalswitch_bench")
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[33_eval_crystalswitch] Loading 3-seed D3 & D1 ensembles on {device}...", flush=True)
    d3_ens = load_ensemble("D3", device)
    d1_ens = load_ensemble("D1", device)

    # =========================================================================
    # TIER A: CS-Ordered-MultiEnv (CS-2, CS-3a Blind, CS-3b RDKit-MMFF94, Controls, Ablations)
    # =========================================================================
    df_fam = pq.read_table(cs_dir / "cs_ordered_families.parquet").to_pandas()
    df_env = pq.read_table(cs_dir / "cs_ordered_envs.parquet").to_pandas()
    with np.load(cs_dir / "cs_ordered_graphs.npz", allow_pickle=False) as _z:
        g = {k: _z[k] for k in _z.files}

    fam_map = {int(r.fam_id): r for r in df_fam.itertuples(index=False)}
    print(f"[Tier A] Scoring {len(df_env):,} environments across {len(df_fam):,} M>=3 families...", flush=True)

    # Pre-cache D1 isolated score per family (depends ONLY on conformer A/B & T, NOT env!)
    d1_cache = {}
    scored_rows = []
    ablation_rows = []

    for r in df_env.itertuples(index=False):
        e_i = int(r.env_idx)
        f_i = int(r.fam_id)
        fr = fam_map[f_i]

        h0, h1 = int(g["fam_hz_ptr"][f_i]), int(g["fam_hz_ptr"][f_i + 1])
        c0, c1 = int(g["fam_cov_ptr"][f_i]), int(g["fam_cov_ptr"][f_i + 1])
        hz = g["fam_hz"][h0:h1]
        harom = g["fam_harom"][h0:h1]
        core_m = g["fam_core"][h0:h1]
        flex_m = ~core_m
        cu, cv, cbt = g["fam_cu"][c0:c1].astype(np.int64), g["fam_cv"][c0:c1].astype(np.int64), g["fam_cbt"][c0:c1].astype(np.uint8)
        if len(cu) > 0:
            ei = np.stack([np.concatenate([cu, cv]), np.concatenate([cv, cu])], axis=0)
            bt = np.concatenate([cbt, cbt])
        else:
            ei = np.zeros((2, 0), dtype=np.int64)
            bt = np.zeros((0,), dtype=np.uint8)

        ep0, ep1 = int(g["env_hpos_ptr"][e_i]), int(g["env_hpos_ptr"][e_i + 1])
        ee0, ee1 = int(g["env_e_ptr"][e_i]), int(g["env_e_ptr"][e_i + 1])
        posA = g["env_hpos_A"][ep0:ep1].astype(np.float64)
        posB = g["env_hpos_B"][ep0:ep1].astype(np.float64)
        posA_bld = g["env_hpos_A_blind"][ep0:ep1].astype(np.float64)
        posB_bld = g["env_hpos_B_blind"][ep0:ep1].astype(np.float64)
        posA_mmff = g["env_hpos_A_mmff"][ep0:ep1].astype(np.float64)
        posB_mmff = g["env_hpos_B_mmff"][ep0:ep1].astype(np.float64)

        ez = g["env_z"][ee0:ee1]
        epos = g["env_pos"][ee0:ee1].astype(np.float64)
        erole = g["env_role"][ee0:ee1]
        earom = g["env_arom"][ee0:ee1]
        tk = float(r.temp_K)

        # Helper to filter env atoms within 6 A of candidate pair (A, B)
        def eval_pair_in_env(pA, pB, keep_mask=None):
            if keep_mask is not None:
                ez_s, ep_s = ez[keep_mask], epos[keep_mask]
            else:
                ez_s, ep_s = ez, epos
            if len(ez_s) > 0:
                both = np.concatenate([pA, pB], axis=0)
                ds, _ = cKDTree(both).query(ep_s, k=1)
                w6 = ds <= CUTOFF
                ez_s, ep_s = ez_s[w6], ep_s[w6]
            b = m23.make_d3_single_batch(hz, ei, bt, flex_m, pA, pB, ez_s, ep_s, tk, use_env=True)
            return predict_d_ens(d3_ens, b, device)

        # 1. CS-2 Standard Multi-Env Ranking (canonical A & B docked on env m's rigid core)
        s_d3_cs2 = eval_pair_in_env(posA, posB)
        b_d1 = m23.make_d3_single_batch(hz, ei, bt, flex_m, posA, posB, np.zeros((0,), dtype=np.uint8), np.zeros((0, 3), dtype=np.float64), tk, use_env=False)
        s_d1_cs2 = predict_d_ens(d1_ens, b_d1, device)
        mdA, mdB, s_ster_min, s_ster_vdw = steric_metrics(hz, posA, posB, ez, epos, flex_m)
        hbA, piA = contact_counts_ab(hz, harom, posA, ez, epos, earom, flex_m)
        hbB, piB = contact_counts_ab(hz, harom, posB, ez, epos, earom, flex_m)

        # 2. CS-3a Strict Cross-Environment Blind Conformer Transfer!
        if bool(r.cs3a_strict_blind):
            s_d3_cs3a = eval_pair_in_env(posA_bld, posB_bld)
            b_d1_b = m23.make_d3_single_batch(hz, ei, bt, flex_m, posA_bld, posB_bld, np.zeros((0,), dtype=np.uint8), np.zeros((0, 3), dtype=np.float64), tk, use_env=False)
            s_d1_cs3a = predict_d_ens(d1_ens, b_d1_b, device)
            mdA_b, mdB_b, s_ster_min_b, s_ster_vdw_b = steric_metrics(hz, posA_bld, posB_bld, ez, epos, flex_m)
        else:
            s_d3_cs3a = s_d3_cs2
            s_d1_cs3a = s_d1_cs2
            mdA_b, mdB_b, s_ster_min_b, s_ster_vdw_b = mdA, mdB, s_ster_min, s_ster_vdw

        # 3. CS-3b Pure De Novo RDKit-MMFF94 Blind Templates!
        if bool(r.cs3b_has_mmff) and bool(r.is_switching_fam):
            s_d3_cs3b = eval_pair_in_env(posA_mmff, posB_mmff)
            b_d1_m = m23.make_d3_single_batch(hz, ei, bt, flex_m, posA_mmff, posB_mmff, np.zeros((0,), dtype=np.uint8), np.zeros((0, 3), dtype=np.float64), tk, use_env=False)
            s_d1_cs3b = predict_d_ens(d1_ens, b_d1_m, device)
            mdA_m, mdB_m, s_ster_min_m, s_ster_vdw_m = steric_metrics(hz, posA_mmff, posB_mmff, ez, epos, flex_m)
        else:
            s_d3_cs3b = float("nan"); s_d1_cs3b = float("nan")
            mdA_m, mdB_m, s_ster_min_m, s_ster_vdw_m = float("nan"), float("nan"), float("nan"), float("nan")

        scored_rows.append({
            "env_idx": e_i,
            "s_d3_cs2": s_d3_cs2, "s_d1_cs2": s_d1_cs2,
            "min_dA_cs2": mdA, "min_dB_cs2": mdB, "s_ster_min_cs2": s_ster_min, "s_ster_vdw_cs2": s_ster_vdw,
            "delta_hb_AB": hbA - hbB, "delta_pipi_AB": piA - piB,
            "s_d3_cs3a": s_d3_cs3a, "s_d1_cs3a": s_d1_cs3a,
            "min_dA_cs3a": mdA_b, "min_dB_cs3a": mdB_b, "s_ster_min_cs3a": s_ster_min_b, "s_ster_vdw_cs3a": s_ster_vdw_b,
            "s_d3_cs3b": s_d3_cs3b, "s_d1_cs3b": s_d1_cs3b,
            "min_dA_cs3b": mdA_m, "min_dB_cs3b": mdB_m, "s_ster_min_cs3b": s_ster_min_m, "s_ster_vdw_cs3b": s_ster_vdw_m,
        })

        # 4. P1 Controlled Environment Ablations on ALL switching environments!
        #    Measures MODEL SENSITIVITY Delta S_AB = S_AB(full) - S_AB(ablated) (NOT raw interaction energy!)
        #    Uses CS-3a blind conformers whenever available, else CS-2 conformers (explicitly tracked!).
        if bool(r.is_switching_fam) and len(ez) > 0:
            pA_ab, pB_ab = (posA_bld, posB_bld) if bool(r.cs3a_strict_blind) else (posA, posB)
            s_full = s_d3_cs3a if bool(r.cs3a_strict_blind) else s_d3_cs2

            # Contact masks for H-bond & pi-pi atoms in env
            both_p = np.concatenate([pA_ab, pB_ab], axis=0)
            both_z = np.concatenate([hz, hz])
            both_ar = np.concatenate([harom, harom])

            # Polar H-bond env atoms: env N/O/F/Cl/S within 3.3 A of host N/O/F/S
            pol_h_idx = np.isin(both_z, [7, 8, 9, 16])
            is_hb_env = np.zeros(len(ez), dtype=bool)
            if np.any(pol_h_idx):
                d_hp, _ = cKDTree(both_p[pol_h_idx]).query(epos, k=1)
                is_hb_env = np.isin(ez, [7, 8, 9, 16, 17]) & (d_hp <= 3.3)

            # Aromatic pi-pi env atoms: aromatic env atoms within 4.2 A of host aromatic atoms
            ar_h_idx = both_ar > 0
            is_pi_env = np.zeros(len(ez), dtype=bool)
            if np.any(ar_h_idx):
                d_ar, _ = cKDTree(both_p[ar_h_idx]).query(epos, k=1)
                is_pi_env = (earom > 0) & (d_ar <= 4.2)

            # Define surgical masks (keep = ~removed)
            abl_defs = {
                "direct_partner_all": (erole != 0),     # removes counterion + solvent + coformer + metal (keeps host-copy only!)
                "host_self_packing": (erole == 0),      # removes host symmetry copies (keeps partners only!)
                "counterion_only": (erole == 1),
                "solvent_only": (erole == 2),
                "coformer_only": (erole == 3),
                "metal_partner_only": (erole == 4),
                "hbond_contacts_3p3": is_hb_env,
                "pipi_contacts_4p2": is_pi_env,
            }
            ab_rec = {
                "env_idx": e_i, "fam_id": f_i, "axis": str(r.axis),
                "true_label": int(r.true_label), "used_cs3a_blind": bool(r.cs3a_strict_blind),
                "s_full": s_full,
            }
            for aname, rem_mask in abl_defs.items():
                n_rem = int(np.sum(rem_mask))
                ab_rec[f"n_{aname}"] = n_rem
                if n_rem == 0:
                    ab_rec[f"ds_{aname}"] = 0.0
                    ab_rec[f"flip_{aname}"] = False
                else:
                    s_abl = eval_pair_in_env(pA_ab, pB_ab, keep_mask=(~rem_mask))
                    ab_rec[f"ds_{aname}"] = float(s_full - s_abl)
                    ab_rec[f"flip_{aname}"] = bool((s_full > 0) != (s_abl > 0))
            ablation_rows.append(ab_rec)

    df_scores = pd.DataFrame(scored_rows)
    df_full = df_env.merge(df_scores, on="env_idx", how="left")
    df_abl = pd.DataFrame(ablation_rows)
    pq.write_table(pa.Table.from_pandas(df_full, preserve_index=False), cs_dir / "cs_ordered_scored.parquet")
    pq.write_table(pa.Table.from_pandas(df_abl, preserve_index=False), cs_dir / "cs_ordered_ablations.parquet")

    # =========================================================================
    # SUMMARIZE TIER A RESULTS (CS-2, CS-3a, CS-3b, Controls, Steric-Fail, Design Rules)
    # =========================================================================
    sw_df = df_full[df_full["is_switching_fam"]].copy()
    ctrl_df = df_full[~df_full["is_switching_fam"]].copy()

    report = {"tier_A_CS2_all_switching": {}, "tier_A_CS2_by_axis": {}, "tier_A_CS3a_strict_blind": {}, "tier_A_CS3b_rdkit_mmff94": {}}

    # CS-2 Overall & By Axis
    for m_tag, col in [("D3", "s_d3_cs2"), ("D1_isolated", "s_d1_cs2"), ("Steric_minDist", "s_ster_min_cs2"), ("Steric_VdW_Energy", "s_ster_vdw_cs2")]:
        report["tier_A_CS2_all_switching"][m_tag] = eval_family_ranking(sw_df, col)

    for axis in ("counterion_swap", "solvate_swap", "cocrystal_swap", "metal_partner_swap"):
        sub = sw_df[sw_df["axis"] == axis]
        report["tier_A_CS2_by_axis"][axis] = {
            m_tag: eval_family_ranking(sub, col)
            for m_tag, col in [("D3", "s_d3_cs2"), ("D1_isolated", "s_d1_cs2"), ("Steric_minDist", "s_ster_min_cs2"), ("Steric_VdW_Energy", "s_ster_vdw_cs2")]
        }

    # Clash-free & Steric-failure recovery on CS-2
    cf28 = sw_df[(sw_df["min_dA_cs2"] >= 2.8) & (sw_df["min_dB_cs2"] >= 2.8)]
    cf30 = sw_df[(sw_df["min_dA_cs2"] >= 3.0) & (sw_df["min_dB_cs2"] >= 3.0)]
    ster_wrong = sw_df[((sw_df["s_ster_min_cs2"] > 0) != (sw_df["true_label"] == 1))]
    vdw_wrong = sw_df[((sw_df["s_ster_vdw_cs2"] > 0) != (sw_df["true_label"] == 1)) | (sw_df["s_ster_vdw_cs2"].abs() < 1e-6)]
    report["tier_A_CS2_clash_free_and_steric_fail"] = {
        "clash_free_2p8A": {
            "n_envs": len(cf28),
            "D3_acc": round(float(np.mean((cf28["s_d3_cs2"] > 0) == (cf28["true_label"] == 1))), 4) if len(cf28) else None,
            "Steric_minDist_acc": round(float(np.mean((cf28["s_ster_min_cs2"] > 0) == (cf28["true_label"] == 1))), 4) if len(cf28) else None,
            "Steric_VdW_acc": round(float(np.mean((cf28["s_ster_vdw_cs2"] > 0) == (cf28["true_label"] == 1))), 4) if len(cf28) else None,
        },
        "clash_free_3p0A": {
            "n_envs": len(cf30),
            "D3_acc": round(float(np.mean((cf30["s_d3_cs2"] > 0) == (cf30["true_label"] == 1))), 4) if len(cf30) else None,
            "Steric_minDist_acc": round(float(np.mean((cf30["s_ster_min_cs2"] > 0) == (cf30["true_label"] == 1))), 4) if len(cf30) else None,
        },
        "steric_minDist_wrong_recovery": {
            "n_envs": len(ster_wrong),
            "D3_acc": round(float(np.mean((ster_wrong["s_d3_cs2"] > 0) == (ster_wrong["true_label"] == 1))), 4) if len(ster_wrong) else None,
        },
        "steric_vdw_wrong_or_tie_recovery": {
            "n_envs": len(vdw_wrong),
            "D3_acc": round(float(np.mean((vdw_wrong["s_d3_cs2"] > 0) == (vdw_wrong["true_label"] == 1))), 4) if len(vdw_wrong) else None,
        },
    }

    # CS-3a Strict Cross-Environment Blind Conformer Transfer!
    bld_df = sw_df[sw_df["cs3a_strict_blind"]].copy()
    for m_tag, col in [("D3", "s_d3_cs3a"), ("D1_isolated", "s_d1_cs3a"), ("Steric_minDist", "s_ster_min_cs3a"), ("Steric_VdW_Energy", "s_ster_vdw_cs3a")]:
        # Per-env accuracy across ALL cs3a_strict_blind envs + family ranking on families with >=1 blind A & >=1 blind B!
        fam_r = eval_family_ranking(bld_df, col)
        all_env_acc = round(float(np.mean((bld_df[col] > 0) == (bld_df["true_label"] == 1))), 4) if len(bld_df) else None
        all_env_auc = round(float(roc_auc_score(bld_df["true_label"].to_numpy(int), bld_df[col].to_numpy(float))), 4) if len(bld_df) and bld_df["true_label"].nunique() == 2 else None
        report["tier_A_CS3a_strict_blind"][m_tag] = {
            "all_blind_envs_n": len(bld_df),
            "all_blind_envs_acc": all_env_acc,
            "all_blind_envs_auroc": all_env_auc,
            "paired_blind_family_ranking": fam_r,
        }
    # Matched drop: CS-2 (self-template) vs CS-3a (strictly external blind template) on EXACT SAME blind envs!
    if len(bld_df):
        cf_b28 = bld_df[(bld_df["min_dA_cs3a"] >= 2.8) & (bld_df["min_dB_cs3a"] >= 2.8)]
        st_b_wrong = bld_df[((bld_df["s_ster_min_cs3a"] > 0) != (bld_df["true_label"] == 1))]
        report["tier_A_CS3a_matched_keyhole_audit"] = {
            "n_matched_envs": len(bld_df),
            "D3_CS2_self_acc": round(float(np.mean((bld_df["s_d3_cs2"] > 0) == (bld_df["true_label"] == 1))), 4),
            "D3_CS3a_blind_acc": round(float(np.mean((bld_df["s_d3_cs3a"] > 0) == (bld_df["true_label"] == 1))), 4),
            "Steric_minDist_CS2_self_acc": round(float(np.mean((bld_df["s_ster_min_cs2"] > 0) == (bld_df["true_label"] == 1))), 4),
            "Steric_minDist_CS3a_blind_acc": round(float(np.mean((bld_df["s_ster_min_cs3a"] > 0) == (bld_df["true_label"] == 1))), 4),
            "Steric_VdW_CS2_self_acc": round(float(np.mean((bld_df["s_ster_vdw_cs2"] > 0) == (bld_df["true_label"] == 1))), 4),
            "Steric_VdW_CS3a_blind_acc": round(float(np.mean((bld_df["s_ster_vdw_cs3a"] > 0) == (bld_df["true_label"] == 1))), 4),
            "CS3a_clash_free_2p8A_n": len(cf_b28),
            "CS3a_clash_free_2p8A_D3_acc": round(float(np.mean((cf_b28["s_d3_cs3a"] > 0) == (cf_b28["true_label"] == 1))), 4) if len(cf_b28) else None,
            "CS3a_clash_free_2p8A_Steric_acc": round(float(np.mean((cf_b28["s_ster_min_cs3a"] > 0) == (cf_b28["true_label"] == 1))), 4) if len(cf_b28) else None,
            "CS3a_steric_wrong_n": len(st_b_wrong),
            "CS3a_steric_wrong_D3_recovery": round(float(np.mean((st_b_wrong["s_d3_cs3a"] > 0) == (st_b_wrong["true_label"] == 1))), 4) if len(st_b_wrong) else None,
        }

    # CS-3b Pure De Novo RDKit-MMFF94 Blind Templates!
    mmff_df = sw_df[sw_df["cs3b_has_mmff"] & sw_df["s_d3_cs3b"].notna()].copy()
    for m_tag, col in [("D3", "s_d3_cs3b"), ("D1_isolated", "s_d1_cs3b"), ("Steric_minDist", "s_ster_min_cs3b"), ("Steric_VdW_Energy", "s_ster_vdw_cs3b")]:
        report["tier_A_CS3b_rdkit_mmff94"][m_tag] = eval_family_ranking(mmff_df, col)

    # Non-switching controls calibration / false-reversal audit
    if len(ctrl_df):
        ctrl_fams = []
        for fid, grp in ctrl_df.groupby("fam_id"):
            s = grp["s_d3_cs2"].to_numpy()
            ctrl_fams.append({"all_pos": bool(np.all(s > 0)), "has_false_switch": bool(np.any(s < 0) and np.any(s > 0)), "env_consist": float(np.mean(s > 0))})
        cf_df = pd.DataFrame(ctrl_fams)
        report["tier_A_non_switching_controls"] = {
            "n_control_fams": len(cf_df),
            "n_control_envs": len(ctrl_df),
            "D3_consistent_env_acc": round(float(np.mean(ctrl_df["s_d3_cs2"] > 0)), 4),
            "D3_all_envs_correct_fam_rate": round(float(cf_df["all_pos"].mean()), 4),
            "D3_false_reversal_fam_rate": round(float(cf_df["has_false_switch"].mean()), 4),
            "Steric_minDist_consistent_env_acc": round(float(np.mean(ctrl_df["s_ster_min_cs2"] > 0)), 4),
        }

    # P1 Controlled Environment Ablations (Model Sensitivity Delta S_AB) + Chemical Design Rules
    abl_summary = {}
    for axis in ["ALL", "counterion_swap", "solvate_swap", "cocrystal_swap", "metal_partner_swap"]:
        sub = df_abl if axis == "ALL" else df_abl[df_abl["axis"] == axis]
        if len(sub) == 0:
            continue
        ax_d = {"n_envs": len(sub)}
        for aname in ("direct_partner_all", "host_self_packing", "counterion_only", "solvent_only", "coformer_only", "metal_partner_only", "hbond_contacts_3p3", "pipi_contacts_4p2"):
            pres = sub[sub[f"n_{aname}"] > 0]
            if len(pres) == 0:
                continue
            ds = pres[f"ds_{aname}"].to_numpy(dtype=np.float64)
            fl = pres[f"flip_{aname}"].to_numpy(dtype=bool)
            # Signed contribution toward TRUE observed state: +ds if true_label==1 else -ds
            sgn = np.where(pres["true_label"].to_numpy() == 1, 1.0, -1.0)
            support = ds * sgn
            ax_d[aname] = {
                "n_present": len(pres),
                "mean_abs_delta_S": round(float(np.mean(np.abs(ds))), 4),
                "mean_support_delta_S": round(float(np.mean(support)), 4),
                "sign_flip_rate": round(float(np.mean(fl)), 4),
            }
        # Direct partner vs indirect host-packing share on envs that have BOTH present
        both_p = sub[(sub["n_direct_partner_all"] > 0) & (sub["n_host_self_packing"] > 0)]
        if len(both_p):
            dp_abs = np.abs(both_p["ds_direct_partner_all"].to_numpy())
            hp_abs = np.abs(both_p["ds_host_self_packing"].to_numpy())
            ax_d["direct_vs_packing_share"] = {
                "n_envs": len(both_p),
                "direct_partner_mean_abs_dS": round(float(dp_abs.mean()), 4),
                "host_self_packing_mean_abs_dS": round(float(hp_abs.mean()), 4),
                "direct_partner_fraction": round(float(np.mean(dp_abs / np.maximum(dp_abs + hp_abs, 1e-6))), 4),
                "direct_partner_dominant_rate": round(float(np.mean(dp_abs > hp_abs)), 4),
            }
        abl_summary[axis] = ax_d
    report["P1_model_sensitivity_ablations"] = abl_summary

    # Chemical design-rule correlations (within switching environments!)
    # Correlate D3 selectivity S_AB (and true label) with delta_hb_AB, delta_pipi_AB, partner size/polarity/packing!
    design_corr = {}
    for col in ("delta_hb_AB", "delta_pipi_AB", "s_ster_min_cs2", "s_ster_vdw_cs2"):
        x = sw_df[col].to_numpy(dtype=np.float64)
        y_s = sw_df["s_d3_cs2"].to_numpy(dtype=np.float64)
        y_l = sw_df["true_label"].to_numpy(dtype=np.float64)
        if np.std(x) > 1e-9:
            r_s, p_s = spearmanr(x, y_s)
            r_l, p_l = spearmanr(x, y_l)
            design_corr[col] = {
                "spearman_vs_D3_S_AB": round(float(r_s), 4), "p_vs_D3": float(f"{p_s:.2e}"),
                "spearman_vs_true_state": round(float(r_l), 4), "p_vs_true": float(f"{p_l:.2e}"),
            }
    # Correlate |Delta S_direct_partner| with partner_n_heavy, partner_polarity, heavy_packing_frac, cell_vol_per_heavy
    m_ab = df_abl.merge(df_full[["env_idx", "partner_n_heavy", "partner_polarity", "heavy_packing_frac", "cell_vol_per_heavy", "n_hbond_3p3", "n_pipi_4p2"]], on="env_idx", how="left")
    m_ab["abs_ds_direct"] = m_ab["ds_direct_partner_all"].abs()
    m_ab["abs_ds_packing"] = m_ab["ds_host_self_packing"].abs()
    for desc in ("partner_n_heavy", "partner_polarity", "heavy_packing_frac", "cell_vol_per_heavy", "n_hbond_3p3", "n_pipi_4p2"):
        sub = m_ab[m_ab["n_direct_partner_all"] > 0]
        if len(sub) > 10 and np.std(sub[desc]) > 1e-9:
            r1, p1 = spearmanr(sub[desc], sub["abs_ds_direct"])
            r2, p2 = spearmanr(sub[desc], sub["abs_ds_packing"])
            design_corr[f"sensitivity_vs_{desc}"] = {
                "rho_abs_dS_direct": round(float(r1), 4), "p_direct": float(f"{p1:.2e}"),
                "rho_abs_dS_packing": round(float(r2), 4), "p_packing": float(f"{p2:.2e}"),
            }
    report["P1_chemical_design_rule_correlations"] = design_corr

    # =========================================================================
    # TIER B: CS-Disordered-MultiEnv (M >= 3 Quantitative Occupancy Ranking!)
    # =========================================================================
    df_dfam = pq.read_table(cs_dir / "cs_disordered_families.parquet").to_pandas()
    df_denv = pq.read_table(cs_dir / "cs_disordered_envs.parquet").to_pandas()
    if len(df_denv) > 0:
        with np.load(cs_dir / "cs_disordered_graphs.npz", allow_pickle=False) as _dz:
            dg = {k: _dz[k] for k in _dz.files}
        print(f"[Tier B] Scoring {len(df_denv):,} disordered M>=3 envs across {len(df_dfam):,} families (Native CS-2 & Blind CS-3)...", flush=True)
        d_rows = []
        for r in df_denv.itertuples(index=False):
            e_i = int(r.env_idx)
            h0, h1 = int(dg["env_h_ptr"][e_i]), int(dg["env_h_ptr"][e_i + 1])
            c0, c1 = int(dg["env_cov_ptr"][e_i]), int(dg["env_cov_ptr"][e_i + 1])
            ee0, ee1 = int(dg["env_e_ptr"][e_i]), int(dg["env_e_ptr"][e_i + 1])
            hz = dg["hz"][h0:h1]
            hdis = dg["hdis"][h0:h1]
            natA, natB = dg["natA"][h0:h1].astype(np.float64), dg["natB"][h0:h1].astype(np.float64)
            bldA, bldB = dg["bldA"][h0:h1].astype(np.float64), dg["bldB"][h0:h1].astype(np.float64)
            cu, cv, cbt = dg["cu"][c0:c1].astype(np.int64), dg["cv"][c0:c1].astype(np.int64), dg["cbt"][c0:c1].astype(np.uint8)
            ei = np.stack([np.concatenate([cu, cv]), np.concatenate([cv, cu])], axis=0) if len(cu) else np.zeros((2, 0), dtype=np.int64)
            bt = np.concatenate([cbt, cbt]) if len(cu) else np.zeros((0,), dtype=np.uint8)
            ez, epos = dg["ez"][ee0:ee1], dg["epos"][ee0:ee1].astype(np.float64)
            tk = float(r.temp_K)

            b_nat = m23.make_d3_single_batch(hz, ei, bt, hdis, natA, natB, ez, epos, tk, use_env=True)
            b_bld = m23.make_d3_single_batch(hz, ei, bt, hdis, bldA, bldB, ez, epos, tk, use_env=True)
            b_d1 = m23.make_d3_single_batch(hz, ei, bt, hdis, natA, natB, np.zeros((0,), dtype=np.uint8), np.zeros((0, 3), dtype=np.float64), tk, use_env=False)
            _, _, s_st_nat, s_vdw_nat = steric_metrics(hz, natA, natB, ez, epos, hdis)
            _, _, s_st_bld, s_vdw_bld = steric_metrics(hz, bldA, bldB, ez, epos, hdis)
            d_rows.append({
                "env_idx": e_i,
                "s_d3_native": predict_d_ens(d3_ens, b_nat, device),
                "s_d3_blind": predict_d_ens(d3_ens, b_bld, device),
                "s_d1_native": predict_d_ens(d1_ens, b_d1, device),
                "s_ster_nat": s_st_nat, "s_vdw_nat": s_vdw_nat,
                "s_ster_bld": s_st_bld, "s_vdw_bld": s_vdw_bld,
            })
        df_denv_sc = df_denv.merge(pd.DataFrame(d_rows), on="env_idx", how="left")
        pq.write_table(pa.Table.from_pandas(df_denv_sc, preserve_index=False), cs_dir / "cs_disordered_scored.parquet")
        rev_fids = set(df_dfam[df_dfam["has_reversal"]]["fam_id"])
        report["tier_B_disordered_all_fams"] = {
            "D3_native_CS2": eval_disordered_multienv(df_denv_sc, "s_d3_native"),
            "D3_blind_CS3": eval_disordered_multienv(df_denv_sc, "s_d3_blind"),
            "D1_isolated": eval_disordered_multienv(df_denv_sc, "s_d1_native"),
            "Steric_minDist_native": eval_disordered_multienv(df_denv_sc, "s_ster_nat"),
            "Steric_VdW_native": eval_disordered_multienv(df_denv_sc, "s_vdw_nat"),
            "Steric_VdW_blind": eval_disordered_multienv(df_denv_sc, "s_vdw_bld"),
        }
        sub_rev = df_denv_sc[df_denv_sc["fam_id"].isin(rev_fids)]
        if len(sub_rev):
            report["tier_B_disordered_reversal_fams"] = {
                "D3_native_CS2": eval_disordered_multienv(sub_rev, "s_d3_native"),
                "D3_blind_CS3": eval_disordered_multienv(sub_rev, "s_d3_blind"),
                "D1_isolated": eval_disordered_multienv(sub_rev, "s_d1_native"),
                "Steric_VdW_blind": eval_disordered_multienv(sub_rev, "s_vdw_bld"),
            }

    report["elapsed_seconds"] = round(time.time() - t0, 2)
    with open(cs_dir / "crystalswitch_eval_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("\n=== CRYSTALSWITCH-BENCH EVALUATION COMPLETE ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
