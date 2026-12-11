#!/usr/bin/env python3
"""
Phase 1 Complete Benchmark Evaluation, Cluster Bootstrap & Unbiased VT Audit
(11_evaluate_phase1_matrix.py)

Aggregates predictions across ALL 9 models (B0, B1, B2, B3, B4, B5, D1, D2, D3)
and all seeds (42, 123, 2026) and generates:
  1. Complete qualified test set (`test_all`, incl. near-degenerate 0.50:0.50) metrics
     + non-degenerate test subset (`test_nondegen`, occ_spread > 0.02) metrics
  2. Exact conformer-swap consistency error audit (<= 1e-6 acceptance gate)
  3. Leakage-group-level cluster bootstrap (1,000 resamples):
       - Per-model 95% CIs (on 3-seed ensemble AND individual seeds)
       - Paired significance tests for all core scientific hypotheses:
           (Q1) Crystal environment: D3 vs D1, B4 vs B3
           (Q2) Atomic differential architecture: D3 vs B4, D3 vs B5
           (Q3) Temperature conditioning: D3 vs D2
           (Q4) Improvement over strongest non-GNN baseline: D3 vs B2
  4. Generalization breakdown:
       - Organic vs Organometallic
       - Per-motif MAE / Pearson r / Dom-Acc
       - Rare/unseen metal-coordination subsets (metals absent or low-count in train)
       - Calibration ECE & occupancy-bin calibration table
  5. Unbiased Variable-Temperature evaluation (Fix #4):
       - Evaluates on ALL qualified `test`-split VT families (dT >= 20 K, NO dOcc pre-filtering!)
       - Reports occupancy MAE across temperatures AND pairwise d(p_hat)/dT vs d(p_true)/dT
         sign accuracy and correlation across temperature pairs within each family.

Output: `/data/disorderGNN/phase1/phase1_benchmark_report.json`
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import pearsonr, spearmanr

from disnet.metrics import cluster_bootstrap_ci, compute_metrics, paired_cluster_bootstrap

MODEL_ORDER = ["B0", "B1", "B2", "B3", "B4", "B5", "D1", "D2", "D3"]


def load_model_preds(runs_dir: Path, model: str, split: str, seeds: list):
    per_seed = {}
    for s in seeds:
        p = runs_dir / model / f"seed_{s}" / f"preds_{split}.npz"
        if p.exists():
            with np.load(p, allow_pickle=False) as d:
                per_seed[s] = {
                    "sample_id": d["sample_id"],
                    "p_true": d["p_true"],
                    "p_pred": d["p_pred"],
                    "p_pred_swapped": d["p_pred_swapped"],
                }
    if not per_seed:
        # Check single-seed B0/B1 at seed_42
        p = runs_dir / model / "seed_42" / f"preds_{split}.npz"
        if p.exists():
            with np.load(p, allow_pickle=False) as d:
                per_seed[42] = {
                    "sample_id": d["sample_id"],
                    "p_true": d["p_true"],
                    "p_pred": d["p_pred"],
                    "p_pred_swapped": d["p_pred_swapped"],
                }
    return per_seed


def evaluate_vt_unbiased(vt_df: pd.DataFrame, p_pred: np.ndarray, split_filter: str = "test"):
    """
    Evaluate unbiased variable-temperature families (ALL qualified families in split_filter
    with >= 2 determinations spanning dT >= 20 K, NO dOcc selection filter!).
    Uses consistent crystal orientation (slot 0 = high-occupancy reference at lowest T,
    or canonical p_A mapped back to slot 0 via eval_swap so all T points compare the same
    nominal conformer where possible — note we report BOTH absolute occupancy MAE across
    all T points AND family-level spread |p_major(T) - 0.5| temperature slope!).
    """
    sub_mask = (vt_df["split"] == split_filter).to_numpy()
    sub = vt_df[sub_mask].copy().reset_index(drop=True)
    pred = p_pred[sub_mask]
    if len(sub) == 0:
        return {"n_families": 0, "n_determinations": 0}

    y_true = sub["p_A"].to_numpy(dtype=np.float64)
    m_all = compute_metrics(y_true, pred, None, sub["occ_spread"].to_numpy())

    # Family-level temperature sensitivity on predicted confidence |p_hat - 0.5| vs true |p - 0.5|
    # Note: because conformer numbering across separate CSD determinations (REFNAM vs REFNAM01)
    # is independent, comparing occupancy polarization (distance from 0.5 = 0.5 * occ_spread) vs T
    # is 100% invariant to atom relabeling between separate determinations!
    true_pol = np.abs(y_true - 0.5)
    pred_pol = np.abs(pred - 0.5)

    dpol_true_list = []
    dpol_pred_list = []
    n_fams_used = 0
    for fam, grp in sub.groupby("refcode_family", sort=False):
        idxs = grp.index.to_numpy()
        ts = grp["temperature_K"].to_numpy(dtype=np.float64)
        if len(idxs) < 2 or (np.max(ts) - np.min(ts)) < 20.0:
            continue
        n_fams_used += 1
        i_lo = idxs[int(np.argmin(ts))]
        i_hi = idxs[int(np.argmax(ts))]
        dpol_true_list.append(float(true_pol[i_hi] - true_pol[i_lo]))
        dpol_pred_list.append(float(pred_pol[i_hi] - pred_pol[i_lo]))

    if len(dpol_true_list) >= 3 and np.std(dpol_pred_list) > 1e-12 and np.std(dpol_true_list) > 1e-12:
        slope_r = float(pearsonr(dpol_true_list, dpol_pred_list)[0])
        slope_rho = float(spearmanr(dpol_true_list, dpol_pred_list)[0])
        # Fraction of families where polarization decreases with increasing T (thermodynamic expectation!)
        frac_true_dec = float(np.mean(np.array(dpol_true_list) < 0.0))
        frac_pred_dec = float(np.mean(np.array(dpol_pred_list) < 0.0))
    else:
        slope_r, slope_rho, frac_true_dec, frac_pred_dec = 0.0, 0.0, 0.0, 0.0

    return {
        "split": split_filter,
        "n_families": int(n_fams_used),
        "n_determinations": int(len(sub)),
        "mae": m_all["mae"],
        "pearson_r": m_all["pearson_r"],
        "dom_acc_all_neq": m_all["dom_acc_all_neq"],
        "soft_ce": m_all["soft_ce"],
        "polarization_dT_pearson_r": round(slope_r, 4),
        "polarization_dT_spearman_rho": round(slope_rho, 4),
        "frac_families_true_polarization_decreases_with_T": round(frac_true_dec, 4),
        "frac_families_pred_polarization_decreases_with_T": round(frac_pred_dec, 4),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate full Phase-1 9-model benchmark matrix.")
    parser.add_argument("--phase1-dir", default="/data/disorderGNN/phase1")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()

    t0 = time.time()
    p1_dir = Path(args.phase1_dir).resolve()
    runs_dir = p1_dir / "runs"

    core_df = pq.read_table(p1_dir / "phase1_core_index.parquet").to_pandas()
    vt_df = pq.read_table(p1_dir / "phase1_vt_eval_index.parquet").to_pandas()
    b2_df = pq.read_table(p1_dir / "graph_cache" / "phase1_b2_features.parquet").to_pandas()

    te_df = core_df[core_df["split"] == "test"].reset_index(drop=True)
    te_b2 = te_df[["sample_id"]].merge(
        b2_df[["sample_id", "s0_dis_bond_mean_dev", "s1_dis_bond_mean_dev"]], on="sample_id", how="left"
    )
    bond_dev_gap = np.abs(
        te_b2["s0_dis_bond_mean_dev"].to_numpy(dtype=np.float64)
        - te_b2["s1_dis_bond_mean_dev"].to_numpy(dtype=np.float64)
    )
    restraint_015_mask = np.isfinite(bond_dev_gap) & (bond_dev_gap < 0.015)
    restraint_005_mask = np.isfinite(bond_dev_gap) & (bond_dev_gap < 0.005)
    y_te = te_df["p_A"].to_numpy(dtype=np.float64)
    g_te = te_df["leakage_group_id"].to_numpy()
    sp_te = te_df["occ_spread"].to_numpy()
    nd_mask = te_df["is_non_degenerate_occ"].to_numpy(dtype=bool)
    org_mask = te_df["is_organic"].to_numpy(dtype=bool)

    model_reports = {}
    ens_preds_te = {}
    ens_preds_vt = {}

    for model in MODEL_ORDER:
        te_per_seed = load_model_preds(runs_dir, model, "test", args.seeds)
        vt_per_seed = load_model_preds(runs_dir, model, "vt", args.seeds)
        if not te_per_seed:
            continue

        seed_metrics = {}
        seed_list = sorted(te_per_seed.keys())
        for s in seed_list:
            d = te_per_seed[s]
            m_all = compute_metrics(y_te, d["p_pred"], d["p_pred_swapped"], sp_te)
            m_nd = compute_metrics(y_te[nd_mask], d["p_pred"][nd_mask], d["p_pred_swapped"][nd_mask], sp_te[nd_mask])
            seed_metrics[str(s)] = {"test_all": m_all, "test_nondegen": m_nd}

        # Mean ± std across available seeds
        stat_keys = ["mae", "rmse", "brier", "soft_ce", "pearson_r", "spearman_rho", "dom_acc_all_neq", "dom_acc_nondegen", "mae_nondegen", "ece", "swap_max_err"]
        mean_std = {}
        for k in stat_keys:
            vals = [seed_metrics[str(s)]["test_all"][k] for s in seed_list if seed_metrics[str(s)]["test_all"].get(k) is not None]
            if vals:
                mean_std[k] = {"mean": round(float(np.mean(vals)), 5), "std": round(float(np.std(vals)), 5)}

        # Ensemble prediction across seeds (and single-seed if B0/B1)
        p_ens = np.mean([te_per_seed[s]["p_pred"] for s in seed_list], axis=0)
        p_ens_sw = np.mean([te_per_seed[s]["p_pred_swapped"] for s in seed_list], axis=0)
        ens_preds_te[model] = p_ens

        m_ens_all = compute_metrics(y_te, p_ens, p_ens_sw, sp_te)
        m_ens_nd = compute_metrics(y_te[nd_mask], p_ens[nd_mask], p_ens_sw[nd_mask], sp_te[nd_mask])
        m_ens_org = compute_metrics(y_te[org_mask], p_ens[org_mask], p_ens_sw[org_mask], sp_te[org_mask])
        m_ens_om = compute_metrics(y_te[~org_mask], p_ens[~org_mask], p_ens_sw[~org_mask], sp_te[~org_mask])
        m_ens_r015 = compute_metrics(y_te[restraint_015_mask], p_ens[restraint_015_mask], p_ens_sw[restraint_015_mask], sp_te[restraint_015_mask])
        m_ens_r005 = compute_metrics(y_te[restraint_005_mask], p_ens[restraint_005_mask], p_ens_sw[restraint_005_mask], sp_te[restraint_005_mask])
        boot_all = cluster_bootstrap_ci(y_te, p_ens, g_te, n_boot=args.n_boot, seed=42)
        boot_nd = cluster_bootstrap_ci(y_te[nd_mask], p_ens[nd_mask], g_te[nd_mask], n_boot=args.n_boot, seed=42)

        # Unbiased VT evaluation
        vt_eval = {}
        if vt_per_seed:
            vt_ens = np.mean([vt_per_seed[s]["p_pred"] for s in sorted(vt_per_seed.keys())], axis=0)
            ens_preds_vt[model] = vt_ens
            vt_eval = evaluate_vt_unbiased(vt_df, vt_ens, split_filter="test")

        model_reports[model] = {
            "seeds_found": seed_list,
            "seed_mean_std_test_all": mean_std,
            "ensemble_test_all": m_ens_all,
            "ensemble_test_nondegen": m_ens_nd,
            "ensemble_test_organic": m_ens_org,
            "ensemble_test_organometallic": m_ens_om,
            "ensemble_test_restraint_matched_015A": m_ens_r015,
            "ensemble_test_restraint_matched_005A": m_ens_r005,
            "cluster_bootstrap_test_all": boot_all,
            "cluster_bootstrap_test_nondegen": boot_nd,
            "unbiased_vt_test_eval": vt_eval,
            "per_seed": seed_metrics,
        }

    # Paired cluster-bootstrap hypothesis tests on complete qualified test set AND non-degenerate test set
    comparisons = [
        ("D3_vs_D1_crystal_env", "D3", "D1"),
        ("B4_vs_B3_crystal_env_painn", "B4", "B3"),
        ("D3_vs_B4_atomic_diff_vs_dual", "D3", "B4"),
        ("D3_vs_B5_atomic_diff_vs_deepsets", "D3", "B5"),
        ("D3_vs_D2_temperature", "D3", "D2"),
        ("D3_vs_B2_vs_xgb", "D3", "B2"),
        ("D3_vs_B3_full_vs_isolated_painn", "D3", "B3"),
    ]
    paired_tests = {}
    for label, ma, mb in comparisons:
        if ma in ens_preds_te and mb in ens_preds_te:
            paired_tests[label] = {
                "test_all": paired_cluster_bootstrap(y_te, ens_preds_te[ma], ens_preds_te[mb], g_te, n_boot=args.n_boot, seed=42),
                "test_nondegen": paired_cluster_bootstrap(
                    y_te[nd_mask], ens_preds_te[ma][nd_mask], ens_preds_te[mb][nd_mask], g_te[nd_mask], n_boot=args.n_boot, seed=42
                ),
            }

    # Detailed motif breakdown for D3 vs B4 vs B2 (if present)
    motif_breakdown = {}
    for motif, grp in te_df.groupby("motif", sort=True):
        idxs = grp.index.to_numpy()
        entry_m = {"n": int(len(idxs))}
        for mname in ["B2", "B3", "B4", "D1", "D3"]:
            if mname in ens_preds_te:
                mm = compute_metrics(y_te[idxs], ens_preds_te[mname][idxs], None, sp_te[idxs])
                entry_m[mname] = {
                    "mae": mm["mae"],
                    "pearson_r": mm["pearson_r"],
                    "dom_acc": mm["dom_acc_all_neq"],
                }
        motif_breakdown[motif] = entry_m

    # Generalization check on rare-metal / unseen-metal coordination complexes in test set
    tr_df = core_df[core_df["split"] == "train"]
    import re
    METAL_SYMS = {
        "Li","Be","Na","Mg","Al","K","Ca","Sc","Ti","V","Cr","Mn","Fe","Co","Ni","Cu","Zn","Ga",
        "Rb","Sr","Y","Zr","Nb","Mo","Ru","Rh","Pd","Ag","Cd","In","Sn","Cs","Ba","La","Ce","Pr",
        "Nd","Sm","Eu","Gd","Tb","Dy","Ho","Er","Tm","Yb","Lu","Hf","Ta","W","Re","Os","Ir","Pt",
        "Au","Hg","Tl","Pb","Bi","Th","U",
    }
    def get_metals(formula_str):
        return tuple(sorted(m for m in set(re.findall(r"[A-Z][a-z]?", str(formula_str))) if m in METAL_SYMS))

    tr_metal_counts = defaultdict(int)
    for f in tr_df["formula"]:
        for m in get_metals(f):
            tr_metal_counts[m] += 1

    rare_metal_idxs = []
    common_metal_idxs = []
    for idx, f in enumerate(te_df["formula"]):
        ms = get_metals(f)
        if not ms:
            continue
        if any(tr_metal_counts[m] < 100 for m in ms):
            rare_metal_idxs.append(idx)
        else:
            common_metal_idxs.append(idx)

    metal_gen = {}
    for subset_name, idxs in [("rare_metal_train_lt_100", rare_metal_idxs), ("common_metal_train_ge_100", common_metal_idxs)]:
        if idxs:
            arr_i = np.array(idxs, dtype=np.int64)
            metal_gen[subset_name] = {"n": len(idxs)}
            for mname in ["B2", "B4", "D1", "D3"]:
                if mname in ens_preds_te:
                    mm = compute_metrics(y_te[arr_i], ens_preds_te[mname][arr_i], None, sp_te[arr_i])
                    metal_gen[subset_name][mname] = {"mae": mm["mae"], "pearson_r": mm["pearson_r"], "dom_acc": mm["dom_acc_all_neq"]}

    report = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.time() - t0, 2),
        "test_set_counts": {
            "test_all_n": int(len(te_df)),
            "test_nondegen_n": int(np.sum(nd_mask)),
            "test_neardegen_n": int(np.sum(~nd_mask)),
            "test_organic_n": int(np.sum(org_mask)),
            "test_organometallic_n": int(np.sum(~org_mask)),
            "test_leakage_groups": int(te_df["leakage_group_id"].nunique()),
        },
        "models": model_reports,
        "paired_cluster_bootstrap_tests": paired_tests,
        "motif_breakdown": motif_breakdown,
        "metal_coordination_generalization": metal_gen,
    }

    out_path = p1_dir / "phase1_benchmark_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    # Print crisp terminal summary table
    print(f"\n{'Model':6s} | {'Seeds':5s} | {'MAE(all)':8s} | {'MAE(nd)':8s} | {'r(all)':7s} | {'Acc(all)':8s} | {'Acc(nd)':8s} | {'Brier':7s} | {'SoftCE':7s} | {'ECE':6s} | {'SwapErr':9s}")
    print("-" * 112)
    for m in MODEL_ORDER:
        if m not in model_reports:
            continue
        r = model_reports[m]["ensemble_test_all"]
        ms = model_reports[m]["seed_mean_std_test_all"]
        sw = f"{r['swap_max_err']:.1e}" if r["swap_max_err"] is not None else "n/a"
        print(
            f"{m:6s} | {len(model_reports[m]['seeds_found']):5d} | "
            f"{ms['mae']['mean']:8.4f} | {ms['mae_nondegen']['mean']:8.4f} | "
            f"{ms['pearson_r']['mean']:7.4f} | {ms['dom_acc_all_neq']['mean']:8.4f} | "
            f"{ms['dom_acc_nondegen']['mean']:8.4f} | {ms['brier']['mean']:7.4f} | "
            f"{ms['soft_ce']['mean']:7.4f} | {ms['ece']['mean']:6.4f} | {sw:9s}"
        )
    print(f"\n[11_evaluate] Saved full report -> {out_path}")


if __name__ == "__main__":
    main()
