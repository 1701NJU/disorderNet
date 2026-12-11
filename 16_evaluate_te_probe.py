#!/usr/bin/env python3
"""
Phase 2 Thermal Expansion Transfer Probe Evaluation & Cluster-Bootstrap Report
(16_evaluate_te_probe.py)

Aggregates 3-seed predictions across E0 (XGBoost), E1 (Scratch PaiNN),
E2 (Frozen D3 Encoder), E3 (Fine-tuned D3 Encoder) — and seamlessly supports
E5 / E_ord if present — across:
  - `gold_best210` (n=210 curated multi-T gold standard)
  - `gold_best210_unseen_D3` (n=186 strictly unseen in Phase-1 D3 training)
  - `test_general` (n=595 held-out general ActaB test split)
  - `test_general_multiT` (held-out N >= 3 multi-T subset of test_general)
  - `test_general_unseen_D3` (n=530)

Runs leakage-group-level paired cluster bootstrap (1,000 resamples) to test:
  - E2 vs E1 (frozen D3 representation transfer)
  - E3 vs E1 (fine-tuned D3 transfer gain)
  - E3 vs E0 & E1 vs E0 (vs 78-feature 3D-packing XGBoost)
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score


def paired_cluster_boot_reg(y_true, pa, pb, group_ids, n_boot=1000, seed=42):
    """Paired cluster bootstrap on regression MAE (A minus B; negative => A better) and Pearson r."""
    rng = np.random.default_rng(seed)
    uniq_g, inv = np.unique(group_ids, return_inverse=True)
    n_g = len(uniq_g)
    y = np.asarray(y_true, dtype=np.float64)
    a = np.asarray(pa, dtype=np.float64)
    b = np.asarray(pb, dtype=np.float64)

    ae_a = np.abs(a - y)
    ae_b = np.abs(b - y)
    g_n = np.bincount(inv, minlength=n_g).astype(np.float64)
    g_dae = np.bincount(inv, weights=ae_a - ae_b, minlength=n_g)

    obs_mae_a = float(np.mean(ae_a))
    obs_mae_b = float(np.mean(ae_b))
    obs_dmae = obs_mae_a - obs_mae_b

    d_maes = np.empty(n_boot, dtype=np.float64)
    for k in range(n_boot):
        w = rng.multinomial(n_g, np.full(n_g, 1.0 / n_g))
        N = float(np.dot(w, g_n))
        d_maes[k] = float(np.dot(w, g_dae) / max(1.0, N))

    p_mae = float(2.0 * min(np.mean(d_maes >= 0.0), np.mean(d_maes <= 0.0)))
    return {
        "mae_a": round(obs_mae_a, 3),
        "mae_b": round(obs_mae_b, 3),
        "delta_mae": round(obs_dmae, 3),
        "rel_mae_reduction_pct": round(-100.0 * obs_dmae / max(1e-9, obs_mae_b), 2),
        "delta_mae_95ci": [round(float(np.percentile(d_maes, 2.5)), 3), round(float(np.percentile(d_maes, 97.5)), 3)],
        "p_value_mae": round(p_mae, 4),
    }


def paired_cluster_boot_tensor(gt_ten, pa_ten, pb_ten, group_ids, n_boot=1000, seed=42):
    """Paired cluster bootstrap on 6-component symmetric tensor MAE and Frobenius MAE."""
    idx_i = [0, 1, 2, 0, 0, 1]
    idx_j = [0, 1, 2, 1, 2, 2]
    ea6 = np.mean(np.abs(pa_ten[:, idx_i, idx_j] - gt_ten[:, idx_i, idx_j]), axis=-1)
    eb6 = np.mean(np.abs(pb_ten[:, idx_i, idx_j] - gt_ten[:, idx_i, idx_j]), axis=-1)
    fa = np.sqrt(np.sum((pa_ten - gt_ten) ** 2, axis=(-2, -1)))
    fb = np.sqrt(np.sum((pb_ten - gt_ten) ** 2, axis=(-2, -1)))

    rng = np.random.default_rng(seed)
    uniq_g, inv = np.unique(group_ids, return_inverse=True)
    n_g = len(uniq_g)
    g_n = np.bincount(inv, minlength=n_g).astype(np.float64)
    g_d6 = np.bincount(inv, weights=ea6 - eb6, minlength=n_g)
    g_df = np.bincount(inv, weights=fa - fb, minlength=n_g)

    obs6 = float(np.mean(ea6) - np.mean(eb6))
    obsf = float(np.mean(fa) - np.mean(fb))
    b6, bf = np.empty(n_boot), np.empty(n_boot)
    for k in range(n_boot):
        w = rng.multinomial(n_g, np.full(n_g, 1.0 / n_g))
        N = max(1.0, float(np.dot(w, g_n)))
        b6[k] = float(np.dot(w, g_d6) / N)
        bf[k] = float(np.dot(w, g_df) / N)

    p6 = float(2.0 * min(np.mean(b6 >= 0.0), np.mean(b6 <= 0.0)))
    pf = float(2.0 * min(np.mean(bf >= 0.0), np.mean(bf <= 0.0)))
    return {
        "comp6_mae_a": round(float(np.mean(ea6)), 3),
        "comp6_mae_b": round(float(np.mean(eb6)), 3),
        "delta_comp6_mae": round(obs6, 3),
        "rel_comp6_reduction_pct": round(-100.0 * obs6 / max(1e-9, float(np.mean(eb6))), 2),
        "p_value_comp6": round(p6, 4),
        "frob_mae_a": round(float(np.mean(fa)), 3),
        "frob_mae_b": round(float(np.mean(fb)), 3),
        "delta_frob_mae": round(obsf, 3),
        "rel_frob_reduction_pct": round(-100.0 * obsf / max(1e-9, float(np.mean(fb))), 2),
        "p_value_frob": round(pf, 4),
    }


def eval_split_metrics(df_sub, p_sc, p_ten=None, gt_ten=None):
    y_sc = df_sub[["pub_alpha_V", "pub_alpha_min", "pub_alpha_mid", "pub_alpha_max"]].to_numpy(dtype=np.float64)
    p = p_sc.astype(np.float64)
    res = {"n": int(len(df_sub)), "n_groups": int(df_sub["leakage_group_id"].nunique())}
    for j, nm in enumerate(["alpha_V", "alpha_min", "alpha_mid", "alpha_max"]):
        err = p[:, j] - y_sc[:, j]
        res[nm] = {
            "mae": round(float(np.mean(np.abs(err))), 3),
            "med_ae": round(float(np.median(np.abs(err))), 3),
            "rmse": round(float(np.sqrt(np.mean(err ** 2))), 3),
            "pearson_r": round(float(pearsonr(y_sc[:, j], p[:, j])[0]) if np.std(p[:, j]) > 1e-9 else 0.0, 4),
            "spearman_rho": round(float(spearmanr(y_sc[:, j], p[:, j])[0]) if np.std(p[:, j]) > 1e-9 else 0.0, 4),
        }
    y_an = y_sc[:, 3] - y_sc[:, 1]
    p_an = p[:, 3] - p[:, 1]
    res["anisotropy"] = {
        "mae": round(float(np.mean(np.abs(p_an - y_an))), 3),
        "med_ae": round(float(np.median(np.abs(p_an - y_an))), 3),
        "pearson_r": round(float(pearsonr(y_an, p_an)[0]) if np.std(p_an) > 1e-9 else 0.0, 4),
        "spearman_rho": round(float(spearmanr(y_an, p_an)[0]) if np.std(p_an) > 1e-9 else 0.0, 4),
    }
    def safe_auc(yb, sc):
        return round(float(roc_auc_score(yb, sc)), 4) if len(np.unique(yb)) >= 2 else None
    res["screening_auroc"] = {
        "nte_lt_0": safe_auc((y_sc[:, 1] < 0.0).astype(int), -p[:, 1]),
        "strong_nte_lt_neg10": safe_auc((y_sc[:, 1] < -10.0).astype(int), -p[:, 1]),
        "high_aniso_gt_150": safe_auc((y_an > 150.0).astype(int), p_an),
    }

    if p_ten is not None and gt_ten is not None:
        tv = df_sub["tensor_valid"].to_numpy(dtype=bool)
        if np.any(tv):
            pt = p_ten[tv].astype(np.float64)
            gt = gt_ten[tv].astype(np.float64)
            idx_i, idx_j = [0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]
            diff6 = pt[:, idx_i, idx_j] - gt[:, idx_i, idx_j]
            frob = np.sqrt(np.sum((pt - gt) ** 2, axis=(-2, -1)))
            pe = np.sort(np.linalg.eigvalsh(pt), axis=-1)
            ge = np.sort(np.linalg.eigvalsh(gt), axis=-1)
            res["tensor_3x3"] = {
                "n_valid": int(np.sum(tv)),
                "comp6_mae": round(float(np.mean(np.abs(diff6))), 3),
                "comp6_med_ae": round(float(np.median(np.abs(diff6))), 3),
                "frob_mae": round(float(np.mean(frob)), 3),
                "frob_rmse": round(float(np.sqrt(np.mean(frob ** 2))), 3),
                "eig_min_mae": round(float(np.mean(np.abs(pe[:, 0] - ge[:, 0]))), 3),
                "eig_max_mae": round(float(np.mean(np.abs(pe[:, 2] - ge[:, 2]))), 3),
                "eig_min_r": round(float(pearsonr(ge[:, 0], pe[:, 0])[0]), 4),
                "eig_max_r": round(float(pearsonr(ge[:, 2], pe[:, 2])[0]), 4),
                "trace_r": round(float(pearsonr(gt[:, 0, 0] + gt[:, 1, 1] + gt[:, 2, 2], pt[:, 0, 0] + pt[:, 1, 1] + pt[:, 2, 2])[0]), 4),
            }
    return res


def load_preds(runs_dir: Path, model: str, split: str, seeds: list):
    out = {}
    for s in seeds:
        p = runs_dir / model / f"seed_{s}" / f"preds_{split}.npz"
        if p.exists():
            with np.load(p, allow_pickle=False) as d:
                out[s] = {
                    "pred_scalars": d["pred_scalars"],
                    "pred_tensor": d["pred_tensor"] if "pred_tensor" in d else None,
                    "gt_tensor": d["gt_tensor"] if "gt_tensor" in d else None,
                }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--te-dir", default="/data/disorderGNN/phase2/thermal_expansion")
    parser.add_argument("--models", nargs="+", default=["E0", "E1", "E2", "E3", "E_ord", "E5"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()

    te_dir = Path(args.te_dir).resolve()
    runs_dir = te_dir / "runs"
    df = pq.read_table(te_dir / "te_index.parquet").to_pandas()

    splits_def = {
        "gold_best210": (df[df["split"] == "gold_best210"].reset_index(drop=True), "gold_best210", None),
        "gold_best210_unseen_D3": (df[df["split"] == "gold_best210"].reset_index(drop=True), "gold_best210", "unseen"),
        "test_general": (df[df["split"] == "test_general"].reset_index(drop=True), "test_general", None),
        "test_general_multiT": (df[df["split"] == "test_general"].reset_index(drop=True), "test_general", "multiT"),
        "test_general_unseen_D3": (df[df["split"] == "test_general"].reset_index(drop=True), "test_general", "unseen"),
    }

    report = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "models": {}, "paired_tests": {}}
    ens_cache = {sp: {} for sp in splits_def}

    present_models = []
    for m in args.models:
        p_go = load_preds(runs_dir, m, "gold_best210", args.seeds)
        p_te = load_preds(runs_dir, m, "test_general", args.seeds)
        if not p_go or not p_te:
            continue
        present_models.append(m)
        seeds_found = sorted(p_go.keys())
        m_rep = {"seeds_found": seeds_found, "splits": {}}

        raw_by_base = {"gold_best210": p_go, "test_general": p_te}
        for sp_label, (base_df, base_sp, filt) in splits_def.items():
            if filt == "unseen":
                mask = (~base_df["overlap_d3_train"]).to_numpy()
            elif filt == "multiT":
                mask = (base_df["n_temps"] >= 3).to_numpy()
            else:
                mask = np.ones(len(base_df), dtype=bool)
            sub_df = base_df[mask].reset_index(drop=True)
            d_seeds = raw_by_base[base_sp]

            per_seed_m = {}
            sc_list, ten_list = [], []
            gt_ten_sub = None
            for s in seeds_found:
                sc = d_seeds[s]["pred_scalars"][mask]
                sc_list.append(sc)
                ten = d_seeds[s]["pred_tensor"][mask] if d_seeds[s]["pred_tensor"] is not None else None
                gt = d_seeds[s]["gt_tensor"][mask] if d_seeds[s]["gt_tensor"] is not None else None
                if ten is not None:
                    ten_list.append(ten)
                    gt_ten_sub = gt
                per_seed_m[str(s)] = eval_split_metrics(sub_df, sc, ten, gt)

            # Seed mean ± std for key metrics
            ms = {}
            for k in ["alpha_V", "alpha_min", "alpha_max", "anisotropy"]:
                maes = [per_seed_m[str(s)][k]["mae"] for s in seeds_found]
                rs = [per_seed_m[str(s)][k]["pearson_r"] for s in seeds_found]
                ms[k] = {
                    "mae_mean": round(float(np.mean(maes)), 3),
                    "mae_std": round(float(np.std(maes)), 3),
                    "r_mean": round(float(np.mean(rs)), 4),
                    "r_std": round(float(np.std(rs)), 4),
                }
            if ten_list:
                c6s = [per_seed_m[str(s)]["tensor_3x3"]["comp6_mae"] for s in seeds_found]
                ms["tensor_comp6_mae"] = {"mean": round(float(np.mean(c6s)), 3), "std": round(float(np.std(c6s)), 3)}

            ens_sc = np.mean(sc_list, axis=0)
            ens_ten = np.mean(ten_list, axis=0) if ten_list else None
            ens_m = eval_split_metrics(sub_df, ens_sc, ens_ten, gt_ten_sub)
            ens_cache[sp_label][m] = (sub_df, ens_sc, ens_ten, gt_ten_sub)
            m_rep["splits"][sp_label] = {"seed_mean_std": ms, "ensemble": ens_m, "per_seed": per_seed_m}

        report["models"][m] = m_rep

    # Paired cluster-bootstrap tests
    pairs = [
        ("E2_vs_E1_frozen_D3_vs_scratch", "E2", "E1"),
        ("E3_vs_E1_finetuned_D3_vs_scratch", "E3", "E1"),
        ("E3_vs_E2_finetuned_vs_frozen", "E3", "E2"),
        ("E3_vs_E0_finetuned_D3_vs_xgb", "E3", "E0"),
        ("E2_vs_E0_frozen_D3_vs_xgb", "E2", "E0"),
        ("E1_vs_E0_scratch_vs_xgb", "E1", "E0"),
    ]
    for sp_label in ["gold_best210", "gold_best210_unseen_D3", "test_general", "test_general_multiT"]:
        report["paired_tests"][sp_label] = {}
        for pname, ma, mb in pairs:
            if ma in ens_cache[sp_label] and mb in ens_cache[sp_label]:
                df_s, sca, tena, gtt = ens_cache[sp_label][ma]
                _, scb, tenb, _ = ens_cache[sp_label][mb]
                gids = df_s["leakage_group_id"].to_numpy()
                y_sc = df_s[["pub_alpha_V", "pub_alpha_min", "pub_alpha_mid", "pub_alpha_max"]].to_numpy(dtype=np.float64)
                pt = {
                    "alpha_V": paired_cluster_boot_reg(y_sc[:, 0], sca[:, 0], scb[:, 0], gids, args.n_boot),
                    "alpha_min": paired_cluster_boot_reg(y_sc[:, 1], sca[:, 1], scb[:, 1], gids, args.n_boot),
                    "alpha_max": paired_cluster_boot_reg(y_sc[:, 3], sca[:, 3], scb[:, 3], gids, args.n_boot),
                    "anisotropy": paired_cluster_boot_reg(y_sc[:, 3] - y_sc[:, 1], sca[:, 3] - sca[:, 1], scb[:, 3] - scb[:, 1], gids, args.n_boot),
                }
                if tena is not None and tenb is not None and gtt is not None:
                    tv = df_s["tensor_valid"].to_numpy(dtype=bool)
                    if np.any(tv):
                        pt["tensor_3x3"] = paired_cluster_boot_tensor(gtt[tv], tena[tv], tenb[tv], gids[tv], args.n_boot)
                report["paired_tests"][sp_label][pname] = pt

    out_path = te_dir / "te_transfer_probe_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Crisp summary tables
    for sp_label in ["gold_best210", "gold_best210_unseen_D3", "test_general", "test_general_multiT"]:
        print(f"\n================ {sp_label} (3-seed ensemble) ================")
        print(f"{'Model':6s} | {'aV MAE (r)':16s} | {'aMin MAE (r)':16s} | {'aMax MAE (r)':16s} | {'Aniso MAE (r)':16s} | {'T3x3 c6/Frob':14s} | {'NTE AUC':7s}")
        print("-" * 108)
        for m in present_models:
            e = report["models"][m]["splits"][sp_label]["ensemble"]
            t_str = f"{e['tensor_3x3']['comp6_mae']:5.1f} / {e['tensor_3x3']['frob_mae']:5.1f}" if "tensor_3x3" in e else "     n/a      "
            print(
                f"{m:6s} | {e['alpha_V']['mae']:6.2f} ({e['alpha_V']['pearson_r']:+.3f}) | "
                f"{e['alpha_min']['mae']:6.2f} ({e['alpha_min']['pearson_r']:+.3f}) | "
                f"{e['alpha_max']['mae']:6.2f} ({e['alpha_max']['pearson_r']:+.3f}) | "
                f"{e['anisotropy']['mae']:6.2f} ({e['anisotropy']['pearson_r']:+.3f}) | "
                f"{t_str:14s} | {str(e['screening_auroc']['nte_lt_0']):7s}"
            )

    print("\n================ PAIRED CLUSTER BOOTSTRAP (gold_best210 & test_general) ================")
    for sp_label in ["gold_best210", "gold_best210_unseen_D3", "test_general"]:
        print(f"\n--- {sp_label} ---")
        for pname, pt in report["paired_tests"][sp_label].items():
            av = pt["alpha_V"]; am = pt["alpha_min"]; ax = pt["alpha_max"]
            t_txt = ""
            if "tensor_3x3" in pt:
                tt = pt["tensor_3x3"]
                t_txt = f" | T6={tt['delta_comp6_mae']:+.2f}({tt['rel_comp6_reduction_pct']:+.1f}%, p={tt['p_value_comp6']:.4f})"
            print(
                f"  {pname:34s}: aV={av['delta_mae']:+.2f}({av['rel_mae_reduction_pct']:+.1f}%, p={av['p_value_mae']:.4f}) | "
                f"aMin={am['delta_mae']:+.2f}(p={am['p_value_mae']:.4f}) | "
                f"aMax={ax['delta_mae']:+.2f}(p={ax['p_value_mae']:.4f}){t_txt}"
            )
    print(f"\nSaved full report -> {out_path}")


if __name__ == "__main__":
    main()
