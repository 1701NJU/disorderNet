#!/usr/bin/env python3
"""
Phase 2 Complete Evaluation & Cluster-Bootstrap Suite (`P2-A06` & `P2-A07`)
(24_evaluate_phase2_complete.py)

Evaluates ALL models on:
  - `val` (dev set)
  - `gold_best210` (n=210 curated Bond 2021)
  - `sealed_csd2025` (n=192 completely sealed post-2021 CSD-2025 multi-T test set!)
  - `test_general` (n=595)

Compares:
  E0 (XGBoost), E1_flex (Scratch), E3 (Phase-1 D3), E6 (Ordered SSL),
  E7 (Disordered SSL), E8 (Geo Cov), E5_nodist (Occupancy Cov + Entropy), E5 (Full Flex)

Computes:
  - 3-seed ensemble + single-seed mean ± std for all 10 metrics:
      alpha_V, alpha_min, alpha_max, anisotropy, T3x3 comp6 MAE, T3x3 Frob MAE,
      NTE AUROC & AUPRC, Strong-NTE AUROC & AUPRC, Principal-axis angle_min & angle_max
      (well-separated >= 20 MK^-1 vs near-degenerate)
  - Leakage-group paired cluster-bootstrap p-values (1,000 resamples):
      * E6 vs E1_flex     (value of generic ordered-crystal SSL)
      * E7 vs E6          (data-distribution effect: disordered vs ordered under identical SSL)
      * E8 vs E7          (value of experimental multi-conformer geometry beyond SSL)
      * E5_nodist vs E8   (isolated value of true experimental occupancies!)
      * E5 vs E5_nodist   (isolated value of D3 teacher distillation!)
      * E5 vs E6          (DisorderNet-Flex vs matched ordered-crystal pretraining!)
      * E5 vs E1_flex     (total DisorderNet-Flex gain over scratch!)
      * E5 vs E3          (DisorderNet-Flex vs Phase-1 D3 transfer!)
  - Few-shot learning curve table across {5%, 10%, 25%, 50%, 100%} labeled data!
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xgboost as xgb

from importlib.machinery import SourceFileLoader

m16 = SourceFileLoader("m16", "/data/disorderGNN/16_evaluate_te_probe.py").load_module()
m22 = SourceFileLoader("m22", "/data/disorderGNN/22_train_eval_flex_te.py").load_module()


def ensure_e0_sealed_preds(te_dir: Path, seeds: list):
    """Run E0 XGBoost trained on ActaB train/val directly on sealed_csd2025 (zero tuning)."""
    df = pq.read_table(te_dir / "te_index.parquet").to_pandas()
    e0_df = pq.read_table(te_dir / "te_e0_features.parquet").to_pandas()
    s_df = pq.read_table(te_dir / "sealed_csd2025" / "sealed_index.parquet").to_pandas()
    s_e0 = pq.read_table(te_dir / "sealed_csd2025" / "sealed_e0_features.parquet").to_pandas()

    feat_cols = [c for c in e0_df.columns if c not in ("sample_idx", "sample_id")]
    X_all = np.nan_to_num(e0_df[feat_cols].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    X_s = np.nan_to_num(s_e0[feat_cols].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    tier_w = {"tier_1_gold": 1.0, "tier_2_multiT_clean": 1.0, "tier_3_twoT_clean": 0.65, "tier_4_noisy_extreme": 0.15}
    w_all = np.array([tier_w.get(t, 0.5) for t in df["quality_tier"]], dtype=np.float32)

    tr_m = (df["split"] == "train").to_numpy()
    va_m = (df["split"] == "val").to_numpy()
    tcols = ["pub_alpha_V", "pub_alpha_min", "pub_alpha_mid", "pub_alpha_max"]

    for seed in seeds:
        out_p = te_dir / "runs" / "E0" / f"seed_{seed}" / "preds_sealed_csd2025.npz"
        if out_p.exists():
            continue
        p_s = np.zeros((len(s_df), 4), dtype=np.float32)
        for j, tc in enumerate(tcols):
            y = df[tc].to_numpy(dtype=np.float32)
            reg = xgb.XGBRegressor(
                n_estimators=1500, max_depth=6, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
                min_child_weight=5.0, reg_alpha=1.0, reg_lambda=5.0, objective="reg:pseudohubererror",
                huber_slope=100.0, early_stopping_rounds=60, random_state=seed + j * 17, n_jobs=16, tree_method="hist",
            )
            reg.fit(X_all[tr_m], y[tr_m], sample_weight=w_all[tr_m], eval_set=[(X_all[va_m], y[va_m])], sample_weight_eval_set=[w_all[va_m]], verbose=False)
            p_s[:, j] = reg.predict(X_s)
        np.savez_compressed(out_p, sample_id=s_df["sample_id"].to_numpy(dtype=str), pred_scalars=p_s)


def ensure_phase1_probe_sealed_preds(te_dir: Path, seeds: list):
    """Evaluate already-trained E1/E2/E3 checkpoints on sealed_csd2025 (zero retraining, ~3s)."""
    import torch
    from torch.utils.data import DataLoader
    from disnet.data import DynamicEdgeBatchSampler
    from disnet.te_models import SCALE_MK, TEGraphStore, ThermalExpansionDataset, ThermalExpansionPaiNN

    s_df = pq.read_table(te_dir / "sealed_csd2025" / "sealed_index.parquet").to_pandas()
    s_store = TEGraphStore(te_dir / "sealed_csd2025" / "sealed_graphs.npz")
    ds = ThermalExpansionDataset(s_df, s_store, use_tier_weights=False)
    sampler = DynamicEdgeBatchSampler(ds.edge_counts, max_edges=180000, max_batch_size=64, shuffle=False, seed=0)
    loader = DataLoader(ds, batch_sampler=sampler, num_workers=2, collate_fn=ds.collate)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    for mname in ("E1", "E2", "E3"):
        for seed in seeds:
            ckpt_p = te_dir / "runs" / mname / f"seed_{seed}" / "best_model.pt"
            out_p = te_dir / "runs" / mname / f"seed_{seed}" / "preds_sealed_csd2025.npz"
            if not ckpt_p.exists() or out_p.exists():
                continue
            ckpt = torch.load(ckpt_p, map_location=device, weights_only=False)
            mod = ThermalExpansionPaiNN(hidden_dim=128, num_layers=4, num_rbf=32, cutoff=6.0, tensor_channels=64, dropout=0.1).to(device)
            mod.load_state_dict(ckpt["model_state_dict"])
            mod.eval()
            N = len(s_df)
            p_sc = np.empty((N, 4), dtype=np.float32)
            p_ten = np.empty((N, 3, 3), dtype=np.float32)
            gt_ten = np.empty((N, 3, 3), dtype=np.float32)
            pos = 0
            with torch.no_grad():
                for batch in loader:
                    bs = batch["batch_size"]
                    gt_ten[pos : pos + bs] = batch["y_tensor"].numpy()
                    b_dev = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
                    sc_h, ten_h = mod(b_dev)
                    p_sc[pos : pos + bs] = sc_h.cpu().numpy() * SCALE_MK
                    p_ten[pos : pos + bs] = ten_h.cpu().numpy() * SCALE_MK
                    pos += bs
            np.savez_compressed(
                out_p,
                sample_id=s_df["sample_id"].to_numpy(dtype=str),
                pred_scalars=p_sc,
                pred_tensor=p_ten,
                gt_tensor=gt_ten,
            )


def load_model_split_preds(te_dir: Path, model: str, split: str, seeds: list, frac_tag: str = "frac_100"):
    out = {}
    for s in seeds:
        if model in ("E0", "E1", "E2", "E3"):
            p = te_dir / "runs" / model / f"seed_{s}" / f"preds_{split}.npz"
        else:
            p = te_dir / "phase2_runs" / model / frac_tag / f"seed_{s}" / f"preds_{split}.npz"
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
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()

    te_dir = Path(args.te_dir).resolve()
    ensure_e0_sealed_preds(te_dir, args.seeds)
    ensure_phase1_probe_sealed_preds(te_dir, args.seeds)

    df = pq.read_table(te_dir / "te_index.parquet").to_pandas()
    s_df = pq.read_table(te_dir / "sealed_csd2025" / "sealed_index.parquet").to_pandas()
    splits_df = {
        "val": df[df["split"] == "val"].reset_index(drop=True),
        "gold_best210": df[df["split"] == "gold_best210"].reset_index(drop=True),
        "sealed_csd2025": s_df.reset_index(drop=True),
        "test_general": df[df["split"] == "test_general"].reset_index(drop=True),
    }

    all_models = ["E0", "E1_flex", "E3", "E6", "E7", "E8", "E5_nodist", "E5", "E6_frz", "E7_frz", "E8_frz", "E5_nodist_frz", "E5_frz"]
    report = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "models_frac100": {}, "paired_tests": {}, "few_shot_curves": {}}
    ens_cache = {sp: {} for sp in splits_df}

    present = []
    for m in all_models:
        sp_dict = {}
        ok_any = False
        for sp_name, sp_df in splits_df.items():
            d_s = load_model_split_preds(te_dir, m, sp_name, args.seeds, "frac_100")
            if not d_s:
                continue
            ok_any = True
            s_keys = sorted(d_s.keys())
            sc_l = [d_s[s]["pred_scalars"] for s in s_keys]
            ten_l = [d_s[s]["pred_tensor"] for s in s_keys if d_s[s]["pred_tensor"] is not None]
            gt_t = next((d_s[s]["gt_tensor"] for s in s_keys if d_s[s]["gt_tensor"] is not None), None)

            per_seed = {str(s): m22.compute_full_te_metrics(sp_df, d_s[s]["pred_scalars"], d_s[s]["pred_tensor"], d_s[s]["gt_tensor"]) for s in s_keys}
            ens_sc = np.mean(sc_l, axis=0)
            ens_ten = np.mean(ten_l, axis=0) if ten_l else None
            ens_m = m22.compute_full_te_metrics(sp_df, ens_sc, ens_ten, gt_t)
            ens_cache[sp_name][m] = (sp_df, ens_sc, ens_ten, gt_t)

            # Seed mean ± std
            ms = {}
            for k in ("alpha_V", "alpha_min", "alpha_max", "anisotropy"):
                vals = [per_seed[str(s)][k]["mae"] for s in s_keys]
                ms[k] = {"mae_mean": round(float(np.mean(vals)), 3), "mae_std": round(float(np.std(vals)), 3)}
            if ten_l:
                c6s = [per_seed[str(s)]["tensor_3x3"]["comp6_mae"] for s in s_keys]
                frs = [per_seed[str(s)]["tensor_3x3"]["frob_mae"] for s in s_keys]
                ms["comp6_mae"] = {"mean": round(float(np.mean(c6s)), 3), "std": round(float(np.std(c6s)), 3)}
                ms["frob_mae"] = {"mean": round(float(np.mean(frs)), 3), "std": round(float(np.std(frs)), 3)}
            sp_dict[sp_name] = {"seeds": s_keys, "seed_mean_std": ms, "ensemble": ens_m}
        if ok_any:
            present.append(m)
            report["models_frac100"][m] = sp_dict

    # Paired cluster-bootstrap hypothesis ladder
    comparisons = [
        ("E6_vs_E1_ordered_SSL_vs_scratch", "E6", "E1_flex"),
        ("E7_vs_E6_disordered_vs_ordered_SSL", "E7", "E6"),
        ("E8_vs_E7_geo_cov_vs_dis_SSL", "E8", "E7"),
        ("E5nodist_vs_E8_true_occ_vs_geo", "E5_nodist", "E8"),
        ("E5_vs_E5nodist_D3_distill_gain", "E5", "E5_nodist"),
        ("E5_vs_E6_flex_vs_ordered_SSL", "E5", "E6"),
        ("E5_vs_E1_flex_vs_scratch", "E5", "E1_flex"),
        ("E5_vs_E8_flex_vs_geo", "E5", "E8"),
        ("E5_vs_E0_flex_vs_xgb", "E5", "E0"),
        ("E5frz_vs_E6frz_frozen_flex_vs_ord", "E5_frz", "E6_frz"),
        ("E5frz_vs_E8frz_frozen_flex_vs_geo", "E5_frz", "E8_frz"),
    ]
    for sp_name in ("gold_best210", "sealed_csd2025", "val"):
        report["paired_tests"][sp_name] = {}
        for cname, ma, mb in comparisons:
            if ma in ens_cache[sp_name] and mb in ens_cache[sp_name]:
                df_s, sca, tena, gtt = ens_cache[sp_name][ma]
                _, scb, tenb, _ = ens_cache[sp_name][mb]
                gids = df_s["leakage_group_id"].to_numpy()
                y_sc = df_s[["pub_alpha_V", "pub_alpha_min", "pub_alpha_mid", "pub_alpha_max"]].to_numpy(dtype=np.float64)
                pt = {
                    "alpha_V": m16.paired_cluster_boot_reg(y_sc[:, 0], sca[:, 0], scb[:, 0], gids, args.n_boot),
                    "alpha_min": m16.paired_cluster_boot_reg(y_sc[:, 1], sca[:, 1], scb[:, 1], gids, args.n_boot),
                    "alpha_max": m16.paired_cluster_boot_reg(y_sc[:, 3], sca[:, 3], scb[:, 3], gids, args.n_boot),
                    "anisotropy": m16.paired_cluster_boot_reg(y_sc[:, 3] - y_sc[:, 1], sca[:, 3] - sca[:, 1], scb[:, 3] - scb[:, 1], gids, args.n_boot),
                }
                if tena is not None and tenb is not None and gtt is not None:
                    tv = df_s["tensor_valid"].to_numpy(dtype=bool)
                    if np.any(tv):
                        pt["tensor_3x3"] = m16.paired_cluster_boot_tensor(gtt[tv], tena[tv], tenb[tv], gids[tv], args.n_boot)
                report["paired_tests"][sp_name][cname] = pt

    # Few-shot learning curves ({5%, 10%, 25%, 50%, 100%})
    fs_models = ["E1_flex", "E6", "E7", "E8", "E5_nodist", "E5"]
    for frac in [5, 10, 25, 50, 100]:
        ftag = f"frac_{frac:03d}"
        report["few_shot_curves"][ftag] = {}
        for m in fs_models:
            f_entry = {}
            for sp_name in ("gold_best210", "sealed_csd2025"):
                d_s = load_model_split_preds(te_dir, m, sp_name, args.seeds, ftag)
                if not d_s:
                    continue
                sp_df = splits_df[sp_name]
                s_keys = sorted(d_s.keys())
                ens_sc = np.mean([d_s[s]["pred_scalars"] for s in s_keys], axis=0)
                ten_l = [d_s[s]["pred_tensor"] for s in s_keys if d_s[s]["pred_tensor"] is not None]
                ens_ten = np.mean(ten_l, axis=0) if ten_l else None
                gt_t = next((d_s[s]["gt_tensor"] for s in s_keys if d_s[s]["gt_tensor"] is not None), None)
                em = m22.compute_full_te_metrics(sp_df, ens_sc, ens_ten, gt_t)
                f_entry[sp_name] = {
                    "n_seeds": len(s_keys),
                    "alpha_V_mae": em["alpha_V"]["mae"],
                    "alpha_min_mae": em["alpha_min"]["mae"],
                    "alpha_max_mae": em["alpha_max"]["mae"],
                    "aniso_mae": em["anisotropy"]["mae"],
                    "comp6_mae": em["tensor_3x3"]["comp6_mae"] if "tensor_3x3" in em else None,
                    "frob_mae": em["tensor_3x3"]["frob_mae"] if "tensor_3x3" in em else None,
                    "nte_auroc": em["screening"]["nte_lt_0"]["auroc"],
                    "nte_auprc": em["screening"]["nte_lt_0"]["auprc"],
                }
            if f_entry:
                report["few_shot_curves"][ftag][m] = f_entry

    out_path = te_dir / "phase2_complete_benchmark_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Print comprehensive tables for BOTH gold_best210 AND sealed_csd2025
    for sp_name in ("gold_best210", "sealed_csd2025"):
        print(f"\n==================== {sp_name} (3-seed ensemble) ====================")
        print(f"{'Model':13s} | {'aV':6s} | {'aMin':6s} | {'aMax':6s} | {'Aniso':6s} | {'c6':6s} | {'Frob':6s} | {'NTE AUC/PRC':13s} | {'AngMin/Max(deg)':15s}")
        print("-" * 105)
        for m in present:
            if sp_name not in report["models_frac100"][m]:
                continue
            e = report["models_frac100"][m][sp_name]["ensemble"]
            c6 = f"{e['tensor_3x3']['comp6_mae']:6.2f}" if "tensor_3x3" in e else "   n/a"
            fr = f"{e['tensor_3x3']['frob_mae']:6.2f}" if "tensor_3x3" in e else "   n/a"
            ang = f"{e['tensor_3x3']['angle_min_sep_mean_deg']}/{e['tensor_3x3']['angle_max_sep_mean_deg']}" if "tensor_3x3" in e else "n/a"
            nte = f"{e['screening']['nte_lt_0']['auroc']:.3f}/{e['screening']['nte_lt_0']['auprc']:.3f}" if e["screening"]["nte_lt_0"]["auroc"] is not None else "n/a"
            print(
                f"{m:13s} | {e['alpha_V']['mae']:6.2f} | {e['alpha_min']['mae']:6.2f} | {e['alpha_max']['mae']:6.2f} | "
                f"{e['anisotropy']['mae']:6.2f} | {c6} | {fr} | {nte:13s} | {ang:15s}"
            )

    print("\n==================== PAIRED CLUSTER-BOOTSTRAP TESTS ====================")
    for sp_name in ("gold_best210", "sealed_csd2025"):
        print(f"\n--- {sp_name} ---")
        for cname, pt in report["paired_tests"][sp_name].items():
            av = pt["alpha_V"]; ax = pt["alpha_max"]
            t_s = f" | c6={pt['tensor_3x3']['delta_comp6_mae']:+.2f}(p={pt['tensor_3x3']['p_value_comp6']:.3f}) Frob={pt['tensor_3x3']['delta_frob_mae']:+.2f}(p={pt['tensor_3x3']['p_value_frob']:.3f})" if "tensor_3x3" in pt else ""
            print(f"  {cname:36s}: aV={av['delta_mae']:+.2f}(p={av['p_value_mae']:.3f}) aMax={ax['delta_mae']:+.2f}(p={ax['p_value_mae']:.3f}){t_s}")

    print(f"\nSaved complete Phase-2 benchmark report -> {out_path}")


if __name__ == "__main__":
    main()
