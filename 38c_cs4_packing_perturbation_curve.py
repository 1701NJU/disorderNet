#!/usr/bin/env python3
"""
Phase 4 Step 38c (3-GPU Parallel — Bridging CS-3b and CS-4 Packing-Accuracy Sensitivity Curve):
  Quantifies how DisorderNet-Select (D3 3-seed) vs Steric_VdW vs Steric_minDist behave as
  3D crystal-environment packing coordinate noise sigma increases from 0.0 A (experimental)
  through 0.2-1.0 A (typical CSP/MLIP packing accuracy) up to 2.5 A (matching the empirically
  measured median 2.64 A host-packing reorganization across all 288 switching families).
  Evaluates BOTH:
    (1) Strict pure-2D RDKit-MMFF94 subset (has_mmff=True, 52 families, 302 envs)
    (2) Full 121-family CS-3b/CS-2 cohort (121 families, 694 envs)
(38c_cs4_packing_perturbation_curve.py)
"""

import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from importlib.machinery import SourceFileLoader

SIGMAS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.5]
N_REPS = 3


def eval_sigma_worker(args):
    sigma, gpu_id = args
    m23 = SourceFileLoader("m23", "/data/disorderGNN/23_routeB_align_and_eval_switching.py").load_module()
    m33 = SourceFileLoader("m33", "/data/disorderGNN/33_eval_crystalswitch_bench.py").load_module()
    m38b = SourceFileLoader("m38b", "/data/disorderGNN/38b_run_cs4_complete.py").load_module()

    cs_dir = Path("/data/disorderGNN/phase3/crystalswitch_bench")
    df_3b = pd.read_parquet(cs_dir / "cs3b_expanded_mmff_scored.parquet")
    df_fam = pd.read_parquet(cs_dir / "cs_ordered_families.parquet")
    df_env = pd.read_parquet(cs_dir / "cs_ordered_envs.parquet")
    g = np.load(cs_dir / "cs_ordered_graphs.npz", allow_pickle=False)

    fids_121 = set(df_3b["fam_id"].unique().tolist())
    fids_52_pure = set(df_fam.loc[df_fam["has_cs3b_mmff"] == True, "fam_id"].tolist())
    sub_env = df_env[df_env["fam_id"].isin(fids_121)].copy().reset_index(drop=True)

    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    d3_ens = m33.load_ensemble("D3", device)

    fam_cache = {}
    for fid in sub_env["fam_id"].unique():
        h0, h1 = int(g["fam_hz_ptr"][fid]), int(g["fam_hz_ptr"][fid + 1])
        c0, c1 = int(g["fam_cov_ptr"][fid]), int(g["fam_cov_ptr"][fid + 1])
        hz = g["fam_hz"][h0:h1]; flex_m = ~g["fam_core"][h0:h1]
        cu, cv, cbt = g["fam_cu"][c0:c1].astype(np.int64), g["fam_cv"][c0:c1].astype(np.int64), g["fam_cbt"][c0:c1].astype(np.uint8)
        e_idx = np.stack([np.concatenate([cu, cv]), np.concatenate([cv, cu])], axis=0) if len(cu) else np.zeros((2, 0), dtype=np.int64)
        b_typ = np.concatenate([cbt, cbt]) if len(cu) else np.zeros((0,), dtype=np.uint8)
        fam_cache[fid] = (hz, flex_m, e_idx, b_typ)

    env_cache = []
    for r in sub_env.itertuples(index=False):
        ei = int(r.env_idx)
        hp0, hp1 = int(g["env_hpos_ptr"][ei]), int(g["env_hpos_ptr"][ei + 1])
        ep0, ep1 = int(g["env_e_ptr"][ei]), int(g["env_e_ptr"][ei + 1])
        env_cache.append({
            "fam_id": int(r.fam_id), "is_pure52": int(r.fam_id) in fids_52_pure,
            "true_label": int(r.true_label), "temp_K": float(r.temp_K),
            "pA": g["env_hpos_A_mmff"][hp0:hp1].astype(np.float64),
            "pB": g["env_hpos_B_mmff"][hp0:hp1].astype(np.float64),
            "ez": g["env_z"][ep0:ep1],
            "ep": g["env_pos"][ep0:ep1].astype(np.float64),
        })

    reps = 1 if sigma == 0.0 else N_REPS
    acc_all = {m: {"top1": [], "auroc": [], "ndcg3": []} for m in ("D3", "Steric_VdW", "Steric_minDist")}
    acc_p52 = {m: {"top1": [], "auroc": [], "ndcg3": []} for m in ("D3", "Steric_VdW", "Steric_minDist")}

    for rep in range(reps):
        rng = np.random.default_rng(202600 + int(round(sigma * 100)) * 10 + rep)
        sd3 = np.zeros(len(env_cache), dtype=np.float64)
        svdw = np.zeros(len(env_cache), dtype=np.float64)
        smin = np.zeros(len(env_cache), dtype=np.float64)
        for idx, it in enumerate(env_cache):
            ep = it["ep"]
            ep_p = ep + rng.normal(0.0, sigma / np.sqrt(3.0), size=ep.shape) if (sigma > 0.0 and len(ep) > 0) else ep
            hz, flex_m, e_idx, b_typ = fam_cache[it["fam_id"]]
            _, _, sm, sv = m33.steric_metrics(hz, it["pA"], it["pB"], it["ez"], ep_p, flex_m)
            smin[idx] = sm
            svdw[idx] = sv
            b_ab = m23.make_d3_single_batch(hz, e_idx, b_typ, flex_m, it["pA"], it["pB"], it["ez"], ep_p, it["temp_K"], use_env=True)
            b_ba = m23.make_d3_single_batch(hz, e_idx, b_typ, flex_m, it["pB"], it["pA"], it["ez"], ep_p, it["temp_K"], use_env=True)
            sd3[idx] = 0.5 * (m33.predict_d_ens(d3_ens, b_ab, device) - m33.predict_d_ens(d3_ens, b_ba, device))

        df_s = pd.DataFrame({
            "fam_id": [it["fam_id"] for it in env_cache],
            "is_pure52": [it["is_pure52"] for it in env_cache],
            "true_label": [it["true_label"] for it in env_cache],
            "D3": sd3, "Steric_VdW": svdw, "Steric_minDist": smin,
        })
        df_52 = df_s[df_s["is_pure52"]]
        for m in ("D3", "Steric_VdW", "Steric_minDist"):
            ev1 = m38b.eval_ranking_tiesafe(df_s, m)
            ev2 = m38b.eval_ranking_tiesafe(df_52, m)
            for k in ("top1", "auroc", "ndcg3"):
                acc_all[m][k].append(ev1[k])
                acc_p52[m][k].append(ev2[k])

    def summarize(acc, nf, ne):
        row = {"sigma_A": sigma, "n_fams": nf, "n_envs": ne}
        for m in ("D3", "Steric_VdW", "Steric_minDist"):
            row[m] = {k: round(float(np.mean(acc[m][k])), 4) for k in ("top1", "auroc", "ndcg3")}
        row["D3_minus_VdW_top1"] = round(row["D3"]["top1"] - row["Steric_VdW"]["top1"], 4)
        row["D3_minus_minDist_top1"] = round(row["D3"]["top1"] - row["Steric_minDist"]["top1"], 4)
        row["D3_minus_VdW_auroc"] = round(row["D3"]["auroc"] - row["Steric_VdW"]["auroc"], 4)
        return row

    n52_envs = int(sum(1 for it in env_cache if it["is_pure52"]))
    r_all = summarize(acc_all, int(sub_env["fam_id"].nunique()), len(env_cache))
    r_p52 = summarize(acc_p52, len(fids_52_pure), n52_envs)
    print(f"  [GPU {gpu_id}] sigma={sigma:4.2f} A | Pure52 D3={r_p52['D3']['top1']:.4f} VdW={r_p52['Steric_VdW']['top1']:.4f} (+{r_p52['D3_minus_VdW_top1']:.4f}) | All121 D3={r_all['D3']['top1']:.4f} VdW={r_all['Steric_VdW']['top1']:.4f} (+{r_all['D3_minus_VdW_top1']:.4f})", flush=True)
    return sigma, r_p52, r_all


def main():
    t0 = time.time()
    n_gpus = max(1, torch.cuda.device_count())
    tasks = [(s, i % n_gpus) for i, s in enumerate(SIGMAS)]
    print(f"[38c] Launching {len(tasks)} sigma evaluations across {n_gpus} GPUs (spawn)...", flush=True)
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=n_gpus, mp_context=ctx) as ex:
        res = list(ex.map(eval_sigma_worker, tasks))
    res.sort(key=lambda x: x[0])

    out = {
        "description": "Packing-error degradation curve bridging experimental packing (sigma=0 A) through CSP/MLIP accuracy (0.2-1.0 A) to rigid-template mismatch (median 2.64 A in CS-4).",
        "host_packing_reorganization_across_288_fams_A": {
            "p10": 1.905, "p25": 2.167, "median": 2.642, "p75": 3.336, "p90": 4.864,
            "frac_le_1p0A": round(4 / 288, 4), "n_le_1p0A": 4, "n_total_fams": 288,
        },
        "cs4b_sealed_361_template_mismatch_A": {
            "p05": 1.839, "p10": 2.148, "p25": 2.587, "median": 3.228, "p75": 4.389,
            "n_le_1p0A": 4, "n_total_targets": 361,
        },
        "perturbation_curve_pure52_mmff": [x[1] for x in res],
        "perturbation_curve_all121_cohort": [x[2] for x in res],
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    out_path = Path("/data/disorderGNN/phase3/cs4_prospective/cs4_packing_perturbation_curve.json")
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[38c] Saved {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
