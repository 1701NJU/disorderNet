#!/usr/bin/env python3
"""
Phase 4 Step 40 (P1 Methodological Control): Contact Ablation Controls on CrystalSwitch-Bench
  1. Equal-Atom-Count Subsampled Ablation (direct_partner vs host_self_packing vs random_env)
  2. Equal-Contact-Count Ablation (<4.5 A to flexible moiety: direct vs packing vs random;
     AND pi-pi contacts vs H-bond contacts vs random contacts matched to exact contact count!)
  3. Joint Ablation (direct_partner + host_self_packing removed together -> isolated) to quantify
     additivity / non-linear OOD interaction cleanly!

Strictly reports MODEL SELECTIVITY SENSITIVITY (|Delta S_AB|), NOT physical interaction energy.
Parallelized across 3 GPUs (cuda:0, cuda:1, cuda:2) for fast execution (~2-3 min).
(40_run_contact_ablation_controls.py)
"""

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from scipy.spatial import cKDTree

from importlib.machinery import SourceFileLoader

CUTOFF = 6.0
CONTACT_R = 4.5
N_REPS = 5


def _gpu_worker(args):
    gpu_id, env_rows_chunk = args
    import sys
    sys.path.insert(0, "/data/disorderGNN")
    m23 = SourceFileLoader("m23", "/data/disorderGNN/23_routeB_align_and_eval_switching.py").load_module()
    m33 = SourceFileLoader("m33", "/data/disorderGNN/33_eval_crystalswitch_bench.py").load_module()

    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    d3_ens = m33.load_ensemble("D3", device)
    cs_dir = Path("/data/disorderGNN/phase3/crystalswitch_bench")
    with np.load(cs_dir / "cs_ordered_graphs.npz", allow_pickle=False) as _z:
        g = {k: _z[k] for k in _z.files}

    out_rows = []
    for r in env_rows_chunk:
        e_i = int(r["env_idx"])
        f_i = int(r["fam_id"])
        axis = str(r["axis"])
        true_lbl = int(r["true_label"])
        tk = float(r["temp_K"])
        use_blind = bool(r["cs3a_strict_blind"])

        h0, h1 = int(g["fam_hz_ptr"][f_i]), int(g["fam_hz_ptr"][f_i + 1])
        c0, c1 = int(g["fam_cov_ptr"][f_i]), int(g["fam_cov_ptr"][f_i + 1])
        hz = g["fam_hz"][h0:h1]
        harom = g["fam_harom"][h0:h1]
        core_m = g["fam_core"][h0:h1]
        flex_m = ~core_m
        cu, cv, cbt = g["fam_cu"][c0:c1].astype(np.int64), g["fam_cv"][c0:c1].astype(np.int64), g["fam_cbt"][c0:c1].astype(np.uint8)
        ei = np.stack([np.concatenate([cu, cv]), np.concatenate([cv, cu])], axis=0) if len(cu) else np.zeros((2, 0), dtype=np.int64)
        bt = np.concatenate([cbt, cbt]) if len(cu) else np.zeros((0,), dtype=np.uint8)

        ep0, ep1 = int(g["env_hpos_ptr"][e_i]), int(g["env_hpos_ptr"][e_i + 1])
        ee0, ee1 = int(g["env_e_ptr"][e_i]), int(g["env_e_ptr"][e_i + 1])
        pA = (g["env_hpos_A_blind"] if use_blind else g["env_hpos_A"])[ep0:ep1].astype(np.float64)
        pB = (g["env_hpos_B_blind"] if use_blind else g["env_hpos_B"])[ep0:ep1].astype(np.float64)

        ez_raw = g["env_z"][ee0:ee1]
        ep_raw = g["env_pos"][ee0:ee1].astype(np.float64)
        er_raw = g["env_role"][ee0:ee1]
        ea_raw = g["env_arom"][ee0:ee1]
        if len(ez_raw) == 0:
            continue

        # Restrict to exact 6.0 A active environment shell around (pA, pB)
        both_p = np.concatenate([pA, pB], axis=0)
        ds6, _ = cKDTree(both_p).query(ep_raw, k=1)
        w6 = ds6 <= CUTOFF
        ez, ep, er, ea = ez_raw[w6], ep_raw[w6], er_raw[w6], ea_raw[w6]
        ne = len(ez)
        if ne == 0:
            continue

        def score_keep(keep_mask):
            b = m23.make_d3_single_batch(hz, ei, bt, flex_m, pA, pB, ez[keep_mask], ep[keep_mask], tk, use_env=True)
            return m33.predict_d_ens(d3_ens, b, device)

        s_full = score_keep(np.ones(ne, dtype=bool))
        # Joint ablation: remove ALL env atoms (= isolated D3!)
        b_iso = m23.make_d3_single_batch(hz, ei, bt, flex_m, pA, pB, np.zeros((0,), dtype=np.uint8), np.zeros((0, 3), dtype=np.float64), tk, use_env=True)
        s_joint_iso = m33.predict_d_ens(d3_ens, b_iso, device)

        idx_dir = np.where(er != 0)[0]
        idx_pak = np.where(er == 0)[0]
        ds_dir_full = float(s_full - score_keep(er == 0)) if len(idx_dir) > 0 else 0.0
        ds_pak_full = float(s_full - score_keep(er != 0)) if len(idx_pak) > 0 else 0.0
        ds_joint = float(s_full - s_joint_iso)

        rng = np.random.default_rng(202600 + e_i)

        # 1. EQUAL-ATOM-COUNT SUBSAMPLED ABLATION (K_atom = min(n_dir, n_pak))
        k_atom = min(len(idx_dir), len(idx_pak))
        eq_atom_dir, eq_atom_pak, eq_atom_rnd = np.nan, np.nan, np.nan
        eq_atom_dir_sup, eq_atom_pak_sup, eq_atom_rnd_sup = np.nan, np.nan, np.nan
        sgn = 1.0 if true_lbl == 1 else -1.0
        if k_atom >= 3:
            v_d, v_p, v_r = [], [], []
            sd_l, sp_l, sr_l = [], [], []
            for _ in range(N_REPS):
                rm_d = rng.choice(idx_dir, size=k_atom, replace=False)
                rm_p = rng.choice(idx_pak, size=k_atom, replace=False)
                rm_r = rng.choice(ne, size=k_atom, replace=False)
                for rm, vl, sl in ((rm_d, v_d, sd_l), (rm_p, v_p, sp_l), (rm_r, v_r, sr_l)):
                    km = np.ones(ne, dtype=bool); km[rm] = False
                    ds = float(s_full - score_keep(km))
                    vl.append(abs(ds)); sl.append(ds * sgn)
            eq_atom_dir, eq_atom_pak, eq_atom_rnd = float(np.mean(v_d)), float(np.mean(v_p)), float(np.mean(v_r))
            eq_atom_dir_sup, eq_atom_pak_sup, eq_atom_rnd_sup = float(np.mean(sd_l)), float(np.mean(sp_l)), float(np.mean(sr_l))

        # 2. EQUAL-CONTACT-COUNT ABLATION (<4.5 A to flexible moiety!)
        both_flex = np.concatenate([pA[flex_m], pB[flex_m]], axis=0)
        dflex, _ = cKDTree(both_flex).query(ep, k=1)
        is_c45 = dflex <= CONTACT_R
        c_dir = np.where(is_c45 & (er != 0))[0]
        c_pak = np.where(is_c45 & (er == 0))[0]
        c_all = np.where(is_c45)[0]
        k_cnt = min(len(c_dir), len(c_pak))
        eq_cnt_dir, eq_cnt_pak, eq_cnt_rnd = np.nan, np.nan, np.nan
        eq_cnt_dir_sup, eq_cnt_pak_sup = np.nan, np.nan
        if k_cnt >= 2:
            v_d, v_p, v_r, sd_l, sp_l = [], [], [], [], []
            for _ in range(N_REPS):
                rm_d = rng.choice(c_dir, size=k_cnt, replace=False)
                rm_p = rng.choice(c_pak, size=k_cnt, replace=False)
                rm_r = rng.choice(c_all, size=k_cnt, replace=False)
                for rm, vl in ((rm_d, v_d), (rm_p, v_p), (rm_r, v_r)):
                    km = np.ones(ne, dtype=bool); km[rm] = False
                    ds = float(s_full - score_keep(km))
                    vl.append(abs(ds))
                    if vl is v_d: sd_l.append(ds * sgn)
                    if vl is v_p: sp_l.append(ds * sgn)
            eq_cnt_dir, eq_cnt_pak, eq_cnt_rnd = float(np.mean(v_d)), float(np.mean(v_p)), float(np.mean(v_r))
            eq_cnt_dir_sup, eq_cnt_pak_sup = float(np.mean(sd_l)), float(np.mean(sp_l))

        # 3. EQUAL-CONTACT-COUNT: pi-pi (<4.2 A arom) vs H-bond (<3.3 A polar) vs random contact!
        both_z = np.concatenate([hz, hz])
        both_ar = np.concatenate([harom, harom])
        pol_h = np.isin(both_z, [7, 8, 9, 16])
        idx_hb = np.zeros(0, dtype=np.int64)
        if np.any(pol_h):
            dhp, _ = cKDTree(both_p[pol_h]).query(ep, k=1)
            idx_hb = np.where(np.isin(ez, [7, 8, 9, 16, 17]) & (dhp <= 3.3))[0]
        ar_h = both_ar > 0
        idx_pi = np.zeros(0, dtype=np.int64)
        if np.any(ar_h):
            dar, _ = cKDTree(both_p[ar_h]).query(ep, k=1)
            idx_pi = np.where((ea > 0) & (dar <= 4.2))[0]

        k_hbpi = min(len(idx_hb), len(idx_pi))
        eq_hb, eq_pi, eq_hbpi_rnd = np.nan, np.nan, np.nan
        if k_hbpi >= 2 and len(c_all) >= k_hbpi:
            vh, vp, vr = [], [], []
            for _ in range(N_REPS):
                rh = rng.choice(idx_hb, size=k_hbpi, replace=False)
                rp = rng.choice(idx_pi, size=k_hbpi, replace=False)
                rr = rng.choice(c_all, size=k_hbpi, replace=False)
                for rm, vl in ((rh, vh), (rp, vp), (rr, vr)):
                    km = np.ones(ne, dtype=bool); km[rm] = False
                    vl.append(abs(float(s_full - score_keep(km))))
            eq_hb, eq_pi, eq_hbpi_rnd = float(np.mean(vh)), float(np.mean(vp)), float(np.mean(vr))

        out_rows.append({
            "env_idx": e_i, "fam_id": f_i, "axis": axis, "true_label": true_lbl,
            "n_env6": ne, "n_dir": len(idx_dir), "n_pak": len(idx_pak), "k_atom": k_atom,
            "n_c45_dir": len(c_dir), "n_c45_pak": len(c_pak), "k_cnt": k_cnt,
            "n_hb": len(idx_hb), "n_pi": len(idx_pi), "k_hbpi": k_hbpi,
            "s_full": s_full, "s_joint_iso": s_joint_iso,
            "ds_dir_full": ds_dir_full, "ds_pak_full": ds_pak_full, "ds_joint": ds_joint,
            "additivity_ratio": abs(ds_dir_full + ds_pak_full) / max(abs(ds_joint), 1e-4),
            "non_additive_resid": abs(ds_joint - (ds_dir_full + ds_pak_full)),
            "eq_atom_dir": eq_atom_dir, "eq_atom_pak": eq_atom_pak, "eq_atom_rnd": eq_atom_rnd,
            "eq_atom_dir_sup": eq_atom_dir_sup, "eq_atom_pak_sup": eq_atom_pak_sup, "eq_atom_rnd_sup": eq_atom_rnd_sup,
            "eq_cnt_dir": eq_cnt_dir, "eq_cnt_pak": eq_cnt_pak, "eq_cnt_rnd": eq_cnt_rnd,
            "eq_cnt_dir_sup": eq_cnt_dir_sup, "eq_cnt_pak_sup": eq_cnt_pak_sup,
            "eq_hb": eq_hb, "eq_pi": eq_pi, "eq_hbpi_rnd": eq_hbpi_rnd,
        })
    return out_rows


def main():
    t0 = time.time()
    cs_dir = Path("/data/disorderGNN/phase3/crystalswitch_bench")
    df_env = pq.read_table(cs_dir / "cs_ordered_envs.parquet").to_pandas()
    sw = df_env[df_env["is_switching_fam"]].reset_index(drop=True)
    recs = sw[["env_idx", "fam_id", "axis", "true_label", "temp_K", "cs3a_strict_blind"]].to_dict(orient="records")
    import multiprocessing as mp
    n_gpus = 3
    chunks = [recs[i::n_gpus] for i in range(n_gpus)]
    print(f"[40_ablation_controls] Running equal-atom, equal-contact & joint ablations on {len(recs)} envs across {n_gpus} GPUs (spawn)...", flush=True)

    all_rows = []
    with ProcessPoolExecutor(max_workers=n_gpus, mp_context=mp.get_context("spawn")) as ex:
        for res in ex.map(_gpu_worker, [(gi, chunks[gi]) for gi in range(n_gpus)]):
            all_rows.extend(res)

    df_out = pd.DataFrame(all_rows).sort_values("env_idx").reset_index(drop=True)
    pq.write_table(pa.Table.from_pandas(df_out, preserve_index=False), cs_dir / "cs_ablation_controls.parquet")

    summary = {"note": "All sensitivities represent D3 model selectivity sensitivity |Delta S_AB| under atom deletion (OOD probe), NOT physical interaction energy.", "by_axis": {}}
    for axis in ["ALL", "solvate_swap", "counterion_swap", "cocrystal_swap", "metal_partner_swap"]:
        sub = df_out if axis == "ALL" else df_out[df_out["axis"] == axis]
        ea = sub.dropna(subset=["eq_atom_dir", "eq_atom_pak", "eq_atom_rnd"])
        ec = sub.dropna(subset=["eq_cnt_dir", "eq_cnt_pak", "eq_cnt_rnd"])
        eh = sub.dropna(subset=["eq_hb", "eq_pi", "eq_hbpi_rnd"])
        ax_d = {
            "n_total": len(sub),
            "mean_n_dir_atoms": round(float(sub["n_dir"].mean()), 1),
            "mean_n_pak_atoms": round(float(sub["n_pak"].mean()), 1),
            "uncontrolled_full_direct_share": round(float(np.mean(sub["ds_dir_full"].abs() / np.maximum(sub["ds_dir_full"].abs() + sub["ds_pak_full"].abs(), 1e-6))), 4),
            "equal_atom_control": {
                "n": len(ea),
                "mean_k_atoms": round(float(ea["k_atom"].mean()), 1) if len(ea) else 0,
                "dir_abs_dS": round(float(ea["eq_atom_dir"].mean()), 4) if len(ea) else None,
                "pak_abs_dS": round(float(ea["eq_atom_pak"].mean()), 4) if len(ea) else None,
                "rnd_abs_dS": round(float(ea["eq_atom_rnd"].mean()), 4) if len(ea) else None,
                "dir_share_equal_atoms": round(float(np.mean(ea["eq_atom_dir"] / np.maximum(ea["eq_atom_dir"] + ea["eq_atom_pak"], 1e-6))), 4) if len(ea) else None,
                "pak_share_equal_atoms": round(float(np.mean(ea["eq_atom_pak"] / np.maximum(ea["eq_atom_dir"] + ea["eq_atom_pak"], 1e-6))), 4) if len(ea) else None,
            },
            "equal_contact_4p5A_control": {
                "n": len(ec),
                "mean_k_contacts": round(float(ec["k_cnt"].mean()), 1) if len(ec) else 0,
                "dir_abs_dS": round(float(ec["eq_cnt_dir"].mean()), 4) if len(ec) else None,
                "pak_abs_dS": round(float(ec["eq_cnt_pak"].mean()), 4) if len(ec) else None,
                "rnd_abs_dS": round(float(ec["eq_cnt_rnd"].mean()), 4) if len(ec) else None,
                "dir_share_equal_contacts": round(float(np.mean(ec["eq_cnt_dir"] / np.maximum(ec["eq_cnt_dir"] + ec["eq_cnt_pak"], 1e-6))), 4) if len(ec) else None,
                "pak_share_equal_contacts": round(float(np.mean(ec["eq_cnt_pak"] / np.maximum(ec["eq_cnt_dir"] + ec["eq_cnt_pak"], 1e-6))), 4) if len(ec) else None,
            },
            "equal_contact_pipi_vs_hbond": {
                "n": len(eh),
                "mean_k_contacts": round(float(eh["k_hbpi"].mean()), 1) if len(eh) else 0,
                "hbond_abs_dS": round(float(eh["eq_hb"].mean()), 4) if len(eh) else None,
                "pipi_abs_dS": round(float(eh["eq_pi"].mean()), 4) if len(eh) else None,
                "random_contact_abs_dS": round(float(eh["eq_hbpi_rnd"].mean()), 4) if len(eh) else None,
                "ratio_pipi_over_hbond_equal_k": round(float(eh["eq_pi"].mean() / max(eh["eq_hb"].mean(), 1e-6)), 3) if len(eh) else None,
            },
            "joint_ablation_additivity": {
                "mean_abs_ds_dir": round(float(sub["ds_dir_full"].abs().mean()), 4),
                "mean_abs_ds_pak": round(float(sub["ds_pak_full"].abs().mean()), 4),
                "mean_abs_ds_joint": round(float(sub["ds_joint"].abs().mean()), 4),
                "mean_sum_indiv": round(float((sub["ds_dir_full"].abs() + sub["ds_pak_full"].abs()).mean()), 4),
                "mean_non_additive_resid": round(float(sub["non_additive_resid"].mean()), 4),
                "corr_sum_vs_joint": round(float(np.corrcoef(sub["ds_dir_full"] + sub["ds_pak_full"], sub["ds_joint"])[0, 1]), 4),
            },
        }
        summary["by_axis"][axis] = ax_d

    summary["elapsed_seconds"] = round(time.time() - t0, 2)
    with open(cs_dir / "cs_ablation_controls_report.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\n=== CONTACT ABLATION CONTROLS COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
