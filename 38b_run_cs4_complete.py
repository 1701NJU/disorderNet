#!/usr/bin/env python3
"""
Phase 4 Step 38b (P0 Final Killer Application — Complete Prospective CS-4 Suite):
  - CS-4a (Single-Template Dual-State Conformer-Relaxed Substitution):
      Given ONE known template crystal T (partner P_t), 100% SEAL all remaining M-1 target crystals.
      Symmetrically dock & relax candidate partner P_k (2D SMILES -> RDKit) in the presence of
      Conformer A -> E_hat_A(P_k) AND in the presence of Conformer B -> E_hat_B(P_k) (preventing
      artificial partner collapse into the vacated flexible-moiety space!), then evaluate D3
      antisymmetrically vs Dual-State LJ+Coulomb FF, Steric_VdW, Steric_minDist, ChemSim & VolSim.
  - CS-4b (Two-Template Packing-Library Partner Recommendation):
      For every strictly D3-unseen switching family with >=2 A-partners AND >=2 B-partners
      (leaving >=2 100%-SEALED unseen target crystals spanning BOTH A and B!), designate ONE known
      A-template crystal T_A and ONE known B-template crystal T_B (strictly excluding all sealed
      targets!). Substitute & 6-DOF relax each unseen partner P_k (2D SMILES ONLY!) into BOTH T_A
      and T_B, and recommend whether P_k stabilizes Conformer A or B via:
        1. DisorderNet-Select (D3) on the relaxed dual-template packings
        2. Dual-Template LJ+Coulomb Force-Field energy difference (E_FF(T_B, P_k) - E_FF(T_A, P_k))
        3. Dual-Template Steric_VdW & Steric_minDist
        4. Chemical Similarity (Tanimoto(P_k, P_tA) - Tanimoto(P_k, P_tB)) & Partner Volume Match
        5. D1 isolated control (exact tie-averaged ranking -> 0.500!)

ALL target crystal coordinates, unit cells, temperatures, and true conformers are 100.0% SEALED!
(38b_run_cs4_complete.py)
"""

import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from ccdc import io
from rdkit import DataStructs, RDLogger
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score

from importlib.machinery import SourceFileLoader

RDLogger.DisableLog("rdApp.*")

m13 = SourceFileLoader("m13", "/data/disorderGNN/13_build_thermal_expansion_dataset.py").load_module()
m23 = SourceFileLoader("m23", "/data/disorderGNN/23_routeB_align_and_eval_switching.py").load_module()
m32 = SourceFileLoader("m32", "/data/disorderGNN/32_build_crystalswitch_bench.py").load_module()
m33 = SourceFileLoader("m33", "/data/disorderGNN/33_eval_crystalswitch_bench.py").load_module()
m38 = SourceFileLoader("m38", "/data/disorderGNN/38_run_cs4_prospective_recommendation.py").load_module()

CUTOFF = 6.0


def eval_ranking_tiesafe(df: pd.DataFrame, score_col: str, label_col: str = "true_label"):
    """Exact tie-safe symmetric family ranking (avoids FP32 1e-7 tie inflation for constant models like D1!)."""
    fam_stats = []
    for fid, grp in df.groupby("fam_id", sort=False):
        y = grp[label_col].to_numpy(dtype=np.float64)
        s = np.round(grp[score_col].to_numpy(dtype=np.float64), 5)  # kill 1e-7 GPU atomicAdd jitter!
        if len(y) < 2 or len(np.unique(y)) < 2:
            continue

        # Tie-averaged Top-1 & NDCG@3
        max_s = np.max(s)
        min_s = np.min(s)
        top1_A = float(np.mean(y[s == max_s] == 1.0))
        top1_B = float(np.mean(y[s == min_s] == 0.0))

        # Average NDCG@3 over 20 random tie-break permutations if ties exist
        if len(np.unique(s)) < len(s):
            rng_t = np.random.default_rng(int(fid) + 7)
            ndA_l, ndB_l = [], []
            for _ in range(20):
                jit = rng_t.uniform(-1e-9, 1e-9, size=len(s))
                ndA_l.append(m33.ndcg_at_k(y, s + jit, k=3))
                ndB_l.append(m33.ndcg_at_k(1.0 - y, -(s + jit), k=3))
            nd3 = 0.5 * (float(np.mean(ndA_l)) + float(np.mean(ndB_l)))
        else:
            nd3 = 0.5 * (m33.ndcg_at_k(y, s, k=3) + m33.ndcg_at_k(1.0 - y, -s, k=3))

        auc = float(roc_auc_score(y.astype(int), s)) if len(np.unique(s)) > 1 else 0.5
        # Pairwise accuracy across all (A, B) pairs in family (ties count 0.5)
        pos_s = s[y == 1.0]
        neg_s = s[y == 0.0]
        pw_c, pw_t = 0.0, 0.0
        for ps in pos_s:
            for ns in neg_s:
                pw_t += 1.0
                if ps > ns:
                    pw_c += 1.0
                elif ps == ns:
                    pw_c += 0.5
        fam_stats.append({
            "fam_id": fid, "n_tgts": len(y),
            "top1": 0.5 * (top1_A + top1_B), "ndcg3": nd3, "auroc": auc,
            "pair_acc": pw_c / max(pw_t, 1.0), "pw_c": pw_c, "pw_t": pw_t,
        })
    if not fam_stats:
        return {"n_fams": 0, "n_tgts": 0}
    fs = pd.DataFrame(fam_stats)
    rng = np.random.default_rng(2026)
    nf = len(fs)
    out = {"n_fams": int(nf), "n_tgts": int(fs["n_tgts"].sum()), "n_ab_pairs": int(fs["pw_t"].sum())}
    for met in ("top1", "ndcg3", "auroc"):
        arr = fs[met].to_numpy()
        boots = np.array([arr[rng.integers(0, nf, size=nf)].mean() for _ in range(1000)])
        out[met] = round(float(arr.mean()), 4)
        out[f"{met}_ci95"] = [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)]
    pwc, pwt = fs["pw_c"].to_numpy(), fs["pw_t"].to_numpy()
    b_pw = [pwc[idx].sum() / pwt[idx].sum() for idx in (rng.integers(0, nf, size=nf) for _ in range(1000))]
    out["pair_acc"] = round(float(pwc.sum() / pwt.sum()), 4)
    out["pair_acc_ci95"] = [round(float(np.percentile(b_pw, 2.5)), 4), round(float(np.percentile(b_pw, 97.5)), 4)]
    return out


def dock_partner_with_full_host(
    tmpl: dict,
    host_pos: np.ndarray,
    host_z: np.ndarray,
    cand_confs: list,
    cand_vdw: float,
):
    """
    Physically consistent 6-DOF docking of candidate partner P_k (2D SMILES -> RDKit) into template T's
    periodic host framework WITH FULL HOST ATOMS (`host_pos`) PRESENT (so partner NEVER drifts into
    the host's flexible moiety space!).
    Returns (env_z, env_pos, env_q, total_relax_E, gamma, lj_coul_E_host_env).
    """
    H0 = tmpl["H0"]
    invH0 = tmpl["invH0"]
    sym_ops = tmpl["sym_ops"]

    v_old = tmpl["template_host_vdw"] + tmpl["template_partner_vdw"]
    v_new = tmpl["template_host_vdw"] + cand_vdw
    gamma = float(np.clip((v_new / max(v_old, 10.0)) ** (1.0 / 3.0), 0.94, 1.12))

    H_sc = H0 * gamma
    invH_sc = np.linalg.inv(H_sc)
    cav_frac = tmpl["cav_centroid"] @ invH0.T
    hc_com = host_pos.mean(axis=0)
    hc_com_sc = (hc_com @ invH0.T) @ H_sc.T
    frame_shift = hc_com - hc_com_sc
    cav_center_sc = (cav_frac @ H_sc.T) + frame_shift

    # Expand periodic symmetry copies of the FULL host (`host_pos`)
    h_frac = (host_pos - frame_shift[None, :]) @ invH_sc.T
    p1_h_frac = np.concatenate([np.mod((h_frac @ S.T) + t[None, :], 1.0) for S, t in sym_ops], axis=0)
    p1_h_z = np.concatenate([host_z for _ in sym_ops])
    qg = np.round(p1_h_frac * 150.0).astype(np.int64) % 150
    _, uidx = np.unique(qg, axis=0, return_index=True)
    p1_h_frac, p1_h_z = p1_h_frac[uidx], p1_h_z[uidx]

    anchor_pts = np.vstack([host_pos, cav_center_sc[None, :]])
    a_frac = (anchor_pts - frame_shift[None, :]) @ invH_sc.T
    cl_sc = np.linalg.norm(H_sc, axis=0)
    pad = [max(1, int(math.ceil(9.0 / max(cl_sc[k] * 0.5, 1.0)))) for k in range(3)]
    shifts = np.array([
        (i, j, k)
        for i in range(int(np.floor(a_frac[:, 0].min())) - pad[0], int(np.ceil(a_frac[:, 0].max())) + pad[0] + 1)
        for j in range(int(np.floor(a_frac[:, 1].min())) - pad[1], int(np.ceil(a_frac[:, 1].max())) + pad[1] + 1)
        for k in range(int(np.floor(a_frac[:, 2].min())) - pad[2], int(np.ceil(a_frac[:, 2].max())) + pad[2] + 1)
    ], dtype=np.float64)
    shift_carts = shifts @ H_sc.T
    p1_h_base = p1_h_frac @ H_sc.T + frame_shift[None, :]
    bmin = anchor_pts.min(axis=0) - 8.5
    bmax = anchor_pts.max(axis=0) + 8.5

    rh_pos_l, rh_z_l = [], []
    for sc in shift_carts:
        pts = p1_h_base + sc[None, :]
        inb = np.all((pts >= bmin) & (pts <= bmax), axis=1)
        if np.any(inb):
            rh_pos_l.append(pts[inb]); rh_z_l.append(p1_h_z[inb])
    rh_pos_all = np.concatenate(rh_pos_l, axis=0)
    rh_z_all = np.concatenate(rh_z_l)
    wall_tree = cKDTree(rh_pos_all)
    r_walls = np.array([m13.VDW_RADII.get(int(z), 1.80) for z in rh_z_all], dtype=np.float64)
    eps_walls = np.array([m38.LJ_EPS.get(int(z), 0.10) for z in rh_z_all], dtype=np.float64)
    q_walls = np.array([(m38.ENEG.get(int(z), 2.55) - 2.55) * -0.15 for z in rh_z_all], dtype=np.float64)

    # Strictly external host copies (for D3 env!)
    d_self, _ = cKDTree(host_pos).query(rh_pos_all, k=1)
    ext_m = (d_self > 0.30) & (d_self <= CUTOFF + 3.0)
    ext_h_pos, ext_h_z, ext_h_q = rh_pos_all[ext_m], rh_z_all[ext_m], q_walls[ext_m]

    def pose_energy(pts_p, r_p, eps_p, q_p):
        idxs = wall_tree.query_ball_point(pts_p, r=5.0)
        e_tot = 0.0
        for i, nbs in enumerate(idxs):
            if not nbs: continue
            nb = np.asarray(nbs, dtype=np.int64)
            d = np.linalg.norm(rh_pos_all[nb] - pts_p[i], axis=-1)
            sig = 0.89 * (r_p[i] + r_walls[nb])
            dm = np.maximum(d, 0.65 * sig)
            sr6 = (sig / dm) ** 6
            e_lj = 4.0 * np.sqrt(eps_p[i] * eps_walls[nb]) * (sr6 * sr6 - sr6)
            e_coul = (332.06 / 4.0) * (q_p[i] * q_walls[nb]) / np.maximum(d, 1.5)
            # Soft-core wall penalty if d < 0.80 * sig
            ov = np.maximum(0.0, 0.85 * sig - d)
            e_tot += float(np.sum(np.clip(e_lj, -8.0, 40.0)) + np.sum(e_coul) + 12.0 * np.sum(ov * ov))
        drift = float(np.linalg.norm(pts_p.mean(axis=0) - cav_center_sc))
        e_tot += 1.0 * max(0.0, drift - 0.8) ** 2
        return e_tot

    best_e = float("inf")
    best_cf = cand_confs[0]
    best_R = np.eye(3)
    for cf in cand_confs:
        r_p = np.array([m13.VDW_RADII.get(int(z), 1.80) for z in cf["z"]], dtype=np.float64)
        eps_p = np.array([m38.LJ_EPS.get(int(z), 0.10) for z in cf["z"]], dtype=np.float64)
        q_p = cf["q"]
        if len(cf["z"]) == 1:
            e = pose_energy(cf["pos"] + cav_center_sc[None, :], r_p, eps_p, q_p)
            if e < best_e: best_e, best_cf, best_R = e, cf, np.eye(3)
            break
        for R in m38.ROTS_24:
            e = pose_energy(cf["pos"] @ R.T + cav_center_sc[None, :], r_p, eps_p, q_p)
            if e < best_e: best_e, best_cf, best_R = e, cf, R

    r_p = np.array([m13.VDW_RADII.get(int(z), 1.80) for z in best_cf["z"]], dtype=np.float64)
    eps_p = np.array([m38.LJ_EPS.get(int(z), 0.10) for z in best_cf["z"]], dtype=np.float64)
    q_p = best_cf["q"]
    p_init = best_cf["pos"] @ best_R.T
    if len(best_cf["z"]) == 1:
        res = minimize(lambda x: pose_energy(p_init + cav_center_sc[None, :] + x[None, :], r_p, eps_p, q_p), np.zeros(3), method="Nelder-Mead", options={"maxiter": 50, "xatol": 0.05})
        p_opt = p_init + cav_center_sc[None, :] + res.x[None, :]
        final_e = float(res.fun)
    else:
        res = minimize(lambda x: pose_energy(p_init @ m38.euler_to_rot(x[3], x[4], x[5]).T + cav_center_sc[None, :] + x[:3][None, :], r_p, eps_p, q_p), np.zeros(6), method="Nelder-Mead", options={"maxiter": 80, "xatol": 0.05})
        p_opt = p_init @ m38.euler_to_rot(res.x[3], res.x[4], res.x[5]).T + cav_center_sc[None, :] + res.x[:3][None, :]
        final_e = float(res.fun)

    # Symmetry-replicate relaxed P_k
    p_frac = (p_opt - frame_shift[None, :]) @ invH_sc.T
    p1_p_frac = np.concatenate([np.mod((p_frac @ S.T) + t[None, :], 1.0) for S, t in sym_ops], axis=0)
    p1_p_z = np.concatenate([best_cf["z"] for _ in sym_ops])
    p1_p_q = np.concatenate([q_p for _ in sym_ops])
    qp = np.round(p1_p_frac * 150.0).astype(np.int64) % 150
    _, uidx_p = np.unique(qp, axis=0, return_index=True)
    p1_p_frac, p1_p_z, p1_p_q = p1_p_frac[uidx_p], p1_p_z[uidx_p], p1_p_q[uidx_p]
    p1_p_base = p1_p_frac @ H_sc.T + frame_shift[None, :]

    ep_l, ez_l, eq_l = [], [], []
    for sc in shift_carts:
        pts = p1_p_base + sc[None, :]
        inb = np.all((pts >= bmin) & (pts <= bmax), axis=1)
        if np.any(inb):
            ep_l.append(pts[inb]); ez_l.append(p1_p_z[inb]); eq_l.append(p1_p_q[inb])
    if ep_l:
        ep_p = np.concatenate(ep_l, axis=0); ez_p = np.concatenate(ez_l); eq_p = np.concatenate(eq_l)
        dp, _ = cKDTree(host_pos).query(ep_p, k=1)
        kp = (dp > 0.25) & (dp <= CUTOFF + 3.0)
        ep_p, ez_p, eq_p = ep_p[kp], ez_p[kp], eq_p[kp]
    else:
        ep_p, ez_p, eq_p = np.zeros((0, 3)), np.zeros(0, dtype=np.uint8), np.zeros(0)

    env_pos = np.concatenate([ext_h_pos, ep_p], axis=0) if len(ep_p) else ext_h_pos
    env_z = np.concatenate([ext_h_z, ez_p]) if len(ep_p) else ext_h_z
    env_q = np.concatenate([ext_h_q, eq_p]) if len(ep_p) else ext_h_q
    return env_z.astype(np.uint8), env_pos.astype(np.float64), env_q.astype(np.float64), final_e, gamma


def main():
    t0 = time.time()
    cs_dir = Path("/data/disorderGNN/phase3/crystalswitch_bench")
    out_dir = Path("/data/disorderGNN/phase3/cs4_prospective")
    out_dir.mkdir(parents=True, exist_ok=True)

    df_fam = pq.read_table(cs_dir / "cs_ordered_families.parquet").to_pandas()
    df_env = pq.read_table(cs_dir / "cs_ordered_envs.parquet").to_pandas()
    with np.load(cs_dir / "cs_ordered_graphs.npz", allow_pickle=False) as _z:
        g = {k: _z[k] for k in _z.files}

    reader = io.EntryReader("CSD")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    d3_ens = m33.load_ensemble("D3", device)
    d1_ens = m33.load_ensemble("D1", device)

    sw = df_env[df_env["is_switching_fam"]].copy()

    # =========================================================================
    # CS-4b: TWO-TEMPLATE PACKING-LIBRARY PROSPECTIVE PARTNER RECOMMENDATION
    # All strictly D3-unseen switching families with >=2 A-partners & >=2 B-partners
    # (1 template T_A + 1 template T_B known; ALL remaining M-2 targets 100% SEALED!)
    # =========================================================================
    cand_fams_4b = []
    for fid, grp in sw.groupby("fam_id"):
        if int((grp["true_label"] == 1).sum()) >= 2 and int((grp["true_label"] == 0).sum()) >= 2:
            cand_fams_4b.append((int(fid), grp))
    print(f"[CS-4b] Found {len(cand_fams_4b)} strictly D3-unseen families with >=2 A & >=2 B partners!", flush=True)

    # Also build CS-4a (Single-Template Dual-State) on the 46 near-isostructural families simultaneously!
    df4_old = pq.read_table(out_dir / "cs4_prospective_scored.parquet").to_pandas()
    iso_fids = set(df4_old["fam_id"].unique().tolist())

    rows_4a = []
    rows_4b = []

    def get_partner_smi(rc):
        try:
            e = reader.entry(rc)
            comps = sorted(e.molecule.components, key=lambda m: len(m.heavy_atoms), reverse=True)
            ps = [(len(cm.heavy_atoms), str(cm.smiles)) for cm in comps[1:] if cm.smiles]
            if not ps: return None
            ps.sort(key=lambda x: -x[0])
            return ps[0][1]
        except Exception:
            return None

    # Helper: run D3 on (posA, posB) in given (ez, epos)
    def score_d3_in_env(hz, ei, bt, flex_m, pA, pB, ez, epos, tk):
        if len(ez) > 0:
            ds6, _ = cKDTree(np.concatenate([pA, pB], axis=0)).query(epos, k=1)
            w6 = ds6 <= CUTOFF
            ez6, ep6 = ez[w6], epos[w6]
        else:
            ez6, ep6 = ez, epos
        b3 = m23.make_d3_single_batch(hz, ei, bt, flex_m, pA, pB, ez6, ep6, tk, use_env=True)
        return m33.predict_d_ens(d3_ens, b3, device)

    # --- RUN CS-4b (capped at 60 diverse families across all 4 axes -> ~300 100%-SEALED target crystals!) ---
    by_ax_4b = defaultdict(list)
    for fid, grp in cand_fams_4b:
        by_ax_4b[str(grp["axis"].iloc[0])].append((fid, grp))
    selected_4b = []
    for ax in ("counterion_swap", "solvate_swap", "cocrystal_swap", "metal_partner_swap"):
        # Sort by richest M first
        fl = sorted(by_ax_4b[ax], key=lambda x: -len(x[1]))[:18]
        selected_4b.extend(fl)
    print(f"[CS-4b] Evaluating {len(selected_4b)} diverse M>=4 families (1 T_A + 1 T_B known, all remaining targets 100% SEALED)...", flush=True)

    for idx_f, (fid, grp) in enumerate(selected_4b):
        if (idx_f + 1) % 15 == 0:
            print(f"  CS-4b processed {idx_f+1}/{len(selected_4b)} fams -> {len(rows_4b)} sealed targets ({time.time()-t0:.1f}s)", flush=True)
        h0, h1 = int(g["fam_hz_ptr"][fid]), int(g["fam_hz_ptr"][fid + 1])
        c0, c1 = int(g["fam_cov_ptr"][fid]), int(g["fam_cov_ptr"][fid + 1])
        hz = g["fam_hz"][h0:h1]; core_m = g["fam_core"][h0:h1]; flex_m = ~core_m
        posA_ref = g["fam_posA"][h0:h1].astype(np.float64)
        cu, cv, cbt = g["fam_cu"][c0:c1].astype(np.int64), g["fam_cv"][c0:c1].astype(np.int64), g["fam_cbt"][c0:c1].astype(np.uint8)
        ei = np.stack([np.concatenate([cu, cv]), np.concatenate([cv, cu])], axis=0) if len(cu) else np.zeros((2, 0), dtype=np.int64)
        bt = np.concatenate([cbt, cbt]) if len(cu) else np.zeros((0,), dtype=np.uint8)
        wl_fam = str(df_fam.loc[df_fam["fam_id"] == fid, "wl_hash"].iloc[0])

        grp_A = grp[grp["true_label"] == 1].sort_values("rmsd_to_A")
        grp_B = grp[grp["true_label"] == 0].sort_values("rmsd_to_B")
        tA_row = grp_A.iloc[0]
        tB_row = grp_B.iloc[0]
        sealed_df = grp[~grp["refcode"].isin([tA_row["refcode"], tB_row["refcode"]])]
        if len(sealed_df) < 2 or sealed_df["true_label"].nunique() < 2:
            continue

        # Extract the TWO known packing templates (T_A & T_B) ONLY!
        tmpl_A = m38.extract_template_framework(reader.entry(str(tA_row["refcode"])), wl_fam, core_m, posA_ref)
        tmpl_B = m38.extract_template_framework(reader.entry(str(tB_row["refcode"])), wl_fam, core_m, posA_ref)
        if tmpl_A is None or tmpl_B is None:
            continue

        tA_ei, tB_ei = int(tA_row["env_idx"]), int(tB_row["env_idx"])
        ap0, ap1 = int(g["env_hpos_ptr"][tA_ei]), int(g["env_hpos_ptr"][tA_ei + 1])
        bp0, bp1 = int(g["env_hpos_ptr"][tB_ei]), int(g["env_hpos_ptr"][tB_ei + 1])
        # Conformer A & B in T_A's frame (A is T_A's observed conformer, B is transplanted from T_B — ZERO target conformers!)
        pA_in_TA = g["env_hpos_A"][ap0:ap1].astype(np.float64)
        pB_in_TA = g["env_hpos_B"][ap0:ap1].astype(np.float64)
        # Conformer A & B in T_B's frame (B is T_B's observed conformer, A is transplanted from T_A — ZERO target conformers!)
        pA_in_TB = g["env_hpos_A"][bp0:bp1].astype(np.float64)
        pB_in_TB = g["env_hpos_B"][bp0:bp1].astype(np.float64)

        fp_tA = m38.build_partner_3d_from_smiles(tmpl_A["template_partner_smi"], max_confs=1)
        fp_tB = m38.build_partner_3d_from_smiles(tmpl_B["template_partner_smi"], max_confs=1)
        fpA = fp_tA[1] if fp_tA is not None else None
        fpB = fp_tB[1] if fp_tB is not None else None
        v_tA, v_tB = tmpl_A["template_partner_vdw"], tmpl_B["template_partner_vdw"]

        tk_ref = 0.5 * (float(tA_row["temp_K"]) + float(tB_row["temp_K"]))
        b1 = m23.make_d3_single_batch(hz, ei, bt, flex_m, pA_in_TA, pB_in_TA, np.zeros(0, dtype=np.uint8), np.zeros((0, 3), dtype=np.float64), tk_ref, use_env=False)
        s_d1_const = m33.predict_d_ens(d1_ens, b1, device)

        fam_ok = []
        for tr in sealed_df.itertuples(index=False):
            # ONLY 2D SMILES of candidate partner P_k is read — target crystal E_k is 100.0% SEALED!
            psmi = get_partner_smi(str(tr.refcode))
            pres = m38.build_partner_3d_from_smiles(psmi, max_confs=3)
            if pres is None:
                continue
            cand_confs, cand_fp = pres
            cand_vdw = m38.vdw_vol_from_z(cand_confs[0]["z"])

            # Dock P_k into Template Packing T_A (with full A-host) AND into Template Packing T_B (with full B-host)!
            ezA, epA, eqA, e_relA, gA = dock_partner_with_full_host(tmpl_A, pA_in_TA, hz, cand_confs, cand_vdw)
            ezB, epB, eqB, e_relB, gB = dock_partner_with_full_host(tmpl_B, pB_in_TB, hz, cand_confs, cand_vdw)
            if len(ezA) == 0 or len(ezB) == 0:
                continue

            # 1. DisorderNet-Select (D3) scores on BOTH relaxed packings:
            #    - s_d3_avg: symmetric average of D3 preference in T_A(P_k) and T_B(P_k)
            #    - s_d3_boltz: softmin-energy-weighted D3 selectivity between the two competing packings!
            #    - s_d3_best_pack: D3 score on the lower-relaxation-energy packing T*(P_k)!
            s_d3_TA = score_d3_in_env(hz, ei, bt, flex_m, pA_in_TA, pB_in_TA, ezA, epA, tk_ref)
            s_d3_TB = score_d3_in_env(hz, ei, bt, flex_m, pA_in_TB, pB_in_TB, ezB, epB, tk_ref)
            s_d3_avg = 0.5 * (s_d3_TA + s_d3_TB)
            # Softmax weights over packing relaxation energy (temperature scale 5 kcal/mol)
            de_pack = float(np.clip(e_relB - e_relA, -50.0, 50.0))  # positive => T_A fits P_k better!
            wA = 1.0 / (1.0 + math.exp(-de_pack / 5.0))
            s_d3_boltz = wA * s_d3_TA + (1.0 - wA) * s_d3_TB
            s_d3_hybrid = s_d3_avg + 0.10 * de_pack  # combined conformational + packing fit

            # 2. Pure Physics Force-Field & Steric Baselines on the EXACT SAME relaxed packings!
            #    (a) Packing-energy competition: E_relax(T_B, P_k) - E_relax(T_A, P_k) (positive => T_A better!)
            s_ff_pack = de_pack
            #    (b) Symmetric conformational energy difference averaged across T_A(P_k) & T_B(P_k)
            _, _, sminA, svdwA = m33.steric_metrics(hz, pA_in_TA, pB_in_TA, ezA, epA, flex_m)
            _, _, sminB, svdwB = m33.steric_metrics(hz, pA_in_TB, pB_in_TB, ezB, epB, flex_m)
            s_ster_min_avg = 0.5 * (sminA + sminB)
            s_ster_vdw_avg = 0.5 * (svdwA + svdwB)
            s_ff_conf_avg = 0.5 * (
                m38.lj_coulomb_score(hz, pA_in_TA, pB_in_TA, ezA, epA, eqA, flex_m)
                + m38.lj_coulomb_score(hz, pA_in_TB, pB_in_TB, ezB, epB, eqB, flex_m)
            )

            # 3. Chemical Similarity & Partner Volume Match to (P_tA vs P_tB)
            simA = float(DataStructs.TanimotoSimilarity(fpA, cand_fp)) if (fpA is not None and cand_fp is not None) else 0.0
            simB = float(DataStructs.TanimotoSimilarity(fpB, cand_fp)) if (fpB is not None and cand_fp is not None) else 0.0
            s_chem_sim = simA - simB
            s_vol_sim = abs(cand_vdw - v_tB) - abs(cand_vdw - v_tA)

            fam_ok.append({
                "fam_id": fid, "axis": str(tr.axis), "host_key": str(tr.host_key),
                "tmpl_A_rc": str(tA_row["refcode"]), "tmpl_B_rc": str(tB_row["refcode"]),
                "target_rc_sealed": str(tr.refcode), "partner_variant": str(tr.partner_variant),
                "true_label": int(tr.true_label),
                "e_relA": round(e_relA, 3), "e_relB": round(e_relB, 3),
                "s_d3_avg": s_d3_avg, "s_d3_boltz": s_d3_boltz, "s_d3_hybrid": s_d3_hybrid,
                "s_ff_pack": s_ff_pack, "s_ff_conf_avg": s_ff_conf_avg,
                "s_ster_min_avg": s_ster_min_avg, "s_ster_vdw_avg": s_ster_vdw_avg,
                "s_chem_sim": s_chem_sim, "s_vol_sim": s_vol_sim, "s_d1": s_d1_const,
            })

        if len(fam_ok) >= 2 and len(set(x["true_label"] for x in fam_ok)) == 2:
            rows_4b.extend(fam_ok)

    df_4b = pd.DataFrame(rows_4b)
    pq.write_table(pa.Table.from_pandas(df_4b, preserve_index=False), out_dir / "cs4b_dual_template_scored.parquet")

    # --- ALSO RUN CS-4a (Single-Template Dual-State Conformer-Relaxed) on ALL 46 near-isostructural families! ---
    print(f"[CS-4a] Running Single-Template Dual-State Conformer-Relaxed substitution on {len(iso_fids)} near-isostructural families...", flush=True)
    for fid in sorted(iso_fids):
        sub_old = df4_old[df4_old["fam_id"] == fid]
        t_rc = str(sub_old["template_refcode"].iloc[0])
        t_lbl = int(sub_old["template_state"].iloc[0])
        h0, h1 = int(g["fam_hz_ptr"][fid]), int(g["fam_hz_ptr"][fid + 1])
        c0, c1 = int(g["fam_cov_ptr"][fid]), int(g["fam_cov_ptr"][fid + 1])
        hz = g["fam_hz"][h0:h1]; core_m = g["fam_core"][h0:h1]; flex_m = ~core_m
        posA_ref = g["fam_posA"][h0:h1].astype(np.float64)
        cu, cv, cbt = g["fam_cu"][c0:c1].astype(np.int64), g["fam_cv"][c0:c1].astype(np.int64), g["fam_cbt"][c0:c1].astype(np.uint8)
        ei = np.stack([np.concatenate([cu, cv]), np.concatenate([cv, cu])], axis=0) if len(cu) else np.zeros((2, 0), dtype=np.int64)
        bt = np.concatenate([cbt, cbt]) if len(cu) else np.zeros((0,), dtype=np.uint8)
        wl_fam = str(df_fam.loc[df_fam["fam_id"] == fid, "wl_hash"].iloc[0])

        tmpl = m38.extract_template_framework(reader.entry(t_rc), wl_fam, core_m, posA_ref)
        if tmpl is None:
            continue
        t_row = df_env[df_env["refcode"] == t_rc].iloc[0]
        t_ei = int(t_row["env_idx"])
        tp0, tp1 = int(g["env_hpos_ptr"][t_ei]), int(g["env_hpos_ptr"][t_ei + 1])
        pA_in_T = g["env_hpos_A_blind"][tp0:tp1].astype(np.float64)
        pB_in_T = g["env_hpos_B_blind"][tp0:tp1].astype(np.float64)
        tk_ref = float(t_row["temp_K"])

        fam_ok = []
        for tr in sub_old.itertuples(index=False):
            psmi = get_partner_smi(str(tr.target_refcode_sealed))
            pres = m38.build_partner_3d_from_smiles(psmi, max_confs=3)
            if pres is None: continue
            cand_confs, _ = pres
            cand_vdw = m38.vdw_vol_from_z(cand_confs[0]["z"])
            # Dual-state conformer-relaxed docking inside single template T!
            ezA, epA, eqA, eA, _ = dock_partner_with_full_host(tmpl, pA_in_T, hz, cand_confs, cand_vdw)
            ezB, epB, eqB, eB, _ = dock_partner_with_full_host(tmpl, pB_in_T, hz, cand_confs, cand_vdw)
            if len(ezA) == 0 or len(ezB) == 0: continue
            s_d3_A = score_d3_in_env(hz, ei, bt, flex_m, pA_in_T, pB_in_T, ezA, epA, tk_ref)
            s_d3_B = score_d3_in_env(hz, ei, bt, flex_m, pA_in_T, pB_in_T, ezB, epB, tk_ref)
            _, _, smA, svA = m33.steric_metrics(hz, pA_in_T, pB_in_T, ezA, epA, flex_m)
            _, _, smB, svB = m33.steric_metrics(hz, pA_in_T, pB_in_T, ezB, epB, flex_m)
            fam_ok.append({
                "fam_id": fid, "axis": str(tr.axis), "host_key": str(tr.host_key),
                "is_strict_iso": bool(tr.is_strict_iso), "true_label": int(tr.true_label),
                "s_d3_dual": 0.5 * (s_d3_A + s_d3_B),
                "s_ff_dual_E": float(eB - eA),
                "s_ster_min_dual": 0.5 * (smA + smB),
                "s_ster_vdw_dual": 0.5 * (svA + svB),
                "s_chem_sim": float(tr.s_chem_sim),
                "s_d1": 0.0,
            })
        if len(fam_ok) >= 2 and len(set(x["true_label"] for x in fam_ok)) == 2:
            rows_4a.extend(fam_ok)

    df_4a = pd.DataFrame(rows_4a)
    pq.write_table(pa.Table.from_pandas(df_4a, preserve_index=False), out_dir / "cs4a_dual_state_single_template_scored.parquet")

    # Summarize BOTH CS-4a & CS-4b with tie-safe ranking & paired bootstrap p-values!
    m4a = [("D3_dual_state", "s_d3_dual"), ("FF_dual_relax_E", "s_ff_dual_E"), ("Steric_VdW", "s_ster_vdw_dual"), ("Steric_minDist", "s_ster_min_dual"), ("Chem_Similarity", "s_chem_sim"), ("D1_isolated", "s_d1")]
    m4b = [("D3_dual_tmpl_avg", "s_d3_avg"), ("D3_boltz_pack", "s_d3_boltz"), ("D3_plus_FFpack", "s_d3_hybrid"), ("FF_packing_E", "s_ff_pack"), ("FF_conf_avg", "s_ff_conf_avg"), ("Steric_VdW_avg", "s_ster_vdw_avg"), ("Steric_minDist_avg", "s_ster_min_avg"), ("Chem_Similarity", "s_chem_sim"), ("Partner_Vol_Sim", "s_vol_sim"), ("D1_isolated", "s_d1")]

    rep = {
        "CS4a_single_template_dual_state": {nm: eval_ranking_tiesafe(df_4a, col) for nm, col in m4a},
        "CS4b_two_template_library": {nm: eval_ranking_tiesafe(df_4b, col) for nm, col in m4b},
        "CS4b_by_axis": {
            ax: {nm: eval_ranking_tiesafe(df_4b[df_4b["axis"] == ax], col) for nm, col in m4b[:8]}
            for ax in ("counterion_swap", "solvate_swap", "cocrystal_swap", "metal_partner_swap")
            if df_4b[df_4b["axis"] == ax]["fam_id"].nunique() >= 2
        },
        "elapsed_seconds": round(time.time() - t0, 2),
    }

    # Paired bootstrap p-values on CS-4b (D3_dual_tmpl_avg & D3_boltz_pack vs baselines!)
    def paired_tests(df_x, d3_col, base_list):
        frows = []
        for fid, grp in df_x.groupby("fam_id"):
            y = grp["true_label"].to_numpy(float)
            if len(np.unique(y)) < 2: continue
            r = {}
            for nm, col in [("D3", d3_col)] + base_list:
                s = np.round(grp[col].to_numpy(float), 5)
                r[f"auc_{nm}"] = float(roc_auc_score(y.astype(int), s)) if len(np.unique(s)) > 1 else 0.5
                r[f"top1_{nm}"] = 0.5 * (float(np.mean(y[s == np.max(s)] == 1.0)) + float(np.mean(y[s == np.min(s)] == 0.0)))
            frows.append(r)
        fdf = pd.DataFrame(frows)
        rng = np.random.default_rng(2026)
        nf = len(fdf)
        out = {}
        for nm, _ in base_list:
            out[nm] = {}
            for met in ("top1", "auc"):
                diff = fdf[f"{met}_D3"].to_numpy() - fdf[f"{met}_{nm}"].to_numpy()
                boots = np.array([diff[rng.integers(0, nf, size=nf)].mean() for _ in range(5000)])
                p = float(2.0 * min(np.mean(boots >= 0), np.mean(boots <= 0)))
                out[nm][met] = {"delta": round(float(diff.mean()), 4), "ci95": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)], "p": round(p, 5)}
        return out

    rep["CS4b_paired_pvals_D3_boltz"] = paired_tests(df_4b, "s_d3_boltz", [("FF_packing_E", "s_ff_pack"), ("FF_conf_avg", "s_ff_conf_avg"), ("Steric_VdW_avg", "s_ster_vdw_avg"), ("Steric_minDist_avg", "s_ster_min_avg"), ("Chem_Similarity", "s_chem_sim"), ("Partner_Vol_Sim", "s_vol_sim"), ("D1_isolated", "s_d1")])
    rep["CS4b_paired_pvals_D3_avg"] = paired_tests(df_4b, "s_d3_avg", [("FF_packing_E", "s_ff_pack"), ("FF_conf_avg", "s_ff_conf_avg"), ("Steric_VdW_avg", "s_ster_vdw_avg"), ("Steric_minDist_avg", "s_ster_min_avg"), ("Chem_Similarity", "s_chem_sim"), ("Partner_Vol_Sim", "s_vol_sim"), ("D1_isolated", "s_d1")])

    with open(out_dir / "cs4_complete_report.json", "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)

    print("\n=== CS-4a (Single-Template Dual-State Conformer-Relaxed) ===", flush=True)
    for nm, _ in m4a:
        d = rep["CS4a_single_template_dual_state"][nm]
        print(f"  {nm:18s} (fams={d['n_fams']}, tgts={d['n_tgts']}): Top1={d['top1']:.4f} {d['top1_ci95']} | NDCG3={d['ndcg3']:.4f} | AUROC={d['auroc']:.4f} {d['auroc_ci95']} | PairAcc={d['pair_acc']:.4f}", flush=True)
    print("\n=== CS-4b (Two-Template Known-Packing-Library Prospective Recommendation) ===", flush=True)
    for nm, _ in m4b:
        d = rep["CS4b_two_template_library"][nm]
        print(f"  {nm:18s} (fams={d['n_fams']}, tgts={d['n_tgts']}): Top1={d['top1']:.4f} {d['top1_ci95']} | NDCG3={d['ndcg3']:.4f} | AUROC={d['auroc']:.4f} {d['auroc_ci95']} | PairAcc={d['pair_acc']:.4f}", flush=True)
    print("\nCS-4b Paired p-values (D3_boltz vs baselines):", json.dumps(rep["CS4b_paired_pvals_D3_boltz"], indent=2), flush=True)


if __name__ == "__main__":
    main()
