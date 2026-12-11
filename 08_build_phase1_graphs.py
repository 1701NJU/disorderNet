#!/usr/bin/env python3
"""
Phase 1 Periodic 3-Edge-Type Crystal Graph & B2 Physical Descriptor Builder
(08_build_phase1_graphs.py)

Builds the unified, zero-leakage periodic crystal representation for ALL samples in:
  - `phase1/phase1_core_index.parquet`    (74,567 qualified single-asm 2-state dedup core)
  - `phase1/phase1_vt_eval_index.parquet` (2,347 unbiased VT eval determinations)

Critical Physical & Anti-Leakage Guarantees:
  1. Consistent external reference environment E shared identically by conformer A & B:
     - Built ONLY from ordered heavy atoms (`asu_is_disordered == False`, Z > 1) of
       surrounding periodic crystal images (symmetry-expanded & deduplicated).
     - Excludes ALL atoms belonging to the target molecule itself (< 0.25 A from either
       conformer A or B), so mutually exclusive conformer atoms NEVER appear as neighbors.
     - Excludes ALL disordered atoms on neighboring symmetry-equivalent molecules so no
       unverified micro-correlation or occupancy-label leakage enters the input graph.
     - Selects external atoms within `cutoff = 6.0 A` of the target molecule in EITHER
       conformer A OR conformer B (strictly symmetric under A <-> B swap!).
  2. Three explicit edge types per conformer:
     - Type 0: Covalent edges (shared aligned topology, with bond order 1..7)
     - Type 1: Intramolecular non-bonded spatial edges (<= 6.0 A, u < v)
     - Type 2: Intermolecular periodic edges between target and E (<= 6.0 A, (target_u, env_e))
  3. Simultaneous extraction of 34 physics-informed single-conformer geometric & crystal-packing
     descriptors for the antisymmetric XGBoost baseline (B2).

Outputs in `/data/disorderGNN/phase1/graph_cache/`:
  - `phase1_graphs.npz`              (single contiguous CSR archive, ~1.0 GB, loads in ~2s into RAM)
  - `phase1_graph_index.parquet`     (row-aligned index mapping every core & VT sample to graph_idx)
  - `phase1_b2_features.parquet`     (single-conformer descriptors phi_0, phi_1 for B2 XGBoost)
  - `phase1_graph_build_summary.json`
"""

import argparse
import json
import math
import time
from collections import deque
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

CUTOFF = 6.0

# Bondi / Alvarez van der Waals radii (Angstrom) for Z=1..96
VDW_RAD = {
    1: 1.20, 2: 1.40, 3: 1.82, 4: 1.53, 5: 1.92, 6: 1.70, 7: 1.55, 8: 1.52, 9: 1.47, 10: 1.54,
    11: 2.27, 12: 1.73, 13: 1.84, 14: 2.10, 15: 1.80, 16: 1.80, 17: 1.75, 18: 1.88,
    19: 2.75, 20: 2.31, 21: 2.11, 22: 2.00, 23: 2.00, 24: 2.00, 25: 2.00, 26: 2.00, 27: 2.00,
    28: 1.63, 29: 1.40, 30: 1.39, 31: 1.87, 32: 2.11, 33: 1.85, 34: 1.90, 35: 1.85, 36: 2.02,
    37: 3.03, 38: 2.49, 39: 2.32, 40: 2.23, 41: 2.18, 42: 2.17, 43: 2.16, 44: 2.13, 45: 2.10,
    46: 1.63, 47: 1.72, 48: 1.58, 49: 1.93, 50: 2.17, 51: 2.06, 52: 2.06, 53: 1.98, 54: 2.16,
    55: 3.43, 56: 2.68, 57: 2.43, 58: 2.42, 59: 2.40, 60: 2.39, 62: 2.36, 63: 2.35, 64: 2.34,
    65: 2.33, 66: 2.31, 67: 2.30, 68: 2.29, 69: 2.27, 70: 2.26, 71: 2.24, 72: 2.23, 73: 2.22,
    74: 2.18, 75: 2.16, 76: 2.16, 77: 2.13, 78: 1.75, 79: 1.66, 80: 1.55, 81: 1.96, 82: 2.02,
    83: 2.07, 90: 2.45, 92: 1.86,
}

COV_RAD = {
    1: 0.31, 5: 0.84, 6: 0.76, 7: 0.71, 8: 0.66, 9: 0.57, 11: 1.66, 12: 1.41, 13: 1.21, 14: 1.11,
    15: 1.07, 16: 1.05, 17: 1.02, 19: 2.03, 20: 1.76, 21: 1.70, 22: 1.60, 23: 1.53, 24: 1.39,
    25: 1.50, 26: 1.42, 27: 1.38, 28: 1.24, 29: 1.32, 30: 1.22, 31: 1.22, 32: 1.20, 33: 1.19,
    34: 1.20, 35: 1.20, 37: 2.20, 38: 1.95, 39: 1.90, 40: 1.75, 41: 1.64, 42: 1.54, 44: 1.46,
    45: 1.42, 46: 1.39, 47: 1.45, 48: 1.44, 49: 1.42, 50: 1.39, 51: 1.39, 52: 1.38, 53: 1.39,
    55: 2.44, 56: 2.15, 57: 2.07, 58: 2.04, 59: 2.03, 60: 2.01, 62: 1.98, 63: 1.98, 64: 1.96,
    65: 1.94, 66: 1.92, 67: 1.92, 68: 1.89, 69: 1.90, 70: 1.87, 71: 1.87, 72: 1.75, 73: 1.70,
    74: 1.62, 75: 1.51, 76: 1.44, 77: 1.41, 78: 1.36, 79: 1.36, 80: 1.32, 81: 1.45, 82: 1.46,
    83: 1.48, 90: 2.06, 92: 1.96,
}

VDW_LUT = np.full(120, 2.00, dtype=np.float32)
for _z, _r in VDW_RAD.items():
    VDW_LUT[_z] = _r

COV_LUT = np.full(120, 1.50, dtype=np.float32)
for _z, _r in COV_RAD.items():
    COV_LUT[_z] = _r

POLAR_Z = {7, 8, 9, 16}
HALOGEN_Z = {9, 17, 35, 53}

B2_SINGLE_FEAT_NAMES = [
    "inter_min_dist",
    "inter_min_vdw_ratio",
    "inter_p05_vdw_ratio",
    "inter_top5_vdw_ratio",
    "inter_clash_085",
    "inter_clash_095",
    "inter_clash_105",
    "inter_clash_115",
    "inter_lj_rep",
    "inter_lj_att",
    "inter_lj_net",
    "inter_cn_35",
    "inter_cn_40",
    "inter_cn_45",
    "inter_cn_50",
    "inter_cn_60",
    "inter_polar_35",
    "inter_halogen_38",
    "inter_cc_40",
    "intra_min_dist",
    "intra_min_vdw_ratio",
    "intra_top5_vdw_ratio",
    "intra_clash_085",
    "intra_clash_095",
    "intra_clash_105",
    "intra_lj_rep",
    "intra_lj_att",
    "intra_lj_net",
    "intra_cn_40",
    "intra_cn_50",
    "dis_bond_mean_dev",
    "dis_bond_max_dev",
    "dis_dist_to_mol_cent",
    "dis_dist_to_env_cent",
]


def build_external_ordered_env(hfrac, hcart, orth, rot, tran, asu_z, asu_frac, asu_is_dis, cutoff=CUTOFF):
    """
    Reconstruct strictly symmetric external ordered crystal environment E within `cutoff` A
    of the target molecule in EITHER conformer 0 OR conformer 1.
    """
    ord_mask = (~asu_is_dis) & (asu_z > 1)
    if not np.any(ord_mask) or len(rot) == 0:
        return np.zeros((0,), dtype=np.uint8), np.zeros((0, 3), dtype=np.float32)

    oz = asu_z[ord_mask]
    of = asu_frac[ord_mask].astype(np.float64)
    S, N = len(rot), len(oz)
    p1_f = np.mod(np.einsum("sij,nj->sni", rot.astype(np.float64), of) + tran[:, None, :].astype(np.float64), 1.0).reshape(S * N, 3)
    p1_z = np.tile(oz, S)

    # Fast pre-dedup in fractional grid before tiling shifts
    if S > 1:
        q = np.round(p1_f * 200.0).astype(np.int32) % 200
        # Combine z into key so different elements never collide
        keys = np.column_stack([q, p1_z.astype(np.int32)])
        _, uniq_idx = np.unique(keys, axis=0, return_index=True)
        p1_f = p1_f[uniq_idx]
        p1_z = p1_z[uniq_idx]

    all_tf = hfrac.reshape(-1, 3).astype(np.float64)
    fmin = all_tf.min(axis=0)
    fmax = all_tf.max(axis=0)

    try:
        inv_orth = np.linalg.inv(orth)
        pad_f = (cutoff + 0.25) * np.linalg.norm(inv_orth, axis=1)
    except np.linalg.LinAlgError:
        pad_f = np.array([2.0, 2.0, 2.0])

    lo = np.maximum(np.floor(fmin - pad_f).astype(int), np.floor(fmin).astype(int) - 3)
    hi = np.minimum(np.floor(fmax + pad_f).astype(int), np.floor(fmax).astype(int) + 3)

    shifts = np.stack(
        np.meshgrid(
            np.arange(lo[0], hi[0] + 1),
            np.arange(lo[1], hi[1] + 1),
            np.arange(lo[2], hi[2] + 1),
            indexing="ij",
        ),
        axis=-1,
    ).reshape(-1, 3)

    n_shifts = len(shifts)
    sup_f = (p1_f[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
    sup_z = np.tile(p1_z, n_shifts)
    sup_c = sup_f @ orth.T

    t_all_c = hcart.reshape(-1, 3).astype(np.float64)
    cmin = t_all_c.min(axis=0) - (cutoff + 0.15)
    cmax = t_all_c.max(axis=0) + (cutoff + 0.15)
    in_box = np.all((sup_c >= cmin) & (sup_c <= cmax), axis=1)
    sup_c = sup_c[in_box]
    sup_z = sup_z[in_box]
    if len(sup_c) == 0:
        return np.zeros((0,), dtype=np.uint8), np.zeros((0, 3), dtype=np.float32)

    d_to_t, _ = cKDTree(t_all_c).query(sup_c, k=1)
    ext_mask = (d_to_t >= 0.25) & (d_to_t <= cutoff)
    ext_c = sup_c[ext_mask]
    ext_z = sup_z[ext_mask]

    # Exact Cartesian deduplication at 0.15 A (special-position duplicates on cell boundaries)
    if len(ext_c) > 1:
        pairs = cKDTree(ext_c).query_pairs(0.15)
        if pairs:
            drop = set()
            for a_i, b_i in pairs:
                if a_i not in drop:
                    drop.add(b_i)
            keep = np.array([k for k in range(len(ext_c)) if k not in drop], dtype=np.int64)
            ext_c = ext_c[keep]
            ext_z = ext_z[keep]

    return ext_z.astype(np.uint8), ext_c.astype(np.float32)


def compute_12_13_excluded_pairs(nh, cov_u, cov_v):
    """Return set of (u, v) with u < v at covalent graph distance <= 2 (1-2 and 1-3 pairs)."""
    adj = [[] for _ in range(nh)]
    excl = set()
    for u, v in zip(cov_u.tolist(), cov_v.tolist()):
        adj[u].append(v)
        adj[v].append(u)
        excl.add((u, v) if u < v else (v, u))
    for i in range(nh):
        nbs = adj[i]
        for a_idx in range(len(nbs)):
            u = nbs[a_idx]
            for b_idx in range(a_idx + 1, len(nbs)):
                v = nbs[b_idx]
                excl.add((u, v) if u < v else (v, u))
    return excl


def compute_single_conformer_descriptors(
    hz, hcart_k, hdis, moved_mask, cov_u, cov_v, excl_12_13, env_z, env_cart, inter_u, inter_e, intra_u, intra_v
):
    """Compute 34 physics-informed single-conformer geometric & crystal-packing descriptors."""
    feats = np.zeros(len(B2_SINGLE_FEAT_NAMES), dtype=np.float32)
    active = hdis | moved_mask
    n_act = max(1, int(np.sum(active)))

    # 1) Intermolecular contacts involving disordered/moved atoms
    if len(inter_u) > 0 and len(env_cart) > 0:
        act_inter = active[inter_u]
        if np.any(act_inter):
            iu = inter_u[act_inter]
            ie = inter_e[act_inter]
            d = np.linalg.norm(hcart_k[iu] - env_cart[ie], axis=-1).astype(np.float64)
            d = np.maximum(d, 0.5)
            zu = hz[iu]
            ze = env_z[ie]
            rsum = (VDW_LUT[zu] + VDW_LUT[ze]).astype(np.float64)
            rat = d / rsum
            sr = np.sort(rat)
            inv_r = rsum / d
            rep = np.minimum(inv_r ** 12, 100.0)
            att = inv_r ** 6

            feats[0] = float(np.min(d))
            feats[1] = float(sr[0])
            feats[2] = float(np.percentile(sr, 5))
            feats[3] = float(np.mean(sr[: min(5, len(sr))]))
            feats[4] = float(np.sum(rat < 0.85)) / n_act
            feats[5] = float(np.sum(rat < 0.95)) / n_act
            feats[6] = float(np.sum(rat < 1.05)) / n_act
            feats[7] = float(np.sum(rat < 1.15)) / n_act
            feats[8] = float(np.sum(rep)) / n_act
            feats[9] = float(np.sum(att)) / n_act
            feats[10] = float(np.sum(rep - 2.0 * att)) / n_act
            feats[11] = float(np.sum(d <= 3.5)) / n_act
            feats[12] = float(np.sum(d <= 4.0)) / n_act
            feats[13] = float(np.sum(d <= 4.5)) / n_act
            feats[14] = float(np.sum(d <= 5.0)) / n_act
            feats[15] = float(len(d)) / n_act
            is_pol_u = np.isin(zu, list(POLAR_Z))
            is_pol_e = np.isin(ze, list(POLAR_Z))
            is_hal_u = np.isin(zu, list(HALOGEN_Z))
            is_hal_e = np.isin(ze, list(HALOGEN_Z))
            feats[16] = float(np.sum((d <= 3.5) & is_pol_u & is_pol_e)) / n_act
            feats[17] = float(np.sum((d <= 3.8) & (is_hal_u | is_hal_e))) / n_act
            feats[18] = float(np.sum((d <= 4.0) & (zu == 6) & (ze == 6))) / n_act
        else:
            feats[0:4] = [6.0, 2.0, 2.0, 2.0]
    else:
        feats[0:4] = [6.0, 2.0, 2.0, 2.0]

    # 2) Intramolecular non-bonded contacts (1-4+) between active and ordered framework atoms
    if len(intra_u) > 0:
        # Select pairs with exactly one active atom and one static atom, excluding 1-2 & 1-3
        cross = active[intra_u] != active[intra_v]
        if np.any(cross):
            cu = intra_u[cross]
            cv = intra_v[cross]
            keep_14 = np.array([(int(u), int(v)) not in excl_12_13 for u, v in zip(cu, cv)], dtype=np.bool_)
            if np.any(keep_14):
                cu, cv = cu[keep_14], cv[keep_14]
                d = np.linalg.norm(hcart_k[cu] - hcart_k[cv], axis=-1).astype(np.float64)
                d = np.maximum(d, 0.5)
                rsum = (VDW_LUT[hz[cu]] + VDW_LUT[hz[cv]]).astype(np.float64)
                rat = d / rsum
                sr = np.sort(rat)
                inv_r = rsum / d
                rep = np.minimum(inv_r ** 12, 100.0)
                att = inv_r ** 6

                feats[19] = float(np.min(d))
                feats[20] = float(sr[0])
                feats[21] = float(np.mean(sr[: min(5, len(sr))]))
                feats[22] = float(np.sum(rat < 0.85)) / n_act
                feats[23] = float(np.sum(rat < 0.95)) / n_act
                feats[24] = float(np.sum(rat < 1.05)) / n_act
                feats[25] = float(np.sum(rep)) / n_act
                feats[26] = float(np.sum(att)) / n_act
                feats[27] = float(np.sum(rep - 2.0 * att)) / n_act
                feats[28] = float(np.sum(d <= 4.0)) / n_act
                feats[29] = float(np.sum(d <= 5.0)) / n_act
            else:
                feats[19:22] = [6.0, 2.0, 2.0]
        else:
            feats[19:22] = [6.0, 2.0, 2.0]
    else:
        feats[19:22] = [6.0, 2.0, 2.0]

    # 3) Local bond deviation & spatial centrality
    if len(cov_u) > 0:
        act_b = active[cov_u] | active[cov_v]
        if np.any(act_b):
            bu, bv = cov_u[act_b], cov_v[act_b]
            bl = np.linalg.norm(hcart_k[bu] - hcart_k[bv], axis=-1)
            ref_bl = COV_LUT[hz[bu]] + COV_LUT[hz[bv]]
            dev = np.abs(bl - ref_bl)
            feats[30] = float(np.mean(dev))
            feats[31] = float(np.max(dev))

    mol_cent = np.mean(hcart_k, axis=0)
    act_cent = np.mean(hcart_k[active], axis=0)
    feats[32] = float(np.linalg.norm(act_cent - mol_cent))
    if len(env_cart) > 0:
        env_cent = np.mean(env_cart, axis=0)
        feats[33] = float(np.linalg.norm(act_cent - env_cent))
    else:
        feats[33] = 0.0

    return feats


def process_shard_batch(args):
    shard_id, rows_list, shards_dir, out_shard_dir = args
    shards_dir = Path(shards_dir)
    out_shard_dir = Path(out_shard_dir)
    npz_out = out_shard_dir / f"p1_graph_shard_{shard_id:03d}.npz"
    b2_out = out_shard_dir / f"p1_b2_shard_{shard_id:03d}.parquet"

    t0 = time.time()
    src_npz = shards_dir / f"v1_shard_{shard_id:03d}.npz"

    buf_sid = []
    buf_hz, buf_hdis, buf_hmoved, buf_hcart0, buf_hcart1 = [], [], [], [], []
    hnode_ptr = [0]

    buf_ez, buf_ecart = [], []
    enode_ptr = [0]

    buf_cu, buf_cv, buf_cbt = [], [], []
    cov_ptr = [0]

    buf_iu0, buf_iv0, buf_iu1, buf_iv1 = [], [], [], []
    intra0_ptr, intra1_ptr = [0], [0]

    buf_xu0, buf_xe0, buf_xu1, buf_xe1 = [], [], [], []
    inter0_ptr, inter1_ptr = [0], [0]

    b2_rows = []
    empty_env_cnt = 0

    with np.load(src_npz, allow_pickle=False) as sh:
        for row in rows_list:
            i = int(row["idx_in_shard"])
            sid = str(row["sample_id"])
            hn0, hn1 = int(sh["heavy_node_ptr"][i]), int(sh["heavy_node_ptr"][i + 1])
            he0, he1 = int(sh["heavy_edge_ptr"][i]), int(sh["heavy_edge_ptr"][i + 1])
            hc0, hc1 = int(sh["heavy_coord_ptr"][i]), int(sh["heavy_coord_ptr"][i + 1])
            nh = hn1 - hn0

            hz = sh["heavy_z"][hn0:hn1]
            hdis = sh["heavy_is_disordered"][hn0:hn1]
            hei = sh["heavy_edge_index"][:, he0:he1]
            hbt = sh["heavy_bond_type"][he0:he1]
            hfrac = sh["heavy_frac_coords"][hc0:hc1].reshape(2, nh, 3)
            hcart = sh["heavy_cart_coords"][hc0:hc1].reshape(2, nh, 3)

            orth = sh["cell_matrix"][i].astype(np.float64)
            s0, s1 = int(sh["symop_ptr"][i]), int(sh["symop_ptr"][i + 1])
            rot = sh["symop_rot"][s0:s1]
            tran = sh["symop_tran"][s0:s1]

            # Ordered heavy ASU atoms (identical in conf 0 and conf 1)
            c0 = int(sh["conf_ptr"][i])
            u0, u1 = int(sh["asu_conf_ptr"][c0]), int(sh["asu_conf_ptr"][c0 + 1])
            asu_z = sh["asu_z"][u0:u1]
            asu_frac = sh["asu_frac_coords"][u0:u1]
            asu_dis = sh["asu_is_disordered"][u0:u1]

            env_z, env_cart = build_external_ordered_env(
                hfrac, hcart, orth, rot, tran, asu_z, asu_frac, asu_dis, cutoff=CUTOFF
            )
            if len(env_z) == 0:
                empty_env_cnt += 1

            cov_u = hei[0].astype(np.uint16)
            cov_v = hei[1].astype(np.uint16)
            cov_set = set(zip(cov_u.tolist(), cov_v.tolist()))

            # Intramolecular non-bonded spatial edges <= 6.0 A (u < v, excluding covalent)
            def get_intra_edges(cart_k):
                pairs = cKDTree(cart_k).query_pairs(CUTOFF)
                if not pairs:
                    return np.zeros((0,), dtype=np.uint16), np.zeros((0,), dtype=np.uint16)
                u_l, v_l = [], []
                for a_i, b_i in pairs:
                    if (a_i, b_i) not in cov_set:
                        u_l.append(a_i)
                        v_l.append(b_i)
                return np.array(u_l, dtype=np.uint16), np.array(v_l, dtype=np.uint16)

            iu0, iv0 = get_intra_edges(hcart[0])
            iu1, iv1 = get_intra_edges(hcart[1])

            # Intermolecular periodic edges <= 6.0 A: (target_u, env_e)
            def get_inter_edges(cart_k):
                if len(env_cart) == 0:
                    return np.zeros((0,), dtype=np.uint16), np.zeros((0,), dtype=np.uint16)
                et = cKDTree(env_cart)
                nbs_list = et.query_ball_point(cart_k, CUTOFF)
                u_l, e_l = [], []
                for u_i, nbs in enumerate(nbs_list):
                    if nbs:
                        u_l.extend([u_i] * len(nbs))
                        e_l.extend(nbs)
                return np.array(u_l, dtype=np.uint16), np.array(e_l, dtype=np.uint16)

            xu0, xe0 = get_inter_edges(hcart[0])
            xu1, xe1 = get_inter_edges(hcart[1])

            # Moved mask (atoms displaced > 0.05 A between slot 0 and slot 1)
            df = (hfrac[0] - hfrac[1]).astype(np.float64)
            df -= np.round(df)
            disp = np.linalg.norm(df @ orth.T, axis=-1)
            moved = disp > 0.05

            # Compute B2 single-conformer physical descriptors for slot 0 and slot 1
            excl_12_13 = compute_12_13_excluded_pairs(nh, cov_u, cov_v)
            phi0 = compute_single_conformer_descriptors(
                hz, hcart[0], hdis, moved, cov_u, cov_v, excl_12_13, env_z, env_cart, xu0, xe0, iu0, iv0
            )
            phi1 = compute_single_conformer_descriptors(
                hz, hcart[1], hdis, moved, cov_u, cov_v, excl_12_13, env_z, env_cart, xu1, xe1, iu1, iv1
            )

            b2_rec = {"sample_id": sid, "n_env_atoms": int(len(env_z)), "n_inter0": int(len(xu0)), "n_inter1": int(len(xu1))}
            for fi, fn in enumerate(B2_SINGLE_FEAT_NAMES):
                b2_rec[f"s0_{fn}"] = float(phi0[fi])
                b2_rec[f"s1_{fn}"] = float(phi1[fi])
            b2_rows.append(b2_rec)

            # Append to CSR buffers
            buf_sid.append(sid)
            buf_hz.append(hz)
            buf_hdis.append(hdis)
            buf_hmoved.append(moved.astype(np.bool_))
            buf_hcart0.append(hcart[0].astype(np.float32))
            buf_hcart1.append(hcart[1].astype(np.float32))
            hnode_ptr.append(hnode_ptr[-1] + nh)

            buf_ez.append(env_z)
            buf_ecart.append(env_cart)
            enode_ptr.append(enode_ptr[-1] + len(env_z))

            buf_cu.append(cov_u)
            buf_cv.append(cov_v)
            buf_cbt.append(hbt.astype(np.uint8))
            cov_ptr.append(cov_ptr[-1] + len(cov_u))

            buf_iu0.append(iu0)
            buf_iv0.append(iv0)
            intra0_ptr.append(intra0_ptr[-1] + len(iu0))

            buf_iu1.append(iu1)
            buf_iv1.append(iv1)
            intra1_ptr.append(intra1_ptr[-1] + len(iu1))

            buf_xu0.append(xu0)
            buf_xe0.append(xe0)
            inter0_ptr.append(inter0_ptr[-1] + len(xu0))

            buf_xu1.append(xu1)
            buf_xe1.append(xe1)
            inter1_ptr.append(inter1_ptr[-1] + len(xu1))

    def cat_or(lst, tail, dtype):
        return np.concatenate(lst, axis=0) if lst else np.zeros((0,) + tail, dtype=dtype)

    np.savez(
        npz_out,
        sample_id=np.array(buf_sid, dtype=str),
        hnode_ptr=np.array(hnode_ptr, dtype=np.int64),
        heavy_z=cat_or(buf_hz, (), np.uint8),
        heavy_is_dis=cat_or(buf_hdis, (), np.bool_),
        heavy_is_moved=cat_or(buf_hmoved, (), np.bool_),
        heavy_cart0=cat_or(buf_hcart0, (3,), np.float32),
        heavy_cart1=cat_or(buf_hcart1, (3,), np.float32),
        enode_ptr=np.array(enode_ptr, dtype=np.int64),
        env_z=cat_or(buf_ez, (), np.uint8),
        env_cart=cat_or(buf_ecart, (3,), np.float32),
        cov_ptr=np.array(cov_ptr, dtype=np.int64),
        cov_u=cat_or(buf_cu, (), np.uint16),
        cov_v=cat_or(buf_cv, (), np.uint16),
        cov_bt=cat_or(buf_cbt, (), np.uint8),
        intra0_ptr=np.array(intra0_ptr, dtype=np.int64),
        intra0_u=cat_or(buf_iu0, (), np.uint16),
        intra0_v=cat_or(buf_iv0, (), np.uint16),
        intra1_ptr=np.array(intra1_ptr, dtype=np.int64),
        intra1_u=cat_or(buf_iu1, (), np.uint16),
        intra1_v=cat_or(buf_iv1, (), np.uint16),
        inter0_ptr=np.array(inter0_ptr, dtype=np.int64),
        inter0_u=cat_or(buf_xu0, (), np.uint16),
        inter0_e=cat_or(buf_xe0, (), np.uint16),
        inter1_ptr=np.array(inter1_ptr, dtype=np.int64),
        inter1_u=cat_or(buf_xu1, (), np.uint16),
        inter1_e=cat_or(buf_xe1, (), np.uint16),
    )

    pq.write_table(pa.Table.from_pandas(pd.DataFrame(b2_rows), preserve_index=False), b2_out, compression="zstd")
    return shard_id, len(buf_sid), empty_env_cnt, round(time.time() - t0, 2)


def merge_npz_shards(shard_ids, tmp_dir: Path, merged_npz: Path):
    """Merge 64 per-shard uncompressed NPZ files into one contiguous CSR NPZ file for instant RAM loading."""
    sids = []
    hnode_ptr = [0]
    enode_ptr = [0]
    cov_ptr = [0]
    intra0_ptr, intra1_ptr = [0], [0]
    inter0_ptr, inter1_ptr = [0], [0]

    arrs = {
        k: []
        for k in [
            "heavy_z", "heavy_is_dis", "heavy_is_moved", "heavy_cart0", "heavy_cart1",
            "env_z", "env_cart", "cov_u", "cov_v", "cov_bt",
            "intra0_u", "intra0_v", "intra1_u", "intra1_v",
            "inter0_u", "inter0_e", "inter1_u", "inter1_e",
        ]
    }

    for sh_id in shard_ids:
        with np.load(tmp_dir / f"p1_graph_shard_{sh_id:03d}.npz", allow_pickle=False) as d:
            sids.extend(d["sample_id"].tolist())
            for ptr_name, target_ptr in [
                ("hnode_ptr", hnode_ptr),
                ("enode_ptr", enode_ptr),
                ("cov_ptr", cov_ptr),
                ("intra0_ptr", intra0_ptr),
                ("intra1_ptr", intra1_ptr),
                ("inter0_ptr", inter0_ptr),
                ("inter1_ptr", inter1_ptr),
            ]:
                p = d[ptr_name]
                base = target_ptr[-1]
                target_ptr.extend((p[1:] + base).tolist())
            for k in arrs:
                arrs[k].append(d[k])

    out_dict = {
        "sample_id": np.array(sids, dtype=str),
        "hnode_ptr": np.array(hnode_ptr, dtype=np.int64),
        "enode_ptr": np.array(enode_ptr, dtype=np.int64),
        "cov_ptr": np.array(cov_ptr, dtype=np.int64),
        "intra0_ptr": np.array(intra0_ptr, dtype=np.int64),
        "intra1_ptr": np.array(intra1_ptr, dtype=np.int64),
        "inter0_ptr": np.array(inter0_ptr, dtype=np.int64),
        "inter1_ptr": np.array(inter1_ptr, dtype=np.int64),
    }
    for k, lst in arrs.items():
        out_dict[k] = np.concatenate(lst, axis=0)

    np.savez(merged_npz, **out_dict)
    return sids, out_dict


def main():
    parser = argparse.ArgumentParser(description="Precompute Phase-1 periodic crystal graphs and B2 features.")
    parser.add_argument("--dataset-dir", default="/data/disorderGNN/dataset_v1")
    parser.add_argument("--phase1-dir", default="/data/disorderGNN/phase1")
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()

    t0 = time.time()
    ds_dir = Path(args.dataset_dir).resolve()
    p1_dir = Path(args.phase1_dir).resolve()
    cache_dir = p1_dir / "graph_cache"
    tmp_dir = cache_dir / "_tmp_shards"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    core_df = pq.read_table(p1_dir / "phase1_core_index.parquet").to_pandas()
    vt_df = pq.read_table(p1_dir / "phase1_vt_eval_index.parquet").to_pandas()

    # Union of unique sample_ids across core + VT eval (so VT non-primary determinations also have graphs!)
    union_df = pd.concat(
        [
            core_df[["sample_id", "shard_id", "idx_in_shard"]],
            vt_df[["sample_id", "shard_id", "idx_in_shard"]],
        ],
        ignore_index=True,
    ).drop_duplicates(subset=["sample_id"]).sort_values(["shard_id", "idx_in_shard"]).reset_index(drop=True)

    print(
        f"[08_build_graphs] Core={len(core_df):,}, VT={len(vt_df):,}, "
        f"Unique crystals to build={len(union_df):,} across {union_df['shard_id'].nunique()} shards..."
    )

    tasks = []
    shard_ids = []
    for sh_id, grp in union_df.groupby("shard_id", sort=True):
        shard_ids.append(int(sh_id))
        tasks.append((int(sh_id), grp.to_dict(orient="records"), str(ds_dir / "shards"), str(tmp_dir)))

    total_built = 0
    total_empty_env = 0
    with get_context("spawn").Pool(processes=args.workers) as pool:
        for sh_id, n_cnt, n_emp, dt in pool.imap_unordered(process_shard_batch, tasks):
            total_built += n_cnt
            total_empty_env += n_emp
            if total_built % 15000 < n_cnt or total_built == len(union_df):
                print(
                    f"  progress: {total_built:,}/{len(union_df):,} ({time.time() - t0:.1f}s) "
                    f"| empty_env={total_empty_env} | last=shard_{sh_id:03d} ({dt}s)",
                    flush=True,
                )

    print("[08_build_graphs] Merging contiguous CSR graph archive & B2 feature table...")
    merged_npz = cache_dir / "phase1_graphs.npz"
    sids, out_dict = merge_npz_shards(shard_ids, tmp_dir, merged_npz)
    sid_to_gidx = {sid: idx for idx, sid in enumerate(sids)}

    # Merge B2 features
    b2_tables = [pq.read_table(tmp_dir / f"p1_b2_shard_{sh_id:03d}.parquet") for sh_id in shard_ids]
    b2_full = pa.concat_tables(b2_tables)
    b2_path = cache_dir / "phase1_b2_features.parquet"
    pq.write_table(b2_full, b2_path, compression="zstd")

    # Add graph_idx & edge counts onto core_df and vt_df and resave cleanly
    nh_arr = np.diff(out_dict["hnode_ptr"])
    ne_arr = np.diff(out_dict["enode_ptr"])
    cov_arr = np.diff(out_dict["cov_ptr"])
    intra_arr = np.diff(out_dict["intra0_ptr"]) + np.diff(out_dict["intra1_ptr"])
    inter_arr = np.diff(out_dict["inter0_ptr"]) + np.diff(out_dict["inter1_ptr"])
    # Total directed edges across BOTH conformers for dynamic edge-budget batching
    total_dir_edges = 2 * (2 * cov_arr) + 2 * intra_arr + 2 * inter_arr

    for name, frame, out_pq in [
        ("core", core_df, p1_dir / "phase1_core_index.parquet"),
        ("vt", vt_df, p1_dir / "phase1_vt_eval_index.parquet"),
    ]:
        gidxs = np.array([sid_to_gidx[s] for s in frame["sample_id"]], dtype=np.int32)
        frame["graph_idx"] = gidxs
        frame["n_env_atoms"] = ne_arr[gidxs].astype(np.int32)
        frame["total_pair_dir_edges"] = total_dir_edges[gidxs].astype(np.int32)
        pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), out_pq, compression="zstd")

    # Clean up temporary per-shard files
    for p in tmp_dir.glob("*"):
        p.unlink()
    tmp_dir.rmdir()

    summary = {
        "elapsed_seconds": round(time.time() - t0, 2),
        "cutoff_A": CUTOFF,
        "unique_crystals_built": len(sids),
        "empty_external_env_count": total_empty_env,
        "npz_file_mb": round(merged_npz.stat().st_size / 1e6, 2),
        "b2_features_parquet": str(b2_path),
        "graph_size_stats": {
            "n_heavy_median": float(np.median(nh_arr)),
            "n_heavy_p90": float(np.percentile(nh_arr, 90)),
            "n_heavy_max": int(np.max(nh_arr)),
            "n_env_median": float(np.median(ne_arr)),
            "n_env_p90": float(np.percentile(ne_arr, 90)),
            "n_env_max": int(np.max(ne_arr)),
            "total_pair_dir_edges_median": float(np.median(total_dir_edges)),
            "total_pair_dir_edges_p90": float(np.percentile(total_dir_edges, 90)),
            "total_pair_dir_edges_p99": float(np.percentile(total_dir_edges, 99)),
            "total_pair_dir_edges_max": int(np.max(total_dir_edges)),
        },
    }
    sum_path = cache_dir / "phase1_graph_build_summary.json"
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[08_build_graphs] DONE in {time.time() - t0:.1f}s")
    print(f"  Merged NPZ : {merged_npz} ({summary['npz_file_mb']:.1f} MB)")
    print(f"  B2 features: {b2_path}")
    print(f"  Stats      : {summary['graph_size_stats']}")


if __name__ == "__main__":
    main()
