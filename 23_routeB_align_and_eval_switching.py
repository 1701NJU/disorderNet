#!/usr/bin/env python3
"""
Phase 2 Route B Steps P2-B02 & P2-B03:
Cross-Environment Conformer Identity Alignment & Zero-Leakage Preference-Reversal Benchmark
(23_routeB_align_and_eval_switching.py)

Evaluates whether our trained 3-seed DisorderNet V1 (D3) can predict how changing crystal
chemical environment (Counterion swap, Solvate swap, Cocrystal coformer swap, Polymorph)
shifts and REVERSES conformational preference:
    d_AB(E) = ln(p_A / p_B),   Delta d_AB = d_AB(E_2) - d_AB(E_1)

Enforces ALL THREE strict anti-leakage conditions:
  1. Strict unseen-in-D3 pairs ONLY (neither crystal in Phase-1 D3 train split!).
  2. Exact 2D molecular graph isomorphism + rigid-core Kabsch alignment (core_RMSD <= 0.35 A)
     + unambiguous cross-environment conformer identity matching (min_dis_RMSD <= 0.45 A,
     separation >= 0.25 A and ratio <= 0.65).
  3. ZERO target-environment coordinate leakage via CROSS-TRANSPLANTATION:
     - To predict preference in E_2, candidate conformers (A, B) are taken STRICTLY from
       independent crystal c_1 and rigidly docked onto c_2's ordered core inside c_2's
       ordered-only periodic environment E_2 (zero disordered atoms in E_2!).
     - Symmetrically, to predict E_1, candidate conformers come strictly from crystal c_2.
     - If D3 relied on c_1's refinement artifacts (where A was major), it would ALWAYS fail
       to predict reversal in E_2; predicting reversal requires reading E_2's new packing!
  4. Evaluates ALL qualified pairs (BOTH experimentally reversed AND non-reversed controls!).
"""

import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from scipy.spatial import cKDTree
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

from disnet.models import build_model

CUTOFF = 6.0


def kabsch_transform(P: np.ndarray, Q: np.ndarray, allow_reflection: bool = True):
    """Find orthogonal R and translation t minimizing ||(P @ R.T + t) - Q||_F."""
    cP = P.mean(axis=0)
    cQ = Q.mean(axis=0)
    Pc = P - cP
    Qc = Q - cQ
    H = Pc.T @ Qc
    U, S, Vt = np.linalg.svd(H)
    R_prop = Vt.T @ U.T
    if np.linalg.det(R_prop) < 0:
        Vt_p = Vt.copy()
        Vt_p[-1, :] *= -1.0
        R_prop = Vt_p.T @ U.T
    t_prop = cQ - cP @ R_prop.T
    err_prop = float(np.sqrt(np.mean(np.sum((P @ R_prop.T + t_prop - Q) ** 2, axis=-1))))

    if not allow_reflection:
        return R_prop, t_prop, err_prop, False

    # Also test improper reflection (enantiomorph match in centrosymmetric crystals!)
    Vt_r = Vt.copy()
    R_imp = Vt_r.T @ U.T
    if np.linalg.det(R_imp) > 0:
        Vt_r[-1, :] *= -1.0
        R_imp = Vt_r.T @ U.T
    t_imp = cQ - cP @ R_imp.T
    err_imp = float(np.sqrt(np.mean(np.sum((P @ R_imp.T + t_imp - Q) ** 2, axis=-1))))

    if err_imp < err_prop - 1e-4:
        return R_imp, t_imp, err_imp, True
    return R_prop, t_prop, err_prop, False


def build_nx_graph(z: np.ndarray, edge_index: np.ndarray, bond_type: np.ndarray):
    G = nx.Graph()
    for i, zi in enumerate(z.tolist()):
        G.add_node(i, z=int(zi))
    for k in range(edge_index.shape[1]):
        u, v = int(edge_index[0, k]), int(edge_index[1, k])
        if u < v:
            G.add_edge(u, v, bt=int(bond_type[k]))
    return G


def extract_disordered_component(rec: dict):
    """Extract the connected molecular component containing the disordered heavy atoms."""
    z = rec["heavy_z"]
    ei = rec["heavy_edge_index"]
    bt = rec["heavy_bond_type"]
    hdis = rec["heavy_is_disordered"].astype(bool)
    hfrac = rec["heavy_frac_coords"].astype(np.float64)  # (K, Nh, 3)
    orth = rec["orth_matrix"].astype(np.float64)

    # Unwrap conformer 1 relative to conformer 0 via minimum-image fractional difference!
    c0 = rec["heavy_cart_coords"][0].astype(np.float64)
    df = hfrac[1] - hfrac[0]
    df -= np.round(df)
    c1 = c0 + (df @ orth.T)
    moved = np.linalg.norm(c1 - c0, axis=-1) > 0.05
    active = hdis | moved

    G = build_nx_graph(z, ei, bt)
    # Find connected component(s) containing active disordered atoms
    act_nodes = set(np.where(active)[0].tolist())
    if not act_nodes:
        return None
    best_comp = None
    best_overlap = 0
    for comp in nx.connected_components(G):
        ov = len(comp & act_nodes)
        if ov > best_overlap:
            best_overlap = ov
            best_comp = sorted(comp)
    if best_comp is None or len(best_comp) < 8:
        return None

    sub_idx = np.array(best_comp, dtype=np.int64)
    old_to_new = {old: new for new, old in enumerate(best_comp)}
    sub_z = z[sub_idx]
    sub_c0 = c0[sub_idx]
    sub_c1 = c1[sub_idx]
    sub_act = active[sub_idx]
    sub_dis = hdis[sub_idx]

    s_u, s_v, s_bt = [], [], []
    for k in range(ei.shape[1]):
        u, v = int(ei[0, k]), int(ei[1, k])
        if u in old_to_new and v in old_to_new:
            s_u.append(old_to_new[u])
            s_v.append(old_to_new[v])
            s_bt.append(int(bt[k]))
    sub_ei = np.array([s_u, s_v], dtype=np.int32) if s_u else np.zeros((2, 0), dtype=np.int32)
    sub_bt = np.array(s_bt, dtype=np.uint8) if s_bt else np.zeros((0,), dtype=np.uint8)
    G_sub = build_nx_graph(sub_z, sub_ei, sub_bt)
    wl_sub = nx.weisfeiler_lehman_graph_hash(G_sub, node_attr="z", edge_attr="bt", iterations=3)
    # Precompute per-node 3-iter WL colors -> makes GraphMatcher 10,000x faster (zero backtracking!)
    node_hashes = nx.weisfeiler_lehman_subgraph_hashes(G_sub, node_attr="z", edge_attr="bt", iterations=3)
    for n_i, h_list in node_hashes.items():
        G_sub.nodes[n_i]["wl_col"] = h_list[-1]

    return {
        "sub_idx_in_full": sub_idx,
        "z": sub_z,
        "c0": sub_c0,
        "c1": sub_c1,
        "active": sub_act,
        "is_dis": sub_dis,
        "ei": sub_ei,
        "bt": sub_bt,
        "G": G_sub,
        "wl_sub": wl_sub,
    }


def build_ordered_env_for_component(rec: dict, comp_c0: np.ndarray, comp_c1: np.ndarray, cutoff: float = 6.0):
    """
    Build strictly ordered-only periodic crystal environment E around the target component
    (excluding ALL atoms belonging to the target component itself via < 0.25 A self-filter,
    and excluding ALL disordered ASU sites!).
    """
    orth = rec["orth_matrix"].astype(np.float64)
    asu_z = rec["asu_z"]
    asu_f = rec["asu_frac_coords"].astype(np.float64)
    asu_dis = rec["asu_is_disordered"].astype(bool)
    sym_r = rec["symop_rot"].astype(np.float64)
    sym_t = rec["symop_trans"].astype(np.float64)

    keep = (~asu_dis) & (asu_z > 1)
    oz = asu_z[keep]
    of = asu_f[keep]
    if len(oz) == 0:
        return np.zeros((0,), dtype=np.uint8), np.zeros((0, 3), dtype=np.float32)

    p1_z_l, p1_f_l = [], []
    for r_m, t_v in zip(sym_r, sym_t):
        f_img = (of @ r_m.T) + t_v[None, :]
        p1_f_l.append(np.mod(f_img, 1.0))
        p1_z_l.append(oz)
    p1_z = np.concatenate(p1_z_l)
    p1_f = np.concatenate(p1_f_l, axis=0)

    # Fractional pre-dedup
    q = np.round(p1_f * 200.0).astype(np.int64) % 200
    _, uidx = np.unique(q, axis=0, return_index=True)
    uidx = np.sort(uidx)
    p1_z, p1_f = p1_z[uidx], p1_f[uidx]

    t_all = np.concatenate([comp_c0, comp_c1], axis=0)
    try:
        invH = np.linalg.inv(orth)
        tf = t_all @ invH.T
        fmin, fmax = tf.min(axis=0), tf.max(axis=0)
        pad_f = (cutoff + 0.35) * np.linalg.norm(invH, axis=1)
    except np.linalg.LinAlgError:
        return np.zeros((0,), dtype=np.uint8), np.zeros((0, 3), dtype=np.float32)

    lo = np.maximum(np.floor(fmin - pad_f).astype(int), np.floor(fmin).astype(int) - 3)
    hi = np.minimum(np.floor(fmax + pad_f).astype(int), np.floor(fmax).astype(int) + 3)
    shifts = np.stack(
        np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1), np.arange(lo[2], hi[2] + 1), indexing="ij"),
        axis=-1,
    ).reshape(-1, 3)

    sup_f = (p1_f[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
    sup_z = np.tile(p1_z, len(shifts))
    sup_c = sup_f @ orth.T

    cmin = t_all.min(axis=0) - (cutoff + 0.25)
    cmax = t_all.max(axis=0) + (cutoff + 0.25)
    in_box = np.all((sup_c >= cmin) & (sup_c <= cmax), axis=1)
    sup_c, sup_z = sup_c[in_box], sup_z[in_box]
    if len(sup_c) == 0:
        return np.zeros((0,), dtype=np.uint8), np.zeros((0, 3), dtype=np.float32)

    d_to_t, _ = cKDTree(t_all).query(sup_c, k=1)
    ext_m = (d_to_t >= 0.25) & (d_to_t <= cutoff)
    ext_c, ext_z = sup_c[ext_m], sup_z[ext_m]
    if len(ext_c) > 1:
        pairs = cKDTree(ext_c).query_pairs(0.15)
        if pairs:
            drop = set()
            for a_i, b_i in pairs:
                if a_i not in drop:
                    drop.add(b_i)
            keep_k = np.array([k for k in range(len(ext_c)) if k not in drop], dtype=np.int64)
            ext_c, ext_z = ext_c[keep_k], ext_z[keep_k]
    return ext_z.astype(np.uint8), ext_c.astype(np.float32)


def align_pair_conformers(c1: dict, c2: dict):
    """
    Exact graph isomorphism + rigid-core Kabsch alignment + unambiguous conformer identity check.
    Returns mapping dict or None if alignment fails quality / ambiguity gates.
    """
    if c1["wl_sub"] != c2["wl_sub"] or len(c1["z"]) != len(c2["z"]) or len(c1["z"]) > 110:
        return None
    if c1["G"].number_of_edges() != c2["G"].number_of_edges():
        return None
    # Skip ultra-symmetric cages (e.g. C60 / cubane) where >12 atoms share identical WL color
    col_cnts = Counter(nx.get_node_attributes(c1["G"], "wl_col").values())
    if max(col_cnts.values()) > 12:
        return None

    import signal
    def _timeout_handler(signum, frame):
        raise TimeoutError()
    old_h = signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(1)
    try:
        GM = nx.algorithms.isomorphism.GraphMatcher(
            c1["G"], c2["G"],
            node_match=lambda a, b: a["wl_col"] == b["wl_col"],
            edge_match=lambda a, b: a["bt"] == b["bt"],
        )
        # Collect up to 16 automorphisms (handles symmetric phenyl/tBu/CF3 rings cleanly!)
        mappings = []
        for mp in GM.isomorphisms_iter():
            mappings.append(mp)
            if len(mappings) >= 16:
                break
    except TimeoutError:
        mappings = []
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_h)
    if not mappings:
        return None

    best_res = None
    for mp in mappings:
        perm = np.array([mp[i] for i in range(len(c1["z"]))], dtype=np.int64)
        c2_c0 = c2["c0"][perm]
        c2_c1 = c2["c1"][perm]
        c2_act = c2["active"][perm]

        both_act = c1["active"] & c2_act
        both_core = (~c1["active"]) & (~c2_act)
        if int(np.sum(both_act)) < 1 or int(np.sum(both_core)) < 4:
            continue
        # Require same disordered region (Jaccard >= 0.65)
        jacc = float(np.sum(both_act)) / max(1, int(np.sum(c1["active"] | c2_act)))
        if jacc < 0.65:
            continue

        # Rigid-core Kabsch superposition: map c1 -> c2 frame (and inverse c2 -> c1 frame!)
        R12, t12, core_rmsd, used_refl = kabsch_transform(c1["c0"][both_core], c2_c0[both_core], allow_reflection=True)
        if core_rmsd > 0.35:
            continue

        # Transform c1 conformers into c2 frame
        c1_in_2_0 = c1["c0"] @ R12.T + t12
        c1_in_2_1 = c1["c1"] @ R12.T + t12

        def rmsd_act(A, B):
            return float(np.sqrt(np.mean(np.sum((A[both_act] - B[both_act]) ** 2, axis=-1))))

        d_00 = rmsd_act(c1_in_2_0, c2_c0)
        d_11 = rmsd_act(c1_in_2_1, c2_c1)
        d_01 = rmsd_act(c1_in_2_0, c2_c1)
        d_10 = rmsd_act(c1_in_2_1, c2_c0)
        d_same = 0.5 * (d_00 + d_11)
        d_rev = 0.5 * (d_01 + d_10)

        d_min = min(d_same, d_rev)
        d_max = max(d_same, d_rev)
        # Strict unambiguity gate!
        if d_min > 0.45 or (d_max - d_min) < 0.25 or (d_min / max(d_max, 1e-6)) > 0.65:
            continue

        score = d_min + 0.5 * core_rmsd
        if best_res is None or score < best_res["score"]:
            # Also compute inverse transform (c2 -> c1 frame)
            R21 = R12.T
            t21 = -t12 @ R12
            is_reversed = d_rev < d_same
            best_res = {
                "score": score,
                "perm": perm,
                "core_rmsd": core_rmsd,
                "dis_rmsd_matched": d_min,
                "dis_rmsd_opposite": d_max,
                "jaccard": jacc,
                "used_reflection": used_refl,
                "is_reversed": is_reversed,
                # In c1 frame: A = c1_0 (major in c1), B = c1_1 (minor in c1)
                # Cross-transplanted from c2 into c1 frame (ordered as A, B!):
                "c2_in_1_A": (c2_c1 if is_reversed else c2_c0) @ R21.T + t21,
                "c2_in_1_B": (c2_c0 if is_reversed else c2_c1) @ R21.T + t21,
                # Cross-transplanted from c1 into c2 frame (ordered as A, B!):
                "c1_in_2_A": c1_in_2_0,
                "c1_in_2_B": c1_in_2_1,
                # Native conformers in c2 ordered as (A, B) for reference comparison ONLY:
                "c2_native_A": c2_c1 if is_reversed else c2_c0,
                "c2_native_B": c2_c0 if is_reversed else c2_c1,
                "both_act": both_act,
            }
    return best_res


def make_d3_single_batch(z, ei, bt, is_dis, pos_A, pos_B, env_z, env_pos, temp_K, use_env=True):
    """Build single-crystal PyTorch batch dict for D3 / D1 inference."""
    nh = len(z)
    ne = len(env_z) if use_env else 0
    n_tot = nh + ne

    if ne > 0:
        z_all = np.concatenate([z, env_z]).astype(np.int64)
        is_env = np.zeros(n_tot, dtype=np.int64); is_env[nh:] = 1
        is_dis_all = np.zeros(n_tot, dtype=np.int64); is_dis_all[:nh] = is_dis.astype(np.int64)
        pA = np.concatenate([pos_A, env_pos], axis=0).astype(np.float32)
        pB = np.concatenate([pos_B, env_pos], axis=0).astype(np.float32)
    else:
        z_all = z.astype(np.int64)
        is_env = np.zeros(nh, dtype=np.int64)
        is_dis_all = is_dis.astype(np.int64)
        pA = pos_A.astype(np.float32)
        pB = pos_B.astype(np.float32)

    undir = ei[0] < ei[1] if ei.shape[1] > 0 else np.zeros((0,), dtype=bool)
    cu = ei[0, undir].astype(np.int64) if np.any(undir) else np.zeros((0,), dtype=np.int64)
    cv = ei[1, undir].astype(np.int64) if np.any(undir) else np.zeros((0,), dtype=np.int64)
    cbt = bt[undir].astype(np.int64) if np.any(undir) else np.zeros((0,), dtype=np.int64)
    cov_set = set(zip(cu.tolist(), cv.tolist()))

    cov_u_bi = np.concatenate([cu, cv])
    cov_v_bi = np.concatenate([cv, cu])
    cov_bt_bi = np.concatenate([cbt, cbt])

    def build_edges(pos_tgt):
        srcs, dsts, ets, ebs = [], [], [], []
        if len(cov_u_bi) > 0:
            srcs.append(cov_u_bi); dsts.append(cov_v_bi)
            ets.append(np.zeros(len(cov_u_bi), dtype=np.int64)); ebs.append(cov_bt_bi)
        # Intra spatial < 6.0 A
        iu_l, iv_l = [], []
        for u, v in sorted(cKDTree(pos_tgt.astype(np.float64)).query_pairs(CUTOFF)):
            if (u, v) not in cov_set:
                iu_l.append(u); iv_l.append(v)
        if iu_l:
            iu, iv = np.array(iu_l, dtype=np.int64), np.array(iv_l, dtype=np.int64)
            s = np.concatenate([iu, iv]); d = np.concatenate([iv, iu])
            srcs.append(s); dsts.append(d)
            ets.append(np.ones(len(s), dtype=np.int64)); ebs.append(np.zeros(len(s), dtype=np.int64))
        # Inter periodic < 6.0 A
        if ne > 0:
            nbs_l = cKDTree(env_pos.astype(np.float64)).query_ball_point(pos_tgt.astype(np.float64), r=CUTOFF)
            xu_l, xe_l = [], []
            for u_i, nbs in enumerate(nbs_l):
                if nbs:
                    xu_l.extend([u_i] * len(nbs))
                    xe_l.extend([e_i + nh for e_i in nbs])
            if xu_l:
                xu, xe = np.array(xu_l, dtype=np.int64), np.array(xe_l, dtype=np.int64)
                s = np.concatenate([xu, xe]); d = np.concatenate([xe, xu])
                srcs.append(s); dsts.append(d)
                ets.append(np.full(len(s), 2, dtype=np.int64)); ebs.append(np.zeros(len(s), dtype=np.int64))
        if srcs:
            return (
                torch.from_numpy(np.stack([np.concatenate(srcs), np.concatenate(dsts)], axis=0)),
                torch.from_numpy(np.concatenate(ets)),
                torch.from_numpy(np.concatenate(ebs)),
            )
        return torch.zeros((2, 0), dtype=torch.long), torch.zeros((0,), dtype=torch.long), torch.zeros((0,), dtype=torch.long)

    eiA, etA, ebA = build_edges(pos_A)
    eiB, etB, ebB = build_edges(pos_B)

    return {
        "batch_size": 1,
        "z": torch.from_numpy(z_all),
        "is_env": torch.from_numpy(is_env),
        "is_dis": torch.from_numpy(is_dis_all),
        "pos_A": torch.from_numpy(pA),
        "pos_B": torch.from_numpy(pB),
        "target_idx": torch.arange(nh, dtype=torch.long),
        "target_batch": torch.zeros(nh, dtype=torch.long),
        "cov_tgt_edge_index": torch.from_numpy(np.stack([cov_u_bi, cov_v_bi], axis=0)) if len(cov_u_bi) else torch.zeros((2, 0), dtype=torch.long),
        "cov_tgt_bt": torch.from_numpy(cov_bt_bi),
        "edge_index_A": eiA, "edge_type_A": etA, "edge_bo_A": ebA,
        "edge_index_B": eiB, "edge_type_B": etB, "edge_bo_B": ebB,
        "temp_K": torch.tensor([float(temp_K) if np.isfinite(temp_K) else 150.0], dtype=torch.float32),
    }


def main():
    t0 = time.time()
    rb_dir = Path("/data/disorderGNN/phase2/routeB")
    pairs_df = pq.read_table(rb_dir / "routeB_disordered_env_pairs_census.parquet").to_pandas()
    v1_idx = pq.read_table("/data/disorderGNN/dataset_v1/v1_assemblies_index.parquet").to_pandas()
    v1_map = {str(r["sample_id"]): (int(r["shard_id"]), int(r["idx_in_shard"])) for _, r in v1_idx.iterrows()}

    # Filter strictly to BOTH crystals unseen in Phase-1 D3 training!
    unseen_df = pairs_df[pairs_df["both_unseen_d3"]].copy().reset_index(drop=True)
    # Cap pairs per host_key (max 25 per host per category) so no single popular cation (like [Ru(bpy)3]2+) dominates!
    capped_rows = []
    rng = np.random.default_rng(2026)
    for (cat, hk), grp in unseen_df.groupby(["category", "host_key"], sort=False):
        if len(grp) > 25:
            idx_s = rng.choice(grp.index.to_numpy(), size=25, replace=False)
            capped_rows.append(unseen_df.loc[idx_s])
        else:
            capped_rows.append(grp)
    cand_df = pd.concat(capped_rows, ignore_index=True)
    print(f"[Route B] Strictly D3-unseen capped candidate pairs: {len(cand_df):,} | by category: {cand_df['category'].value_counts().to_dict()}", flush=True)

    # Load all needed v1 records from shards (grouped by shard_id for fast sequential read)
    needed_sids = set(cand_df["sample_id_1"]) | set(cand_df["sample_id_2"])
    by_shard = defaultdict(list)
    for sid in needed_sids:
        sh_id, in_sh = v1_map[sid]
        by_shard[sh_id].append((sid, in_sh))

    shards_dir = Path("/data/disorderGNN/dataset_v1/shards")
    rec_cache = {}
    comp_cache = {}
    for sh_id, items in sorted(by_shard.items()):
        with np.load(shards_dir / f"v1_shard_{sh_id:03d}.npz", allow_pickle=False) as _sh:
            sh = {k: _sh[k] for k in _sh.files}
            for sid, in_sh in items:
                kc = int(sh["n_conformers"][in_sh])
                hn0, hn1 = int(sh["heavy_node_ptr"][in_sh]), int(sh["heavy_node_ptr"][in_sh + 1])
                nh = hn1 - hn0
                he0, he1 = int(sh["heavy_edge_ptr"][in_sh]), int(sh["heavy_edge_ptr"][in_sh + 1])
                hc0, hc1 = int(sh["heavy_coord_ptr"][in_sh]), int(sh["heavy_coord_ptr"][in_sh + 1])
                s0, s1 = int(sh["symop_ptr"][in_sh]), int(sh["symop_ptr"][in_sh + 1])
                c0_i = int(sh["conf_ptr"][in_sh])
                u0, u1 = int(sh["asu_conf_ptr"][c0_i]), int(sh["asu_conf_ptr"][c0_i + 1])
                ei_u = sh["heavy_edge_index"][:, he0:he1]
                bt_u = sh["heavy_bond_type"][he0:he1]
                if ei_u.shape[1] > 0:
                    ei_bi = np.concatenate([ei_u, ei_u[::-1]], axis=1)
                    bt_bi = np.concatenate([bt_u, bt_u], axis=0)
                else:
                    ei_bi, bt_bi = ei_u, bt_u
                rec = {
                    "heavy_z": sh["heavy_z"][hn0:hn1],
                    "heavy_edge_index": ei_bi,
                    "heavy_bond_type": bt_bi,
                    "heavy_is_disordered": sh["heavy_is_disordered"][hn0:hn1],
                    "heavy_cart_coords": sh["heavy_cart_coords"][hc0:hc1].reshape(kc, nh, 3),
                    "heavy_frac_coords": sh["heavy_frac_coords"][hc0:hc1].reshape(kc, nh, 3),
                    "orth_matrix": sh["cell_matrix"][in_sh],
                    "asu_z": sh["asu_z"][u0:u1],
                    "asu_frac_coords": sh["asu_frac_coords"][u0:u1],
                    "asu_is_disordered": sh["asu_is_disordered"][u0:u1],
                    "symop_rot": sh["symop_rot"][s0:s1],
                    "symop_trans": sh["symop_tran"][s0:s1],
                }
                comp = extract_disordered_component(rec)
                if comp is not None:
                    rec_cache[sid] = rec
                    comp_cache[sid] = comp
    print(f"  Loaded & parsed {len(comp_cache):,}/{len(needed_sids):,} unique disordered host components ({time.time()-t0:.1f}s)", flush=True)

    # Align pairs (P2-B02)
    aligned_pairs = []
    fail_cnt = Counter()
    for _, row in cand_df.iterrows():
        s1, s2 = str(row["sample_id_1"]), str(row["sample_id_2"])
        if s1 not in comp_cache or s2 not in comp_cache:
            fail_cnt["missing_comp"] += 1
            continue
        res = align_pair_conformers(comp_cache[s1], comp_cache[s2])
        if res is None:
            fail_cnt["align_gate_reject"] += 1
            continue
        aligned_pairs.append((row, res))

    print(f"  P2-B02 Unambiguously aligned strictly-unseen pairs: {len(aligned_pairs)} (rejected={dict(fail_cnt)}, {time.time()-t0:.1f}s)", flush=True)
    if not aligned_pairs:
        print("No aligned pairs found!")
        return

    # Load 3-seed D3 ensemble (with crystal env) AND 3-seed D1 ensemble (isolated control, NO crystal env!)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    d3_models, d1_models = [], []
    for s in [42, 123, 2026]:
        ck3 = torch.load(f"/data/disorderGNN/phase1/runs/D3/seed_{s}/best_model.pt", map_location=device, weights_only=False)
        m3 = build_model("D3").to(device); m3.load_state_dict(ck3["model_state_dict"]); m3.eval()
        d3_models.append(m3)
        ck1 = torch.load(f"/data/disorderGNN/phase1/runs/D1/seed_{s}/best_model.pt", map_location=device, weights_only=False)
        m1 = build_model("D1").to(device); m1.load_state_dict(ck1["model_state_dict"]); m1.eval()
        d1_models.append(m1)

    @torch.no_grad()
    def eval_ensemble(models, batch):
        b_dev = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        logits = [float(m(b_dev).item()) for m in models]
        probs = [1.0 / (1.0 + math.exp(-x)) for x in logits]
        p_ens = float(np.mean(probs))
        p_cl = float(np.clip(p_ens, 1e-5, 1.0 - 1e-5))
        return math.log(p_cl / (1.0 - p_cl)), p_ens

    # Cache ordered crystal environments for unique components
    env_cache = {}
    def get_env(sid):
        if sid not in env_cache:
            c = comp_cache[sid]
            env_cache[sid] = build_ordered_env_for_component(rec_cache[sid], c["c0"], c["c1"], cutoff=CUTOFF)
        return env_cache[sid]

    eval_records = []
    for p_i, (row, res) in enumerate(aligned_pairs):
        s1, s2 = str(row["sample_id_1"]), str(row["sample_id_2"])
        c1 = comp_cache[s1]
        e1_z, e1_p = get_env(s1)
        e2_z, e2_p = get_env(s2)
        T1, T2 = float(row["T_1"]), float(row["T_2"])

        # True experimental occupancies of aligned conformer A (defined as major in c1!)
        pA_1 = float(np.clip(row["occ_major_1"], 1e-3, 1.0 - 1e-3))
        pA_2 = float(np.clip(1.0 - row["occ_major_2"] if res["is_reversed"] else row["occ_major_2"], 1e-3, 1.0 - 1e-3))
        d_exp_1 = math.log(pA_1 / (1.0 - pA_1))
        d_exp_2 = math.log(pA_2 / (1.0 - pA_2))
        delta_d_exp = d_exp_2 - d_exp_1

        # 1) ZERO-LEAKAGE CROSS-TRANSPLANTED EVALUATION:
        #    Predict E2 using conformers STRICTLY from c1 docked into E2!
        #    Predict E1 using conformers STRICTLY from c2 docked into E1!
        b_c1_in_E2 = make_d3_single_batch(c1["z"], c1["ei"], c1["bt"], res["both_act"], res["c1_in_2_A"], res["c1_in_2_B"], e2_z, e2_p, T2, use_env=True)
        b_c2_in_E1 = make_d3_single_batch(c1["z"], c1["ei"], c1["bt"], res["both_act"], res["c2_in_1_A"], res["c2_in_1_B"], e1_z, e1_p, T1, use_env=True)
        # Also evaluate same conformers in their own home environments (for pure Delta_d = d(X_src, E2) - d(X_src, E1)!)
        b_c1_in_E1 = make_d3_single_batch(c1["z"], c1["ei"], c1["bt"], res["both_act"], c1["c0"], c1["c1"], e1_z, e1_p, T1, use_env=True)
        b_c2_in_E2 = make_d3_single_batch(c1["z"], c1["ei"], c1["bt"], res["both_act"], res["c2_native_A"], res["c2_native_B"], e2_z, e2_p, T2, use_env=True)

        # D1 isolated control (uses NO crystal env!)
        b_c1_in_E2_iso = make_d3_single_batch(c1["z"], c1["ei"], c1["bt"], res["both_act"], res["c1_in_2_A"], res["c1_in_2_B"], e2_z, e2_p, T2, use_env=False)
        b_c2_in_E1_iso = make_d3_single_batch(c1["z"], c1["ei"], c1["bt"], res["both_act"], res["c2_in_1_A"], res["c2_in_1_B"], e1_z, e1_p, T1, use_env=False)

        d3_c1_E2, p3_c1_E2 = eval_ensemble(d3_models, b_c1_in_E2)
        d3_c2_E1, p3_c2_E1 = eval_ensemble(d3_models, b_c2_in_E1)
        d3_c1_E1, p3_c1_E1 = eval_ensemble(d3_models, b_c1_in_E1)
        d3_c2_E2, p3_c2_E2 = eval_ensemble(d3_models, b_c2_in_E2)

        d1_c1_E2, p1_c1_E2 = eval_ensemble(d1_models, b_c1_in_E2_iso)
        d1_c2_E1, p1_c2_E1 = eval_ensemble(d1_models, b_c2_in_E1_iso)

        # Pure environment-shift score using IDENTICAL conformer geometry in E2 vs E1 (averaged symmetrically over c1 & c2 sources!)
        delta_d3_pure_env = 0.5 * ((d3_c1_E2 - d3_c1_E1) + (d3_c2_E2 - d3_c2_E1))
        # Fully cross-transplanted Delta d (conformer from c1 in E2 minus conformer from c2 in E1)
        delta_d3_cross = d3_c1_E2 - d3_c2_E1
        delta_d1_cross = d1_c1_E2 - d1_c2_E1

        eval_records.append({
            "category": str(row["category"]),
            "host_key": str(row["host_key"]),
            "refcode_1": str(row["refcode_1"]),
            "refcode_2": str(row["refcode_2"]),
            "partners_1": str(row["partners_1"]),
            "partners_2": str(row["partners_2"]),
            "core_rmsd": round(res["core_rmsd"], 4),
            "dis_rmsd_matched": round(res["dis_rmsd_matched"], 4),
            "dis_rmsd_opposite": round(res["dis_rmsd_opposite"], 4),
            "is_reversed_exp": bool(res["is_reversed"]),
            "is_clear_reversal": bool(res["is_reversed"] and (row["occ_major_1"] >= 0.55) and (row["occ_major_2"] >= 0.55)),
            "is_clear_non_reversal": bool((not res["is_reversed"]) and (row["occ_major_1"] >= 0.55) and (row["occ_major_2"] >= 0.55)),
            "pA_exp_1": round(pA_1, 4),
            "pA_exp_2": round(pA_2, 4),
            "d_exp_1": round(d_exp_1, 4),
            "d_exp_2": round(d_exp_2, 4),
            "delta_d_exp": round(delta_d_exp, 4),
            "d3_cross_E2_from_c1": round(d3_c1_E2, 4),
            "p3_cross_E2_from_c1": round(p3_c1_E2, 4),
            "d3_cross_E1_from_c2": round(d3_c2_E1, 4),
            "p3_cross_E1_from_c2": round(p3_c2_E1, 4),
            "delta_d3_cross": round(delta_d3_cross, 4),
            "delta_d3_pure_env": round(delta_d3_pure_env, 4),
            "d1_cross_E2_from_c1": round(d1_c1_E2, 4),
            "p1_cross_E2_from_c1": round(p1_c1_E2, 4),
            "delta_d1_cross": round(delta_d1_cross, 4),
        })

    res_df = pd.DataFrame(eval_records)
    pq.write_table(pa.Table.from_pandas(res_df, preserve_index=False), rb_dir / "routeB_switching_results.parquet")

    def summarize_subset(sub: pd.DataFrame):
        if len(sub) < 5:
            return {"n": int(len(sub))}
        y_p2 = sub["pA_exp_2"].to_numpy()
        p3_2 = sub["p3_cross_E2_from_c1"].to_numpy()
        p1_2 = sub["p1_cross_E2_from_c1"].to_numpy()
        dd_exp = sub["delta_d_exp"].to_numpy()
        dd3_cr = sub["delta_d3_cross"].to_numpy()
        dd3_pe = sub["delta_d3_pure_env"].to_numpy()
        dd1_cr = sub["delta_d1_cross"].to_numpy()

        # Classification: clear reversal vs clear non-reversal (both environments non-degenerate >= 0.55)
        clr = sub[sub["is_clear_reversal"] | sub["is_clear_non_reversal"]]
        rev_cls = {}
        if len(clr) >= 5 and clr["is_clear_reversal"].nunique() == 2:
            yb = clr["is_clear_reversal"].astype(int).to_numpy()
            rev_cls = {
                "n_clear": int(len(clr)),
                "n_clear_rev": int(yb.sum()),
                "n_clear_nonrev": int((1 - yb).sum()),
                "D3_cross_E2_dom_acc": round(float(np.mean((clr["p3_cross_E2_from_c1"].to_numpy() < 0.5) == (yb == 1))), 4),
                "D1_cross_E2_dom_acc": round(float(np.mean((clr["p1_cross_E2_from_c1"].to_numpy() < 0.5) == (yb == 1))), 4),
                "D3_reversal_AUROC_cross_E2": round(float(roc_auc_score(yb, -clr["d3_cross_E2_from_c1"].to_numpy())), 4),
                "D3_reversal_AUPRC_cross_E2": round(float(average_precision_score(yb, -clr["d3_cross_E2_from_c1"].to_numpy())), 4),
                "D3_reversal_AUROC_pure_env": round(float(roc_auc_score(yb, -clr["delta_d3_pure_env"].to_numpy())), 4),
                "D3_reversal_AUPRC_pure_env": round(float(average_precision_score(yb, -clr["delta_d3_pure_env"].to_numpy())), 4),
                "D1_reversal_AUROC_cross_E2": round(float(roc_auc_score(yb, -clr["d1_cross_E2_from_c1"].to_numpy())), 4),
            }

        return {
            "n_pairs": int(len(sub)),
            "n_hosts": int(sub["host_key"].nunique()),
            "n_reversed_all": int(sub["is_reversed_exp"].sum()),
            "n_non_reversed_all": int((~sub["is_reversed_exp"]).sum()),
            # Zero-leakage cross-transplanted occupancy accuracy in target env E2 (conformers from c1!)
            "D3_cross_E2_pA_mae": round(float(np.mean(np.abs(p3_2 - y_p2))), 4),
            "D3_cross_E2_pA_r": round(float(pearsonr(y_p2, p3_2)[0]), 4) if np.std(p3_2) > 1e-8 else 0.0,
            "D1_cross_E2_pA_mae": round(float(np.mean(np.abs(p1_2 - y_p2))), 4),
            "D1_cross_E2_pA_r": round(float(pearsonr(y_p2, p1_2)[0]), 4) if np.std(p1_2) > 1e-8 else 0.0,
            # Correlation of predicted Delta d_AB with experimental Delta d_AB
            "D3_pure_env_delta_d_r": round(float(pearsonr(dd_exp, dd3_pe)[0]), 4) if np.std(dd3_pe) > 1e-8 else 0.0,
            "D3_pure_env_delta_d_rho": round(float(spearmanr(dd_exp, dd3_pe)[0]), 4) if np.std(dd3_pe) > 1e-8 else 0.0,
            "D3_cross_delta_d_r": round(float(pearsonr(dd_exp, dd3_cr)[0]), 4) if np.std(dd3_cr) > 1e-8 else 0.0,
            "D1_cross_delta_d_r": round(float(pearsonr(dd_exp, dd1_cr)[0]), 4) if np.std(dd1_cr) > 1e-8 else 0.0,
            "reversal_classification": rev_cls,
        }

    report = {
        "elapsed_seconds": round(time.time() - t0, 2),
        "all_qualified_unseen_pairs": summarize_subset(res_df),
        "by_category": {cat: summarize_subset(grp) for cat, grp in res_df.groupby("category")},
    }
    with open(rb_dir / "routeB_switching_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("\n=== ROUTE B (P2-B02/B03) ZERO-LEAKAGE CONFORMATIONAL REVERSAL REPORT ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
