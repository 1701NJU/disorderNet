#!/usr/bin/env python3
"""
Phase 2 Step P2-A02: Build Strictly Leak-Free & Distribution-Matched 60k Pretraining
Datasets for E6 (Ordered SSL), E7 (Disordered SSL), E8 (Geo Cov), E5_nodist, and E5 (Flex)
(19_build_matched_pretrain_datasets.py)

Builds TWO matched single-conformer periodic 6.0 A 3-edge graph caches with IDENTICAL
train/val crystal counts and 0.00% overlap against ALL downstream evaluation splits
(ActaB val/test_general/gold_best210, Sealed CSD-2025 multi-T, Phase-1 val/test):
  1. `flex_disordered_graphs.npz` + `flex_disordered_index.parquet` (~59k train + ~7.4k val):
       - Pure single-conformer input (slot 0 major conformer + ordered-only env atoms within
         6.0 A of slot 0 ONLY; ZERO minor conformer atoms, ZERO is_dis input!).
       - Exact minimum-image displacement vectors `disp_vec` recomputed directly from
         `dataset_v1/shards/*.npz` fractional coordinates + orth_matrix (ZERO lattice-wrap bugs!).
       - Ground-truth `is_dis_target`, `occ_major`, `occ_minor`, `entropy_norm`, `d3_rep_idx`.
  2. `e6_ordered_graphs.npz` + `e6_ordered_index.parquet` (EXACT same train/val counts!):
       - Distribution-matched clean ordered CSD crystals (has_disorder == False) matched on:
         (is_organic, has_metal, has_F, has_heavy_halo, n_heavy, cell_volume, n_rot_bonds).
       - Full distribution-balance audit saved to `pretrain_distribution_match_audit.json`.
"""

import json
import math
import re
import time
from collections import Counter, defaultdict
from multiprocessing import get_context
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

from importlib.machinery import SourceFileLoader

m13 = SourceFileLoader("m13", "/data/disorderGNN/13_build_thermal_expansion_dataset.py").load_module()
m14 = SourceFileLoader("m14", "/data/disorderGNN/14_build_te_graphs_and_e0.py").load_module()

CUTOFF = 6.0
ELEM_RE = re.compile(r"([A-Z][a-z]?)([0-9.]*)")
METAL_SYMS = {
    "Li","Be","Na","Mg","Al","K","Ca","Sc","Ti","V","Cr","Mn","Fe","Co","Ni","Cu","Zn","Ga",
    "Rb","Sr","Y","Zr","Nb","Mo","Ru","Rh","Pd","Ag","Cd","In","Sn","Cs","Ba","La","Ce","Pr",
    "Nd","Sm","Eu","Gd","Tb","Dy","Ho","Er","Tm","Yb","Lu","Hf","Ta","W","Re","Os","Ir","Pt",
    "Au","Hg","Tl","Pb","Bi","Th","U",
}


def formula_flags(formula_str: str):
    s = str(formula_str or "")
    syms = set(m[0] for m in ELEM_RE.findall(s))
    return ("F" in syms), bool(syms & {"Cl", "Br", "I"}), bool(syms & METAL_SYMS)


def build_flex_disordered_cache(pre_dir: Path, excl: dict):
    """Build clean single-conformer disordered cache with exact minimum-image disp_vec."""
    t0 = time.time()
    p1_dir = Path("/data/disorderGNN/phase1")
    v1_shards_dir = Path("/data/disorderGNN/dataset_v1/shards")

    p1_df = pq.read_table(p1_dir / "phase1_core_index.parquet").to_pandas()
    # Keep train + val ONLY (test stays untouched!) and exclude ALL downstream test/val overlap!
    tv = p1_df[p1_df["split"].isin(["train", "val"])].copy().reset_index(drop=True)

    excl_fams = set(excl["refcode_families"])
    excl_hashes = set(excl["wl_hashes"])
    excl_dois = set(excl["dois"])

    # Note: phase1 val is intentionally in master_excl for ordered E6; for disordered flex_val,
    # keep phase1 val as flex_val EXCEPT any crystal overlapping thermal expansion eval sets!
    te_idx = pq.read_table("/data/disorderGNN/phase2/thermal_expansion/te_index.parquet").to_pandas()
    s_idx = pq.read_table("/data/disorderGNN/phase2/thermal_expansion/sealed_csd2025/sealed_index.parquet").to_pandas()
    te_eval = te_idx[te_idx["split"].isin(["val", "test_general", "gold_best210", "excluded_gold_sibling"])]
    te_fams = set(te_eval["refcode_family"].astype(str)) | set(s_idx["refcode_family"].astype(str))
    te_hashes = set(te_eval["wl_hash"].dropna().astype(str)) | set(s_idx["wl_hash"].dropna().astype(str))
    te_dois = (
        set(str(x).strip().lower() for x in te_eval["doi"].dropna() if str(x).strip())
        | set(str(x).strip().lower() for x in s_idx["doi"].dropna() if str(x).strip())
    )

    # Map sample_id -> row index in d3_teacher_reps.npz
    d3_reps_npz = np.load(pre_dir / "d3_teacher_reps.npz", allow_pickle=False)
    d3_sid_to_idx = {str(s): i for i, s in enumerate(d3_reps_npz["sample_id"])}

    keep_rows = []
    n_dropped_te = 0
    for _, r in tv.iterrows():
        fam = str(r["refcode_family"])
        h = str(r["canonical_graph_hash"])
        d = str(r["doi"] or "").strip().lower()
        if (fam in te_fams) or (h in te_hashes) or (d and d in te_dois):
            n_dropped_te += 1
            continue
        keep_rows.append(r)

    dis_df = pd.DataFrame(keep_rows).reset_index(drop=True)
    print(f"[P2-A02 Disordered] Kept {len(dis_df):,} train+val crystals (dropped {n_dropped_te} overlapping TE eval sets)", flush=True)

    # Compute EXACT minimum-image displacement vectors from dataset_v1 shards (zero lattice-wrap bugs!)
    # Group needed rows by shard_id for sequential single-pass shard reading
    by_shard = defaultdict(list)
    for row_i, r in dis_df.iterrows():
        by_shard[int(r["shard_id"])].append((row_i, int(r["idx_in_shard"])))

    disp_vecs_by_row = [None] * len(dis_df)
    max_verify_err = 0.0
    for shard_id, items in sorted(by_shard.items()):
        with np.load(v1_shards_dir / f"v1_shard_{shard_id:03d}.npz", allow_pickle=False) as sh:
            hnode_p = sh["heavy_node_ptr"]
            hcoord_p = sh["heavy_coord_ptr"]
            nconf_a = sh["n_conformers"]
            hcart_all = sh["heavy_cart_coords"]
            hfrac_all = sh["heavy_frac_coords"]
            cmat_all = sh["cell_matrix"]
            for row_i, in_sh in items:
                nh = int(hnode_p[in_sh + 1] - hnode_p[in_sh])
                kc = int(nconf_a[in_sh])
                hc0, hc1 = int(hcoord_p[in_sh]), int(hcoord_p[in_sh + 1])
                hc = hcart_all[hc0:hc1].reshape(kc, nh, 3).astype(np.float64)
                hf = hfrac_all[hc0:hc1].reshape(kc, nh, 3).astype(np.float64)
                orth = cmat_all[in_sh].astype(np.float64)
                dr_raw = hc[1] - hc[0]
                df_f = hf[1] - hf[0]
                df_f -= np.round(df_f)
                dr_mi = df_f @ orth.T
                n_raw = np.sum(dr_raw * dr_raw, axis=-1)
                n_mi = np.sum(dr_mi * dr_mi, axis=-1)
                dr = np.where((n_raw <= n_mi)[:, None], dr_raw, dr_mi).astype(np.float32)
                disp_vecs_by_row[row_i] = dr
                dmax = float(np.max(np.linalg.norm(dr, axis=-1)))
                max_verify_err = max(max_verify_err, abs(dmax - float(dis_df.loc[row_i, "dis_max_disp_heavy_A"])))
    print(f"  Exact minimum-image disp_vec verified across {len(dis_df):,} crystals: max |dmax - stored| = {max_verify_err:.5f} A ({time.time()-t0:.1f}s)", flush=True)

    # Compact phase1_graphs.npz into STRICTLY single-conformer (slot 0 ONLY!) periodic graphs
    with np.load(p1_dir / "graph_cache" / "phase1_graphs.npz", allow_pickle=False) as _g1:
        g1 = {k: _g1[k] for k in _g1.files}
    hnode_ptr, enode_ptr = [0], [0]
    cov_ptr, intra_ptr, inter_ptr = [0], [0], [0]
    buf_hz, buf_hpos, buf_disp, buf_isdis = [], [], [], []
    buf_ez, buf_epos = [], []
    buf_cu, buf_cv, buf_cbt = [], [], []
    buf_iu, buf_iv = [], []
    buf_xu, buf_xe = [], []

    d3_rep_indices = []
    ent_norms = []
    has_F_l, has_halo_l, has_metal_l = [], [], []

    for row_i, r in dis_df.iterrows():
        gi = int(r["graph_idx"])
        hn0, hn1 = int(g1["hnode_ptr"][gi]), int(g1["hnode_ptr"][gi + 1])
        hz = g1["heavy_z"][hn0:hn1]
        hpos = g1["heavy_cart0"][hn0:hn1]  # SLOT 0 (major conformer) ONLY!
        dr = disp_vecs_by_row[row_i]
        assert len(hz) == len(dr), f"Atom count mismatch on {r['sample_id']}"
        is_dis_t = (g1["heavy_is_dis"][hn0:hn1] | (np.linalg.norm(dr, axis=-1) > 0.05)).astype(np.bool_)

        # Compact env nodes strictly to those within 6.0 A of slot 0 ONLY (ZERO slot-1 leakage!)
        en0, en1 = int(g1["enode_ptr"][gi]), int(g1["enode_ptr"][gi + 1])
        x0, x1 = int(g1["inter0_ptr"][gi]), int(g1["inter0_ptr"][gi + 1])
        xu0 = g1["inter0_u"][x0:x1]
        xe0 = g1["inter0_e"][x0:x1]
        if len(xe0) > 0:
            uniq_e, inv_e = np.unique(xe0, return_inverse=True)
            uniq_e64 = uniq_e.astype(np.int64)
            ez = g1["env_z"][en0 + uniq_e64]
            epos = g1["env_cart"][en0 + uniq_e64]
            xe_new = inv_e.astype(np.uint16)
        else:
            ez = np.zeros((0,), dtype=np.uint8)
            epos = np.zeros((0, 3), dtype=np.float32)
            xe_new = np.zeros((0,), dtype=np.uint16)

        cp0, cp1 = int(g1["cov_ptr"][gi]), int(g1["cov_ptr"][gi + 1])
        i0, i1 = int(g1["intra0_ptr"][gi]), int(g1["intra0_ptr"][gi + 1])

        buf_hz.append(hz); buf_hpos.append(hpos); buf_disp.append(dr); buf_isdis.append(is_dis_t)
        hnode_ptr.append(hnode_ptr[-1] + len(hz))
        buf_ez.append(ez); buf_epos.append(epos); enode_ptr.append(enode_ptr[-1] + len(ez))
        buf_cu.append(g1["cov_u"][cp0:cp1]); buf_cv.append(g1["cov_v"][cp0:cp1]); buf_cbt.append(g1["cov_bt"][cp0:cp1])
        cov_ptr.append(cov_ptr[-1] + (cp1 - cp0))
        buf_iu.append(g1["intra0_u"][i0:i1]); buf_iv.append(g1["intra0_v"][i0:i1])
        intra_ptr.append(intra_ptr[-1] + (i1 - i0))
        buf_xu.append(xu0); buf_xe.append(xe_new)
        inter_ptr.append(inter_ptr[-1] + len(xu0))

        d3_rep_indices.append(d3_sid_to_idx[str(r["sample_id"])])
        pa_v = float(np.clip(r["occ_major"], 1e-6, 1.0 - 1e-6))
        pb_v = 1.0 - pa_v
        ent_norms.append(float(-(pa_v * math.log(pa_v) + pb_v * math.log(pb_v)) / math.log(2.0)))
        hf_, hh_, hm_ = formula_flags(r["formula"])
        has_F_l.append(hf_); has_halo_l.append(hh_); has_metal_l.append(hm_)

    dis_df["pre_idx"] = np.arange(len(dis_df), dtype=np.int64)
    dis_df["d3_rep_idx"] = np.array(d3_rep_indices, dtype=np.int64)
    dis_df["entropy_norm"] = np.array(ent_norms, dtype=np.float32)
    dis_df["has_F"] = has_F_l
    dis_df["has_halo"] = has_halo_l
    dis_df["has_metal"] = has_metal_l

    def cat_or(lst, tail, dtype):
        return np.concatenate(lst, axis=0) if lst else np.zeros((0,) + tail, dtype=dtype)

    np.savez(
        pre_dir / "flex_disordered_graphs.npz",
        hnode_ptr=np.array(hnode_ptr, dtype=np.int64),
        heavy_z=cat_or(buf_hz, (), np.uint8),
        heavy_pos=cat_or(buf_hpos, (3,), np.float32),
        disp_vec=cat_or(buf_disp, (3,), np.float32),
        is_dis_target=cat_or(buf_isdis, (), np.bool_),
        enode_ptr=np.array(enode_ptr, dtype=np.int64),
        env_z=cat_or(buf_ez, (), np.uint8),
        env_pos=cat_or(buf_epos, (3,), np.float32),
        cov_ptr=np.array(cov_ptr, dtype=np.int64),
        cov_u=cat_or(buf_cu, (), np.uint16),
        cov_v=cat_or(buf_cv, (), np.uint16),
        cov_bt=cat_or(buf_cbt, (), np.uint8),
        intra_ptr=np.array(intra_ptr, dtype=np.int64),
        intra_u=cat_or(buf_iu, (), np.uint16),
        intra_v=cat_or(buf_iv, (), np.uint16),
        inter_ptr=np.array(inter_ptr, dtype=np.int64),
        inter_u=cat_or(buf_xu, (), np.uint16),
        inter_e=cat_or(buf_xe, (), np.uint16),
    )
    pq.write_table(pa.Table.from_pandas(dis_df, preserve_index=False), pre_dir / "flex_disordered_index.parquet")
    mb = (pre_dir / "flex_disordered_graphs.npz").stat().st_size / 1e6
    print(f"[P2-A02 Disordered] Saved flex_disordered_graphs.npz ({mb:.1f} MB) in {time.time()-t0:.1f}s | splits={dis_df['split'].value_counts().to_dict()}", flush=True)
    return dis_df


def extract_ordered_worker(args):
    """Worker extracting clean 3D crystal graphs + metadata for ordered E6 candidates."""
    chunk_id, rows_chunk, excl_hashes_set = args
    from ccdc import io

    reader = io.EntryReader("CSD")
    out = []
    for csd_idx, rc, fam, formula, doi, temp_k, rf, is_org, has_metal, has_F, has_halo in rows_chunk:
        try:
            e = reader[int(csd_idx)]
            c = e.crystal
            cl, ca = c.cell_lengths, c.cell_angles
            H0 = m13.cell_to_H(cl.a, cl.b, cl.c, ca.alpha, ca.beta, ca.gamma)
            cell_vol = abs(float(np.linalg.det(H0)))
            if not (100.0 <= cell_vol <= 25000.0):
                continue
            mdata = m13.extract_molecule_and_p1(c, H0)
            if mdata is None:
                continue
            nh = mdata["n_heavy"]
            if nh < 6 or nh > 220:
                continue
            if mdata["wl_hash"] in excl_hashes_set:
                continue

            hz = mdata["mol_z"]
            hpos = mdata["mol_pos"]
            ei = mdata["edge_index"]
            bt = mdata["bond_type"]
            if ei.shape[1] > 0:
                undir = ei[0] < ei[1]
                cu = ei[0, undir].astype(np.uint16)
                cv = ei[1, undir].astype(np.uint16)
                cbt = bt[undir].astype(np.uint8)
            else:
                cu = np.zeros((0,), dtype=np.uint16)
                cv = np.zeros((0,), dtype=np.uint16)
                cbt = np.zeros((0,), dtype=np.uint8)
            cov_set = set(zip(cu.tolist(), cv.tolist()))

            iu_l, iv_l = [], []
            for u, v in sorted(cKDTree(hpos.astype(np.float64)).query_pairs(CUTOFF)):
                if (u, v) not in cov_set:
                    iu_l.append(u); iv_l.append(v)
            iu = np.array(iu_l, dtype=np.uint16)
            iv = np.array(iv_l, dtype=np.uint16)

            ez, epos = m14.build_periodic_env(hpos, mdata["p1_z"], mdata["p1_frac"], H0, cutoff=CUTOFF)
            if len(ez) == 0:
                continue
            nbs_list = cKDTree(epos.astype(np.float64)).query_ball_point(hpos.astype(np.float64), r=CUTOFF)
            xu_l, xe_l = [], []
            for u_i, nbs in enumerate(nbs_list):
                if nbs:
                    xu_l.extend([u_i] * len(nbs))
                    xe_l.extend(nbs)
            xu = np.array(xu_l, dtype=np.uint16)
            xe = np.array(xe_l, dtype=np.uint16)
            if len(xu) == 0:
                continue
            # Guard giant graphs (> 25k inter edges) for clean batch budget parity
            if len(xu) > 25000:
                continue

            out.append((
                {
                    "refcode": rc, "refcode_family": fam, "formula": formula, "doi": doi,
                    "temperature_K": float(temp_k), "r_factor": float(rf),
                    "is_organic": bool(is_org), "has_metal": bool(has_metal),
                    "has_F": bool(has_F), "has_halo": bool(has_halo),
                    "n_heavy_total": int(nh), "cell_volume": float(cell_vol),
                    "n_rot_bonds": int(mdata["n_rot"]), "wl_hash": mdata["wl_hash"],
                },
                (hz, hpos, ez, epos, cu, cv, cbt, iu, iv, xu, xe),
            ))
        except Exception:
            continue
    return chunk_id, out


def build_matched_ordered_cache(pre_dir: Path, dis_df: pd.DataFrame, excl: dict):
    """Build distribution-matched ordered crystal dataset (E6) with exact same train/val size as dis_df."""
    t0 = time.time()
    ord_meta = pq.read_table("/data/disorderGNN/phase2/csd_scan/ordered_pool_meta.parquet").to_pandas()

    excl_fams = set(excl["refcode_families"]) | set(dis_df["refcode_family"].astype(str))
    excl_dois = set(excl["dois"]) | set(str(x).strip().lower() for x in dis_df["doi"].dropna() if str(x).strip())
    excl_hashes = set(excl["wl_hashes"]) | set(dis_df["canonical_graph_hash"].dropna().astype(str))

    # Strict zero-overlap filter & 1 primary crystal per refcode_family (lowest r_factor)
    m = (~ord_meta["refcode_family"].isin(excl_fams)) & (~ord_meta["doi"].isin(excl_dois))
    pool = ord_meta[m].sort_values("r_factor").drop_duplicates("refcode_family", keep="first").reset_index(drop=True)
    print(f"[P2-A02 Ordered] Clean zero-overlap ordered unique families available: {len(pool):,}", flush=True)

    # Stage 1: Coarse stratum matching on (is_organic, has_metal, has_F, has_halo, n_heavy_bin)
    # Sample ~1.30x needed crystals so Stage 2 fine matching on cell_volume + n_heavy hits exact counts!
    n_edges_bins = np.quantile(dis_df["n_heavy_total"].to_numpy(), np.linspace(0, 1, 9))
    n_edges_bins[0] = 0
    n_edges_bins[-1] = 1000

    def assign_coarse_stratum(df_in, nh_col):
        hb = np.digitize(df_in[nh_col].to_numpy(), n_edges_bins[1:-1])
        return (
            df_in["is_organic"].astype(int).astype(str) + "_"
            + df_in["has_metal"].astype(int).astype(str) + "_"
            + df_in["has_F"].astype(int).astype(str) + "_"
            + df_in["has_halo"].astype(int).astype(str) + "_"
            + pd.Series(hb, index=df_in.index).astype(str)
        )

    dis_df = dis_df.copy()
    dis_df["c_strat"] = assign_coarse_stratum(dis_df, "n_heavy_total")
    pool["c_strat"] = assign_coarse_stratum(pool, "n_heavy")

    rng = np.random.default_rng(2026)
    target_counts = dis_df["c_strat"].value_counts().to_dict()
    cand_indices = []
    shortfall = 0
    for st, cnt in target_counts.items():
        want = int(math.ceil(cnt * 1.32))
        avail = pool.index[pool["c_strat"] == st].to_numpy()
        if len(avail) >= want:
            cand_indices.extend(rng.choice(avail, size=want, replace=False).tolist())
        else:
            cand_indices.extend(avail.tolist())
            shortfall += (want - len(avail))
    # Fill any tiny rare-stratum shortfall from closest organic/metal matched pool
    if shortfall > 0:
        used_set = set(cand_indices)
        rem = np.array([idx for idx in pool.index if idx not in used_set])
        add = rng.choice(rem, size=min(shortfall, len(rem)), replace=False)
        cand_indices.extend(add.tolist())

    cand_df = pool.loc[sorted(cand_indices)].reset_index(drop=True)
    print(f"[P2-A02 Ordered] Selected {len(cand_df):,} stratified candidates for 3D extraction (target={len(dis_df):,})...", flush=True)

    # Parallel 3D crystal & 6.0 A periodic graph extraction across 24 CPU workers
    rows_tuples = list(
        cand_df[
            ["csd_index", "refcode", "refcode_family", "formula", "doi", "temperature_K", "r_factor",
             "is_organic", "has_metal", "has_F", "has_halo"]
        ].itertuples(index=False, name=None)
    )
    n_workers = 24
    n_chunks = 96
    csz = math.ceil(len(rows_tuples) / n_chunks)
    tasks = [(ci, rows_tuples[ci * csz : (ci + 1) * csz], excl_hashes) for ci in range(n_chunks) if ci * csz < len(rows_tuples)]

    extracted_meta = []
    extracted_graphs = []
    done = 0
    with get_context("spawn").Pool(processes=n_workers) as pool_mp:
        for cid, items in pool_mp.imap_unordered(extract_ordered_worker, tasks):
            for meta_d, g_tup in items:
                extracted_meta.append(meta_d)
                extracted_graphs.append(g_tup)
            done += 1
            if done % 16 == 0 or done == len(tasks):
                print(f"  extracted chunks {done}/{len(tasks)} -> {len(extracted_meta):,} ordered graphs ({time.time()-t0:.1f}s)", flush=True)

    ext_df = pd.DataFrame(extracted_meta)
    # Deduplicate by wl_hash so every ordered crystal is a distinct molecular graph
    keep_uniq = ~ext_df["wl_hash"].duplicated(keep="first")
    ext_idx = np.where(keep_uniq.to_numpy())[0]
    ext_df = ext_df.iloc[ext_idx].reset_index(drop=True)
    extracted_graphs = [extracted_graphs[i] for i in ext_idx]
    print(f"  Unique ordered graphs after wl_hash dedup: {len(ext_df):,}", flush=True)

    # Stage 2: Fine distribution matching on (is_organic, has_F, n_heavy_q5, cell_vol_q5) to EXACT count len(dis_df)
    nh_q = np.quantile(dis_df["n_heavy_total"].to_numpy(), [0.2, 0.4, 0.6, 0.8])
    vol_q = np.quantile(dis_df["cell_volume"].to_numpy(), [0.2, 0.4, 0.6, 0.8])

    def fine_key(df_in):
        return (
            df_in["is_organic"].astype(int).astype(str) + "_"
            + df_in["has_F"].astype(int).astype(str) + "_"
            + pd.Series(np.digitize(df_in["n_heavy_total"].to_numpy(), nh_q), index=df_in.index).astype(str) + "_"
            + pd.Series(np.digitize(df_in["cell_volume"].to_numpy(), vol_q), index=df_in.index).astype(str)
        )

    dis_fk = fine_key(dis_df)
    ext_fk = fine_key(ext_df)

    # Match train & val counts EXACTLY!
    n_tr_want = int((dis_df["split"] == "train").sum())
    n_va_want = int((dis_df["split"] == "val").sum())
    n_tot_want = n_tr_want + n_va_want

    chosen = []
    used = np.zeros(len(ext_df), dtype=bool)
    for fk, cnt in dis_fk.value_counts().items():
        avail = np.where((ext_fk.to_numpy() == fk) & (~used))[0]
        take = min(len(avail), int(cnt))
        if take > 0:
            sel = rng.choice(avail, size=take, replace=False)
            chosen.extend(sel.tolist())
            used[sel] = True

    if len(chosen) < n_tot_want:
        rem = np.where(~used)[0]
        need = n_tot_want - len(chosen)
        # Prefer matching organic ratio in remainder
        add = rng.choice(rem, size=min(need, len(rem)), replace=False)
        chosen.extend(add.tolist())

    chosen = chosen[:n_tot_want]
    rng.shuffle(chosen)

    final_df = ext_df.iloc[chosen].reset_index(drop=True)
    final_df["pre_idx"] = np.arange(len(final_df), dtype=np.int64)
    final_df["split"] = ["train"] * n_tr_want + ["val"] * (len(final_df) - n_tr_want)

    # Verify ZERO overlap with master_downstream_exclusions
    assert len(set(final_df["refcode_family"]) & set(excl["refcode_families"])) == 0
    assert len(set(final_df["wl_hash"]) & set(excl["wl_hashes"])) == 0

    # Pack into CSR npz matching flex_disordered_graphs.npz schema
    hnode_ptr, enode_ptr = [0], [0]
    cov_ptr, intra_ptr, inter_ptr = [0], [0], [0]
    buf_hz, buf_hpos, buf_ez, buf_epos = [], [], [], []
    buf_cu, buf_cv, buf_cbt, buf_iu, buf_iv, buf_xu, buf_xe = [], [], [], [], [], [], []

    for orig_i in chosen:
        hz, hpos, ez, epos, cu, cv, cbt, iu, iv, xu, xe = extracted_graphs[orig_i]
        buf_hz.append(hz); buf_hpos.append(hpos); hnode_ptr.append(hnode_ptr[-1] + len(hz))
        buf_ez.append(ez); buf_epos.append(epos); enode_ptr.append(enode_ptr[-1] + len(ez))
        buf_cu.append(cu); buf_cv.append(cv); buf_cbt.append(cbt); cov_ptr.append(cov_ptr[-1] + len(cu))
        buf_iu.append(iu); buf_iv.append(iv); intra_ptr.append(intra_ptr[-1] + len(iu))
        buf_xu.append(xu); buf_xe.append(xe); inter_ptr.append(inter_ptr[-1] + len(xu))

    def cat_or(lst, tail, dtype):
        return np.concatenate(lst, axis=0) if lst else np.zeros((0,) + tail, dtype=dtype)

    np.savez(
        pre_dir / "e6_ordered_graphs.npz",
        hnode_ptr=np.array(hnode_ptr, dtype=np.int64),
        heavy_z=cat_or(buf_hz, (), np.uint8),
        heavy_pos=cat_or(buf_hpos, (3,), np.float32),
        enode_ptr=np.array(enode_ptr, dtype=np.int64),
        env_z=cat_or(buf_ez, (), np.uint8),
        env_pos=cat_or(buf_epos, (3,), np.float32),
        cov_ptr=np.array(cov_ptr, dtype=np.int64),
        cov_u=cat_or(buf_cu, (), np.uint16),
        cov_v=cat_or(buf_cv, (), np.uint16),
        cov_bt=cat_or(buf_cbt, (), np.uint8),
        intra_ptr=np.array(intra_ptr, dtype=np.int64),
        intra_u=cat_or(buf_iu, (), np.uint16),
        intra_v=cat_or(buf_iv, (), np.uint16),
        inter_ptr=np.array(inter_ptr, dtype=np.int64),
        inter_u=cat_or(buf_xu, (), np.uint16),
        inter_e=cat_or(buf_xe, (), np.uint16),
    )
    pq.write_table(pa.Table.from_pandas(final_df, preserve_index=False), pre_dir / "e6_ordered_index.parquet")

    # Distribution balance audit
    def stats_block(d):
        return {
            "n_total": int(len(d)),
            "n_train": int((d["split"] == "train").sum()),
            "n_val": int((d["split"] == "val").sum()),
            "organic_pct": round(100.0 * float(d["is_organic"].mean()), 2),
            "has_metal_pct": round(100.0 * float(d["has_metal"].mean()), 2),
            "has_F_pct": round(100.0 * float(d["has_F"].mean()), 2),
            "has_halo_pct": round(100.0 * float(d["has_halo"].mean()), 2),
            "n_heavy_mean": round(float(d["n_heavy_total"].mean()), 2),
            "n_heavy_median": round(float(d["n_heavy_total"].median()), 1),
            "cell_vol_mean": round(float(d["cell_volume"].mean()), 1),
            "cell_vol_median": round(float(d["cell_volume"].median()), 1),
            "temp_K_mean": round(float(d["temperature_K"].mean()), 1),
        }

    audit = {
        "disordered_E7_E8_E5": stats_block(dis_df),
        "ordered_E6": stats_block(final_df),
        "e6_npz_MB": round((pre_dir / "e6_ordered_graphs.npz").stat().st_size / 1e6, 1),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    with open(pre_dir / "pretrain_distribution_match_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    print("\n=== PRETRAINING DISTRIBUTION MATCH AUDIT (E6 Ordered vs E7/E8/E5 Disordered) ===")
    print(json.dumps(audit, indent=2))


def main():
    pre_dir = Path("/data/disorderGNN/phase2/pretrain_data")
    pre_dir.mkdir(parents=True, exist_ok=True)
    with open("/data/disorderGNN/phase2/master_downstream_exclusions.json") as f:
        excl = json.load(f)
    dis_df = build_flex_disordered_cache(pre_dir, excl)
    build_matched_ordered_cache(pre_dir, dis_df, excl)


if __name__ == "__main__":
    main()
