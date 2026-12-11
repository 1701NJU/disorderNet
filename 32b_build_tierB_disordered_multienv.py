#!/usr/bin/env python3
"""
Phase 3 Step 32b: Build & Evaluate Tier B `CS-Disordered-MultiEnv`
(strictly D3-unseen M >= 3 disordered crystal environments per host, grouped by host component
WL hash rather than whole-ASU hash!).
"""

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

from importlib.machinery import SourceFileLoader

m23 = SourceFileLoader("m23", "/data/disorderGNN/23_routeB_align_and_eval_switching.py").load_module()
m32 = SourceFileLoader("m32", "/data/disorderGNN/32_build_crystalswitch_bench.py").load_module()
m33 = SourceFileLoader("m33", "/data/disorderGNN/33_eval_crystalswitch_bench.py").load_module()

CUTOFF = 6.0


def main():
    t0 = time.time()
    out_dir = Path("/data/disorderGNN/phase3/crystalswitch_bench")
    p1_df = pq.read_table("/data/disorderGNN/phase1/phase1_core_index.parquet").to_pandas()
    p1_tr = p1_df[p1_df["split"] == "train"]
    d3_train_fams = set(p1_tr["refcode_family"].astype(str))
    d3_train_dois = set(str(x).strip().lower() for x in p1_tr["doi"].dropna() if str(x).strip())

    v1_df = pq.read_table("/data/disorderGNN/dataset_v1/v1_assemblies_index.parquet").to_pandas()
    v1_clean = v1_df[
        (v1_df["n_conformers"] == 2) & (v1_df["is_primary_dedup"])
        & (v1_df["r_factor"].notna()) & (v1_df["r_factor"] <= 10.0)
        & (~v1_df["is_solvent_or_counterion_only"])
        & (~v1_df["refcode_family"].astype(str).isin(d3_train_fams))
        & (~v1_df["doi"].fillna("").astype(str).str.strip().str.lower().isin(d3_train_dois))
    ].copy().reset_index(drop=True)

    by_host = defaultdict(dict)
    for r in v1_clean.itertuples(index=False):
        p = m32.parse_formula_v2(r.formula)
        if p is None:
            continue
        hk = p["host_key"]
        pkey = p["partners_key"]
        if pkey not in by_host[hk] or r.r_factor < by_host[hk][pkey]["r_factor"]:
            by_host[hk][pkey] = {
                "sample_id": str(r.sample_id),
                "shard_id": int(r.shard_id),
                "idx_in_shard": int(r.idx_in_shard),
                "refcode": str(r.refcode),
                "partners_key": pkey,
                "occ_major": float(r.occ_major),
                "occ_minor": float(r.occ_minor),
                "temp_K": float(r.temperature_K) if pd.notna(r.temperature_K) else 150.0,
                "r_factor": float(r.r_factor),
                "spacegroup": str(r.spacegroup),
            }

    cand_hosts = [(hk, sorted(env_map.values(), key=lambda x: x["r_factor"])[:15]) for hk, env_map in by_host.items() if len(env_map) >= 3]
    needed_sids = {}
    for hk, grp in cand_hosts:
        for it in grp:
            needed_sids[it["sample_id"]] = (it["shard_id"], it["idx_in_shard"])
    print(f"[Tier B Fix] Loading {len(needed_sids):,} crystals across {len(cand_hosts):,} D3-unseen M>=3 disordered hosts...", flush=True)

    by_shard = defaultdict(list)
    for sid, (sh_id, in_sh) in needed_sids.items():
        by_shard[sh_id].append((sid, in_sh))

    shards_dir = Path("/data/disorderGNN/dataset_v1/shards")
    rec_cache, comp_cache = {}, {}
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
                ei_bi = np.concatenate([ei_u, ei_u[::-1]], axis=1) if ei_u.shape[1] else ei_u
                bt_bi = np.concatenate([bt_u, bt_u], axis=0) if ei_u.shape[1] else bt_u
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
                comp = m23.extract_disordered_component(rec)
                if comp is not None:
                    rec_cache[sid] = rec
                    comp_cache[sid] = comp
    print(f"  Loaded {len(comp_cache):,}/{len(needed_sids):,} disordered host components ({time.time()-t0:.1f}s)", flush=True)

    # Group by EXACT disordered-component WL hash (`comp["wl_sub"]`) inside each host!
    fam_rows, env_rows = [], []
    env_h_ptr, env_cov_ptr, env_e_ptr = [0], [0], [0]
    buf_hz, buf_hdis = [], []
    buf_natA, buf_natB, buf_bldA, buf_bldB = [], [], [], []
    buf_cu, buf_cv, buf_cbt = [], [], []
    buf_ez, buf_epos = [], []

    for hk, grp in cand_hosts:
        by_sub = defaultdict(list)
        for it in grp:
            sid = it["sample_id"]
            if sid in comp_cache:
                by_sub[comp_cache[sid]["wl_sub"]].append((it, comp_cache[sid], rec_cache[sid]))
        for wl_sub, loaded in by_sub.items():
            if len(loaded) < 3:
                continue
            best_cluster = None
            for anc_i in range(min(len(loaded), 5)):
                ref_it, ref_c, ref_r = loaded[anc_i]
                aligned = [{
                    "it": ref_it, "c": ref_c, "r": ref_r, "is_rev": False,
                    "p_A_exp": float(ref_it["occ_major"]),
                    "core_rmsd": 0.0, "dis_rmsd": 0.0,
                    "natA": ref_c["c0"], "natB": ref_c["c1"],
                    "bldA": None, "bldB": None, "both_act": ref_c["active"],
                }]
                for k_j, (it, c, r) in enumerate(loaded):
                    if k_j == anc_i:
                        continue
                    al = m23.align_pair_conformers(ref_c, c)
                    if al is None:
                        continue
                    is_rev = bool(al["is_reversed"])
                    pA = float(it["occ_minor"]) if is_rev else float(it["occ_major"])
                    aligned.append({
                        "it": it, "c": c, "r": r, "is_rev": is_rev,
                        "p_A_exp": pA,
                        "core_rmsd": float(al["core_rmsd"]), "dis_rmsd": float(al["dis_rmsd_matched"]),
                        "natA": al["c2_native_A"], "natB": al["c2_native_B"],
                        "bldA": al["c1_in_2_A"], "bldB": al["c1_in_2_B"],
                        "from_anchor_in_ref_A": al["c2_in_1_A"],
                        "from_anchor_in_ref_B": al["c2_in_1_B"],
                        "both_act": al["both_act"],
                    })
                if best_cluster is None or len(aligned) > len(best_cluster):
                    best_cluster = aligned
            if best_cluster is None or len(best_cluster) < 3:
                continue
            best_cluster[0]["bldA"] = best_cluster[1]["from_anchor_in_ref_A"]
            best_cluster[0]["bldB"] = best_cluster[1]["from_anchor_in_ref_B"]

            ref_c = best_cluster[0]["c"]
            ei = ref_c["ei"]; bt = ref_c["bt"]
            if ei.shape[1] > 0:
                undir = ei[0] < ei[1]
                cu, cv, cbt = ei[0, undir].astype(np.uint16), ei[1, undir].astype(np.uint16), bt[undir].astype(np.uint8)
            else:
                cu = np.zeros((0,), dtype=np.uint16); cv = np.zeros((0,), dtype=np.uint16); cbt = np.zeros((0,), dtype=np.uint8)

            valid_members = []
            for a in best_cluster:
                ez, epos = m23.build_ordered_env_for_component(a["r"], a["natA"], a["natB"], cutoff=CUTOFF)
                if len(ez) == 0:
                    continue
                a["ez"] = ez; a["epos"] = epos
                valid_members.append(a)
            if len(valid_members) < 3:
                continue

            pAs = [a["p_A_exp"] for a in valid_members]
            has_rev = (min(pAs) < 0.5 < max(pAs))
            fam_id = len(fam_rows)
            fam_rows.append({
                "fam_id": fam_id, "host_key": hk, "wl_sub": wl_sub,
                "n_envs": len(valid_members), "has_reversal": bool(has_rev),
                "pA_min": round(float(min(pAs)), 4), "pA_max": round(float(max(pAs)), 4),
                "pA_range": round(float(max(pAs) - min(pAs)), 4),
                "n_reversed_vs_anchor": int(sum(1 for a in valid_members if a["is_rev"])),
            })
            for a in valid_members:
                it = a["it"]
                nh = len(ref_c["z"])
                env_idx = len(env_rows)
                buf_hz.append(ref_c["z"].astype(np.uint8))
                buf_hdis.append(a["both_act"].astype(np.bool_))
                buf_natA.append(a["natA"].astype(np.float32)); buf_natB.append(a["natB"].astype(np.float32))
                buf_bldA.append(a["bldA"].astype(np.float32)); buf_bldB.append(a["bldB"].astype(np.float32))
                env_h_ptr.append(env_h_ptr[-1] + nh)
                buf_cu.append(cu); buf_cv.append(cv); buf_cbt.append(cbt)
                env_cov_ptr.append(env_cov_ptr[-1] + len(cu))
                buf_ez.append(a["ez"].astype(np.uint8)); buf_epos.append(a["epos"].astype(np.float32))
                env_e_ptr.append(env_e_ptr[-1] + len(a["ez"]))
                env_rows.append({
                    "env_idx": env_idx, "fam_id": fam_id, "host_key": hk,
                    "sample_id": it["sample_id"], "refcode": it["refcode"],
                    "partners_key": it["partners_key"], "spacegroup": it["spacegroup"],
                    "temp_K": float(it["temp_K"]), "is_reversed_vs_anchor": bool(a["is_rev"]),
                    "p_A_exp": round(float(a["p_A_exp"]), 4),
                    "logit_A_exp": round(float(math.log(max(a["p_A_exp"], 1e-4) / max(1.0 - a["p_A_exp"], 1e-4))), 4),
                    "align_core_rmsd": round(float(a["core_rmsd"]), 4),
                    "align_dis_rmsd": round(float(a["dis_rmsd"]), 4),
                })

    def cat_or(lst, tail, dtype):
        return np.concatenate(lst, axis=0) if lst else np.zeros((0,) + tail, dtype=dtype)

    df_dfam = pd.DataFrame(fam_rows)
    df_denv = pd.DataFrame(env_rows)
    pq.write_table(pa.Table.from_pandas(df_dfam, preserve_index=False), out_dir / "cs_disordered_families.parquet")
    pq.write_table(pa.Table.from_pandas(df_denv, preserve_index=False), out_dir / "cs_disordered_envs.parquet")
    np.savez(
        out_dir / "cs_disordered_graphs.npz",
        env_h_ptr=np.array(env_h_ptr, dtype=np.int64),
        hz=cat_or(buf_hz, (), np.uint8), hdis=cat_or(buf_hdis, (), np.bool_),
        natA=cat_or(buf_natA, (3,), np.float32), natB=cat_or(buf_natB, (3,), np.float32),
        bldA=cat_or(buf_bldA, (3,), np.float32), bldB=cat_or(buf_bldB, (3,), np.float32),
        env_cov_ptr=np.array(env_cov_ptr, dtype=np.int64),
        cu=cat_or(buf_cu, (), np.uint16), cv=cat_or(buf_cv, (), np.uint16), cbt=cat_or(buf_cbt, (), np.uint8),
        env_e_ptr=np.array(env_e_ptr, dtype=np.int64),
        ez=cat_or(buf_ez, (), np.uint8), epos=cat_or(buf_epos, (3,), np.float32),
    )
    print(f"[Tier B Built] families={len(df_dfam)} (rev={int(df_dfam['has_reversal'].sum()) if len(df_dfam) else 0}), envs={len(df_denv)}", flush=True)

    if len(df_denv) == 0:
        return

    # Immediately score Tier B with 3-seed D3, D1, Steric_minDist & Steric_VdW!
    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
    d3_ens = m33.load_ensemble("D3", device)
    d1_ens = m33.load_ensemble("D1", device)
    with np.load(out_dir / "cs_disordered_graphs.npz", allow_pickle=False) as _dz:
        dg = {k: _dz[k] for k in _dz.files}

    d_rows = []
    for r in df_denv.itertuples(index=False):
        e_i = int(r.env_idx)
        h0, h1 = int(dg["env_h_ptr"][e_i]), int(dg["env_h_ptr"][e_i + 1])
        c0, c1 = int(dg["env_cov_ptr"][e_i]), int(dg["env_cov_ptr"][e_i + 1])
        ee0, ee1 = int(dg["env_e_ptr"][e_i]), int(dg["env_e_ptr"][e_i + 1])
        hz = dg["hz"][h0:h1]; hdis = dg["hdis"][h0:h1]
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
        _, _, s_st_nat, s_vdw_nat = m33.steric_metrics(hz, natA, natB, ez, epos, hdis)
        _, _, s_st_bld, s_vdw_bld = m33.steric_metrics(hz, bldA, bldB, ez, epos, hdis)
        d_rows.append({
            "env_idx": e_i,
            "s_d3_native": m33.predict_d_ens(d3_ens, b_nat, device),
            "s_d3_blind": m33.predict_d_ens(d3_ens, b_bld, device),
            "s_d1_native": m33.predict_d_ens(d1_ens, b_d1, device),
            "s_ster_nat": s_st_nat, "s_vdw_nat": s_vdw_nat,
            "s_ster_bld": s_st_bld, "s_vdw_bld": s_vdw_bld,
        })
    df_sc = df_denv.merge(pd.DataFrame(d_rows), on="env_idx", how="left")
    pq.write_table(pa.Table.from_pandas(df_sc, preserve_index=False), out_dir / "cs_disordered_scored.parquet")

    rev_fids = set(df_dfam[df_dfam["has_reversal"]]["fam_id"])
    tierB_rep = {
        "n_families": len(df_dfam), "n_envs": len(df_denv),
        "n_reversal_families": len(rev_fids), "n_non_reversal_families": len(df_dfam) - len(rev_fids),
        "all_families": {
            "D3_native_CS2": m33.eval_disordered_multienv(df_sc, "s_d3_native"),
            "D3_blind_CS3": m33.eval_disordered_multienv(df_sc, "s_d3_blind"),
            "D1_isolated": m33.eval_disordered_multienv(df_sc, "s_d1_native"),
            "Steric_minDist_native": m33.eval_disordered_multienv(df_sc, "s_ster_nat"),
            "Steric_VdW_native": m33.eval_disordered_multienv(df_sc, "s_vdw_nat"),
            "Steric_VdW_blind": m33.eval_disordered_multienv(df_sc, "s_vdw_bld"),
        },
        "reversal_families": {
            "D3_native_CS2": m33.eval_disordered_multienv(df_sc[df_sc["fam_id"].isin(rev_fids)], "s_d3_native"),
            "D3_blind_CS3": m33.eval_disordered_multienv(df_sc[df_sc["fam_id"].isin(rev_fids)], "s_d3_blind"),
            "D1_isolated": m33.eval_disordered_multienv(df_sc[df_sc["fam_id"].isin(rev_fids)], "s_d1_native"),
            "Steric_VdW_blind": m33.eval_disordered_multienv(df_sc[df_sc["fam_id"].isin(rev_fids)], "s_vdw_bld"),
        } if rev_fids else {},
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    with open(out_dir / "cs_tierB_disordered_report.json", "w", encoding="utf-8") as f:
        json.dump(tierB_rep, f, indent=2)
    print("\n=== TIER B DISORDERED MULTI-ENV REPORT ===", flush=True)
    print(json.dumps(tierB_rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
