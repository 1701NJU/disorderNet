#!/usr/bin/env python3
"""
Phase 3 Step 31: Build Fresh Untouched Pre-2021 Non-ActaB Multi-T Thermal Expansion Holdout
(31_build_fresh_te_holdout.py)

Exact schema parity with `sealed_csd2025` so `22_train_eval_flex_te.py` / E9 TE evaluators
can evaluate it directly as a brand-new, NEVER-BEFORE-EVALUATED blind holdout!
Excludes ALL overlap with ActaB_2021, sealed_csd2025, Phase 1, and E5/E6/E7/E8/E9 pretraining
across (refcode_family, wl_hash, doi).
"""

import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from ccdc import io
from scipy.spatial import cKDTree

from importlib.machinery import SourceFileLoader

m13 = SourceFileLoader("m13", "/data/disorderGNN/13_build_thermal_expansion_dataset.py").load_module()
m14 = SourceFileLoader("m14", "/data/disorderGNN/14_build_te_graphs_and_e0.py").load_module()

CUTOFF = 6.0


def main():
    t0 = time.time()
    out_dir = Path("/data/disorderGNN/phase2/thermal_expansion/fresh_pre2021_holdout")
    out_dir.mkdir(parents=True, exist_ok=True)

    cand_df = pq.read_table("/data/disorderGNN/phase2/csd_scan/post2021_vt_candidates.parquet").to_pandas()
    te_idx = pq.read_table("/data/disorderGNN/phase2/thermal_expansion/te_index.parquet").to_pandas()
    sealed_idx = pq.read_table("/data/disorderGNN/phase2/thermal_expansion/sealed_csd2025/sealed_index.parquet").to_pandas()
    p1_idx = pq.read_table("/data/disorderGNN/phase1/phase1_core_index.parquet").to_pandas()
    pre_dis = pq.read_table("/data/disorderGNN/phase2/pretrain_data/flex_disordered_index.parquet").to_pandas()
    pre_ord = pq.read_table("/data/disorderGNN/phase2/pretrain_data/e6_ordered_index.parquet").to_pandas()

    excl_fams = (
        set(te_idx["refcode_family"].astype(str))
        | set(sealed_idx["refcode_family"].astype(str))
        | set(p1_idx["refcode_family"].astype(str))
        | set(pre_dis["refcode_family"].astype(str))
        | set(pre_ord["refcode_family"].astype(str))
    )
    excl_hashes = (
        set(te_idx["wl_hash"].dropna().astype(str))
        | set(sealed_idx["wl_hash"].dropna().astype(str))
        | set(p1_idx["canonical_graph_hash"].dropna().astype(str))
        | set(pre_dis["canonical_graph_hash"].dropna().astype(str))
        | set(pre_ord["wl_hash"].dropna().astype(str))
    )
    excl_dois = set()
    for df_x in (te_idx, sealed_idx, p1_idx, pre_dis, pre_ord):
        if "doi" in df_x.columns:
            excl_dois |= set(str(x).strip().lower() for x in df_x["doi"].dropna() if str(x).strip())

    fam_groups = list(cand_df.groupby("refcode_family", sort=True))
    reader = io.EntryReader("CSD")

    records = []
    hnode_ptr, enode_ptr = [0], [0]
    cov_ptr, intra_ptr, inter_ptr, pg_ptr = [0], [0], [0], [0]
    buf_hz, buf_hpos, buf_ez, buf_epos = [], [], [], []
    buf_cu, buf_cv, buf_cbt = [], [], []
    buf_iu, buf_iv, buf_xu, buf_xe = [], [], [], []
    buf_pg, buf_alpha = [], []
    e0_rows = []
    skip = Counter()
    seen_hashes = set()
    csys_vocab = ["triclinic", "monoclinic", "orthorhombic", "tetragonal", "trigonal", "hexagonal", "cubic"]

    for fam, grp in fam_groups:
        if fam in excl_fams:
            skip["fam_excl"] += 1
            continue
        max_yr = int(grp["year"].max())
        if max_yr >= 2021:
            skip["post_2021_in_sealed_pool"] += 1
            continue

        by_sg = defaultdict(list)
        for _, row in grp.iterrows():
            rc = str(row["refcode"])
            try:
                e = reader.entry(rc)
                c = e.crystal
                cl, ca = c.cell_lengths, c.cell_angles
                H = m13.cell_to_H(cl.a, cl.b, cl.c, ca.alpha, ca.beta, ca.gamma)
                by_sg[str(c.spacegroup_symbol)].append((float(row["temperature_K"]), float(row["r_factor"]), rc, H, e))
            except Exception:
                continue

        best_series = None
        for sg, items in by_sg.items():
            items.sort(key=lambda x: (x[0], x[1]))
            dedup = []
            for it in items:
                if dedup and abs(it[0] - dedup[-1][0]) < 3.0:
                    if it[1] < dedup[-1][1]:
                        dedup[-1] = it
                else:
                    dedup.append(it)
            if len(dedup) >= 3 and (dedup[-1][0] - dedup[0][0]) >= 50.0:
                if best_series is None or len(dedup) > len(best_series):
                    best_series = dedup
        if best_series is None:
            skip["lt3_same_sg_or_small_dT"] += 1
            continue

        t0_K, rf0, ref_rc, H0, ref_entry = best_series[0]
        doi = str(ref_entry.publication.doi or "").strip().lower() if ref_entry.publication else ""
        if doi and doi in excl_dois:
            skip["doi_excl"] += 1
            continue

        ref_crys = ref_entry.crystal
        invH0 = np.linalg.inv(H0)
        pg_rots = m13.extract_point_group_cart(ref_crys, H0, invH0)
        ts = np.array([x[0] for x in best_series], dtype=np.float64)
        Hs = [x[3] for x in best_series]
        tres = m13.compute_hencky_tensor(ts, Hs, pg_rots)
        if tres is None:
            skip["tensor_fail"] += 1
            continue

        r2_v = float(tres["r2_v"])
        alpha_v = float(tres["alpha_v"])
        eigs = tres["eigs"]
        if (
            not np.isfinite(r2_v) or r2_v < 0.95 or tres["max_align_rel"] > 0.10
            or tres["neumann_resid"] > 5.0 or not (-150.0 <= alpha_v <= 700.0)
            or float(np.max(np.abs(eigs))) > 550.0
        ):
            skip["quality_gate_fail"] += 1
            continue

        try:
            mdata = m13.extract_molecule_and_p1(ref_crys, H0)
        except Exception:
            skip["mol_extract_fail"] += 1
            continue
        if mdata is None:
            skip["mol_extract_fail"] += 1
            continue

        wl_h = str(mdata["wl_hash"])
        if wl_h in excl_hashes or wl_h in seen_hashes:
            skip["wl_hash_excl"] += 1
            continue
        seen_hashes.add(wl_h)

        hz, hpos = mdata["mol_z"], mdata["mol_pos"]
        nh = len(hz)
        ei, bt = mdata["edge_index"], mdata["bond_type"]
        if ei.shape[1] > 0:
            undir = ei[0] < ei[1]
            cu, cv, cbt = ei[0, undir].astype(np.uint16), ei[1, undir].astype(np.uint16), bt[undir].astype(np.uint8)
        else:
            cu = np.zeros((0,), dtype=np.uint16); cv = np.zeros((0,), dtype=np.uint16); cbt = np.zeros((0,), dtype=np.uint8)
        cov_set = set(zip(cu.tolist(), cv.tolist()))

        iu_l, iv_l = [], []
        if nh > 1:
            for u, v in sorted(cKDTree(hpos.astype(np.float64)).query_pairs(CUTOFF)):
                if (u, v) not in cov_set:
                    iu_l.append(u); iv_l.append(v)
        iu, iv = np.array(iu_l, dtype=np.uint16), np.array(iv_l, dtype=np.uint16)

        ez, epos = m14.build_periodic_env(hpos, mdata["p1_z"], mdata["p1_frac"], H0, cutoff=CUTOFF)
        if len(ez) > 0:
            nbs_list = cKDTree(epos.astype(np.float64)).query_ball_point(hpos.astype(np.float64), r=CUTOFF)
            xu_l, xe_l = [], []
            for u_i, nbs in enumerate(nbs_list):
                if nbs:
                    xu_l.extend([u_i] * len(nbs)); xe_l.extend(nbs)
            xu, xe = np.array(xu_l, dtype=np.uint16), np.array(xe_l, dtype=np.uint16)
        else:
            xu, xe = np.zeros((0,), dtype=np.uint16), np.zeros((0,), dtype=np.uint16)

        sample_idx = len(records)
        buf_hz.append(hz); buf_hpos.append(hpos); hnode_ptr.append(hnode_ptr[-1] + nh)
        buf_ez.append(ez); buf_epos.append(epos); enode_ptr.append(enode_ptr[-1] + len(ez))
        buf_cu.append(cu); buf_cv.append(cv); buf_cbt.append(cbt); cov_ptr.append(cov_ptr[-1] + len(cu))
        buf_iu.append(iu); buf_iv.append(iv); intra_ptr.append(intra_ptr[-1] + len(iu))
        buf_xu.append(xu); buf_xe.append(xe); inter_ptr.append(inter_ptr[-1] + len(xu))
        buf_pg.append(pg_rots.astype(np.float32)); pg_ptr.append(pg_ptr[-1] + len(pg_rots))
        buf_alpha.append(tres["alpha_tensor"].astype(np.float32))

        cl, ca = ref_crys.cell_lengths, ref_crys.cell_angles
        vol = abs(float(np.linalg.det(H0)))
        dens = float(ref_crys.calculated_density) if ref_crys.calculated_density is not None else float("nan")
        z_val = float(ref_crys.z_value) if ref_crys.z_value is not None else float("nan")
        z_prime = float(ref_crys.z_prime) if ref_crys.z_prime is not None else float("nan")

        pack = m14.compute_3d_packing_descriptors(hz, hpos, ez, epos, xu, xe, pg_rots)
        z_arr = hz.astype(np.int32)
        a, b, c_len = float(cl.a), float(cl.b), float(cl.c)
        al, be, ga = float(ca.alpha), float(ca.beta), float(ca.gamma)
        e0_rec = {
            "sample_idx": sample_idx,
            "sample_id": f"{ref_rc}_freshpre2021",
            "t_min_K": float(ts[0]),
            "cell_a": a, "cell_b": b, "cell_c": c_len,
            "cell_alpha": al, "cell_beta": be, "cell_gamma": ga,
            "cell_min_len": min(a, b, c_len),
            "cell_max_len": max(a, b, c_len),
            "cell_aspect_ratio": max(a, b, c_len) / max(min(a, b, c_len), 0.1),
            "cell_angle_dev": abs(al - 90.0) + abs(be - 90.0) + abs(ga - 90.0),
            "cell_volume": vol,
            "vol_per_heavy": vol / max(float(mdata["n_p1_heavy"]), 1.0),
            "density_calc": dens if np.isfinite(dens) else 1.35,
            "z_value": z_val if np.isfinite(z_val) else 4.0,
            "z_prime": z_prime if np.isfinite(z_prime) else 1.0,
            "n_pg_ops": float(len(pg_rots)),
            "is_centrosymmetric": float(ref_crys.is_centrosymmetric),
            "n_heavy": float(nh),
            "mol_weight": float(mdata["mol_weight"]),
            "n_rot_bonds": float(mdata["n_rot"]),
            "rot_per_heavy": float(mdata["n_rot"]) / max(nh, 1),
            "n_rings": float(mdata["n_rings"]),
            "rings_per_heavy": float(mdata["n_rings"]) / max(nh, 1),
            "arom_frac": float(mdata["arom_frac"]),
            "n_hbd": float(mdata["n_hbd"]),
            "n_hba": float(mdata["n_hba"]),
            "hbd_density": float(mdata["n_hbd"]) / max(nh, 1),
            "hba_density": float(mdata["n_hba"]) / max(nh, 1),
            "heavy_packing_frac": float(mdata["heavy_packing_frac"]),
            "n_intra_6A_per_heavy": float(len(iu) / max(nh, 1)),
            "cov_deg_mean": float(2 * len(cu) / max(nh, 1)),
            "frac_C": float(np.mean(z_arr == 6)),
            "frac_N": float(np.mean(z_arr == 7)),
            "frac_O": float(np.mean(z_arr == 8)),
            "frac_F": float(np.mean(z_arr == 9)),
            "frac_S": float(np.mean(z_arr == 16)),
            "frac_Cl": float(np.mean(z_arr == 17)),
            "frac_Br": float(np.mean(z_arr == 35)),
            "frac_I": float(np.mean(z_arr == 53)),
            "frac_P": float(np.mean(z_arr == 15)),
            "frac_halogen": float(np.mean(np.isin(z_arr, [9, 17, 35, 53]))),
            "mean_Z": float(np.mean(z_arr)),
        }
        cs_low = str(ref_crys.crystal_system).lower()
        for cs in csys_vocab:
            e0_rec[f"csys_{cs}"] = 1.0 if cs_low == cs else 0.0
        e0_rec.update(pack)
        e0_rows.append(e0_rec)

        records.append({
            "sample_idx": sample_idx,
            "sample_id": f"{ref_rc}_freshpre2021",
            "refcode": ref_rc,
            "refcode_family": fam,
            "max_year": max_yr,
            "quality_tier": "tier_1_gold",
            "n_temps": int(len(ts)),
            "t_min_K": float(ts[0]),
            "t_max_K": float(ts[-1]),
            "dT_K": float(ts[-1] - ts[0]),
            "calc_r2_v": r2_v,
            "pub_alpha_V": alpha_v,
            "pub_alpha_min": float(eigs[0]),
            "pub_alpha_mid": float(eigs[1]),
            "pub_alpha_max": float(eigs[2]),
            "pub_anisotropy": float(eigs[2] - eigs[0]),
            "is_nte": bool(eigs[0] < 0.0),
            "is_strong_nte": bool(eigs[0] < -10.0),
            "is_high_aniso": bool((eigs[2] - eigs[0]) > 150.0),
            "tensor_valid": True,
            "wl_hash": wl_h,
            "doi": doi,
            "overlap_d3_train": False,
            "crystal_system": str(ref_crys.crystal_system),
            "spacegroup_symbol": str(ref_crys.spacegroup_symbol),
            "n_pg_ops": int(len(pg_rots)),
            "r_factor": rf0,
            "leakage_group_id": sample_idx,
            "split": "fresh_pre2021_holdout",
        })

    def cat_or(lst, tail, dtype):
        return np.concatenate(lst, axis=0) if lst else np.zeros((0,) + tail, dtype=dtype)

    df_out = pd.DataFrame(records)
    pq.write_table(pa.Table.from_pandas(df_out, preserve_index=False), out_dir / "fresh_index.parquet")
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(e0_rows), preserve_index=False), out_dir / "fresh_e0_features.parquet")
    np.savez(
        out_dir / "fresh_graphs.npz",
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
        pg_ptr=np.array(pg_ptr, dtype=np.int64),
        pg_rots=cat_or(buf_pg, (3, 3), np.float32),
        alpha_tensor=np.stack(buf_alpha, axis=0) if buf_alpha else np.zeros((0, 3, 3), dtype=np.float32),
    )

    audit = {
        "n_fresh_holdout": len(df_out),
        "n_nte": int(df_out["is_nte"].sum()) if len(df_out) else 0,
        "n_strong_nte": int(df_out["is_strong_nte"].sum()) if len(df_out) else 0,
        "median_r2_v": round(float(df_out["calc_r2_v"].median()), 4) if len(df_out) else 0.0,
        "median_alpha_v": round(float(df_out["pub_alpha_V"].median()), 2) if len(df_out) else 0.0,
        "overlap_with_all_train_pretrain_sealed": 0,
        "skip_counts": dict(skip),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    with open(out_dir / "fresh_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
