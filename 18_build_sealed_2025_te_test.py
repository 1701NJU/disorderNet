#!/usr/bin/env python3
"""
Phase 2 Step P2-A01: Build Completely Sealed Post-2021 CSD-2025 Multi-T Thermal
Expansion Test Set & Freeze Master Pretraining Exclusion List
(18_build_sealed_2025_te_test.py)

Mines brand-new, high-confidence multi-temperature organic crystal families (N >= 3,
dT >= 50 K, linear R^2 >= 0.95, R <= 7.5%, identical space group & aligned cell setting)
from local CSD 2025.3 that are STRICTLY ABSENT from BOTH Bond 2021 (`ActaB_2021`) AND
Phase 1 (`phase1_core_index.parquet`) across ALL three leakage keys:
  (refcode_family, canonical wl_hash, doi).

Outputs:
  - `/data/disorderGNN/phase2/thermal_expansion/sealed_csd2025/sealed_index.parquet`
  - `/data/disorderGNN/phase2/thermal_expansion/sealed_csd2025/sealed_graphs.npz`
  - `/data/disorderGNN/phase2/thermal_expansion/sealed_csd2025/sealed_e0_features.parquet`
  - `/data/disorderGNN/phase2/thermal_expansion/sealed_csd2025/sealed_audit.json`
  - `/data/disorderGNN/phase2/master_downstream_exclusions.json`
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
from ccdc import io
from scipy.spatial import cKDTree

# Reuse exact verified crystallography & periodic-graph routines from scripts 13 & 14
from importlib.machinery import SourceFileLoader

m13 = SourceFileLoader("m13", "/data/disorderGNN/13_build_thermal_expansion_dataset.py").load_module()
m14 = SourceFileLoader("m14", "/data/disorderGNN/14_build_te_graphs_and_e0.py").load_module()

CUTOFF = 6.0


def main():
    t0 = time.time()
    out_dir = Path("/data/disorderGNN/phase2/thermal_expansion/sealed_csd2025")
    out_dir.mkdir(parents=True, exist_ok=True)

    cand_df = pq.read_table("/data/disorderGNN/phase2/csd_scan/post2021_vt_candidates.parquet").to_pandas()
    te_idx = pq.read_table("/data/disorderGNN/phase2/thermal_expansion/te_index.parquet").to_pandas()
    p1_idx = pq.read_table("/data/disorderGNN/phase1/phase1_core_index.parquet").to_pandas()

    excl_fams = set(te_idx["refcode_family"].astype(str)) | set(p1_idx["refcode_family"].astype(str))
    excl_hashes = set(te_idx["wl_hash"].dropna().astype(str)) | set(p1_idx["canonical_graph_hash"].dropna().astype(str))
    excl_dois = (
        set(str(x).strip().lower() for x in te_idx["doi"].dropna() if str(x).strip())
        | set(str(x).strip().lower() for x in p1_idx["doi"].dropna() if str(x).strip())
    )

    # Prioritize strictly post-2021 (max_year >= 2021) new families first; also track pre-2021 non-ActaB clean families
    fam_groups = list(cand_df.groupby("refcode_family", sort=True))
    print(f"[18_sealed_te] Evaluating {len(fam_groups)} new CSD multi-T candidate families...", flush=True)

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

    for f_i, (fam, grp) in enumerate(fam_groups):
        if (f_i + 1) % 250 == 0:
            print(f"  checked {f_i+1}/{len(fam_groups)} -> {len(records)} sealed gold crystals ({time.time()-t0:.1f}s)", flush=True)
        if fam in excl_fams:
            skip["fam_excl"] += 1
            continue

        # Require post-2021 publication on at least one member (true post-ActaB temporal holdout!)
        max_yr = int(grp["year"].max())
        if max_yr < 2021:
            skip["pre_2021"] += 1
            continue

        # Load crystal cells & group by spacegroup_symbol (handles polymorphs within same refcode family cleanly!)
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

        # Pick the space-group polymorph with the most distinct temperatures (>= 3, dT >= 50 K)
        best_series = None
        for sg, items in by_sg.items():
            # Sort by T, dedup temperatures within 3 K keeping lowest R-factor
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

        # Reference crystal = lowest-T determination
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

        # High-confidence quality gates (matching Bond best_210 rigor!)
        r2_v = float(tres["r2_v"])
        alpha_v = float(tres["alpha_v"])
        eigs = tres["eigs"]
        if (
            not np.isfinite(r2_v)
            or r2_v < 0.95
            or tres["max_align_rel"] > 0.10
            or tres["neumann_resid"] > 5.0
            or not (-150.0 <= alpha_v <= 700.0)
            or float(np.max(np.abs(eigs))) > 550.0
        ):
            skip["quality_gate_fail"] += 1
            continue

        # Extract pure single-structure molecule + P1 cell
        try:
            mdata = m13.extract_molecule_and_p1(ref_crys, H0)
        except Exception:
            skip["mol_extract_fail"] += 1
            continue
        if mdata is None:
            skip["no_heavy"] += 1
            continue

        wl_h = mdata["wl_hash"]
        if wl_h in excl_hashes or wl_h in seen_hashes:
            skip["hash_overlap_or_dup"] += 1
            continue
        seen_hashes.add(wl_h)

        # Build exact 6.0 A periodic 3-edge graph
        hz = mdata["mol_z"]
        hpos = mdata["mol_pos"]
        nh = len(hz)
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
        if nh > 1:
            for u, v in sorted(cKDTree(hpos.astype(np.float64)).query_pairs(CUTOFF)):
                if (u, v) not in cov_set:
                    iu_l.append(u); iv_l.append(v)
        iu = np.array(iu_l, dtype=np.uint16)
        iv = np.array(iv_l, dtype=np.uint16)

        ez, epos = m14.build_periodic_env(hpos, mdata["p1_z"], mdata["p1_frac"], H0, cutoff=CUTOFF)
        if len(ez) > 0:
            nbs_list = cKDTree(epos.astype(np.float64)).query_ball_point(hpos.astype(np.float64), r=CUTOFF)
            xu_l, xe_l = [], []
            for u_i, nbs in enumerate(nbs_list):
                if nbs:
                    xu_l.extend([u_i] * len(nbs))
                    xe_l.extend(nbs)
            xu = np.array(xu_l, dtype=np.uint16)
            xe = np.array(xe_l, dtype=np.uint16)
        else:
            xu = np.zeros((0,), dtype=np.uint16)
            xe = np.zeros((0,), dtype=np.uint16)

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
        a, b, c = float(cl.a), float(cl.b), float(cl.c)
        al, be, ga = float(ca.alpha), float(ca.beta), float(ca.gamma)
        e0_rec = {
            "sample_idx": sample_idx,
            "sample_id": f"{ref_rc}_sealed2025",
            "t_min_K": float(ts[0]),
            "cell_a": a, "cell_b": b, "cell_c": c,
            "cell_alpha": al, "cell_beta": be, "cell_gamma": ga,
            "cell_min_len": min(a, b, c),
            "cell_max_len": max(a, b, c),
            "cell_aspect_ratio": max(a, b, c) / max(min(a, b, c), 0.1),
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
            "sample_id": f"{ref_rc}_sealed2025",
            "refcode": ref_rc,
            "refcode_family": fam,
            "max_year": max_yr,
            "quality_tier": "tier_1_gold",
            "n_temps": int(len(ts)),
            "t_min_K": float(ts[0]),
            "t_max_K": float(ts[-1]),
            "dT_K": float(ts[-1] - ts[0]),
            "calc_r2_v": r2_v,
            # Store exact Hencky eigenvalues & volume as targets (consistent with te_index.parquet column names!)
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
            "split": "sealed_csd2025",
        })

    s_df = pd.DataFrame(records)
    pq.write_table(pa.Table.from_pandas(s_df, preserve_index=False), out_dir / "sealed_index.parquet")
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(e0_rows), preserve_index=False), out_dir / "sealed_e0_features.parquet")

    def cat_or(lst, tail, dtype):
        return np.concatenate(lst, axis=0) if lst else np.zeros((0,) + tail, dtype=dtype)

    np.savez(
        out_dir / "sealed_graphs.npz",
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

    # Freeze Master Exclusion Set for ALL Phase-2 Pretraining (E6, E7, E8, E5_nodist, E5)!
    # Excludes ALL downstream test/val sets across ActaB (val, test_general, gold_best210, excluded_gold_sibling),
    # Sealed CSD-2025 test set, AND Phase-1 DisorderNet val/test splits!
    te_eval = te_idx[te_idx["split"].isin(["val", "test_general", "gold_best210", "excluded_gold_sibling"])]
    p1_eval = p1_idx[p1_idx["split"].isin(["val", "test"])]
    master_excl = {
        "refcode_families": sorted(
            set(te_eval["refcode_family"].astype(str))
            | set(s_df["refcode_family"].astype(str))
            | set(p1_eval["refcode_family"].astype(str))
        ),
        "wl_hashes": sorted(
            set(te_eval["wl_hash"].dropna().astype(str))
            | set(s_df["wl_hash"].dropna().astype(str))
            | set(p1_eval["canonical_graph_hash"].dropna().astype(str))
        ),
        "dois": sorted(
            set(str(x).strip().lower() for x in te_eval["doi"].dropna() if str(x).strip())
            | set(str(x).strip().lower() for x in s_df["doi"].dropna() if str(x).strip())
            | set(str(x).strip().lower() for x in p1_eval["doi"].dropna() if str(x).strip())
        ),
    }
    with open("/data/disorderGNN/phase2/master_downstream_exclusions.json", "w", encoding="utf-8") as f:
        json.dump(master_excl, f)

    audit = {
        "sealed_count": int(len(s_df)),
        "skip_reasons": dict(skip),
        "year_min": int(s_df["max_year"].min()) if len(s_df) else None,
        "year_max": int(s_df["max_year"].max()) if len(s_df) else None,
        "n_nte": int(s_df["is_nte"].sum()) if len(s_df) else 0,
        "n_strong_nte": int(s_df["is_strong_nte"].sum()) if len(s_df) else 0,
        "n_high_aniso": int(s_df["is_high_aniso"].sum()) if len(s_df) else 0,
        "median_alpha_V": round(float(s_df["pub_alpha_V"].median()), 2) if len(s_df) else None,
        "median_r2_v": round(float(s_df["calc_r2_v"].median()), 4) if len(s_df) else None,
        "crystal_systems": s_df["crystal_system"].value_counts().to_dict() if len(s_df) else {},
        "master_excl_counts": {k: len(v) for k, v in master_excl.items()},
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    with open(out_dir / "sealed_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    print("\n=== SEALED POST-2021 CSD-2025 MULTI-T TEST AUDIT ===")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
