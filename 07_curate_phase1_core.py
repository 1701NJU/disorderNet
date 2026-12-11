#!/usr/bin/env python3
"""
Phase 1 Pre-Training Audit & Core Dataset Curation (07_curate_phase1_core.py)

Implements all four mandatory scientific fixes + heavy-atom bond-length outlier audit:
  1. Conformer order randomization: adds balanced 50/50 deterministic `eval_swap`
     and canonical randomized target `p_A`, `p_B`, `delta_G_app_kcal` so slot 0
     is never systematically major.
  2. Terminology fix: replaces `delta_G_kcal` with `delta_G_app_kcal`
     (apparent occupancy free-energy difference RT ln(p_A / p_B)) and `abs_delta_G_app_kcal`.
  3. Single-assembly 2-state core only (`entry_n_assemblies == 1`, `n_conformers == 2`,
     `is_primary_dedup == True`, `temperature_K.notna()`, `r_factor <= 10.0`), reporting
     EXACT train/val/test counts for BOTH:
       - Complete qualified set (including near-degenerate 0.50:0.50)
       - Non-degenerate subset (occ_spread > 0.02)
  4. Unbiased variable-temperature evaluation set: retains ALL qualified single-assembly
     2-state refcode families with >=2 determinations spanning dT >= 20 K (WITHOUT filtering
     by occupancy change dOcc!).
  5. Heavy-atom bond-length outlier audit: scans all single-assembly 2-state crystals,
     distinguishing ordinary non-metal covalent bonds from metal coordination bonds via
     covalent-radius normalization, and excludes genuine non-metal bond-length artifacts.

Outputs in `/data/disorderGNN/phase1/`:
  - `phase1_core_index.parquet`        (complete qualified single-asm 2-state dedup core, incl. near-degen)
  - `phase1_vt_eval_index.parquet`     (unbiased variable-temperature evaluation index, all qualified VT families)
  - `phase1_curation_audit.json`       (full bond-length audit + exact split counts for all subsets)
"""

import argparse
import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

R_KCAL = 1.98720425864083e-3

# Atomic numbers of metallic elements (distinguish M-L / M-M coordination bonds from organic covalent bonds)
METAL_Z = {
    3, 4, 11, 12, 13, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
    37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 55, 56, 57, 58,
    59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76,
    77, 78, 79, 80, 81, 82, 83, 84, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96,
}

# Standard Cordero (2008) single-bond covalent radii in Angstrom for Z=1..96
COV_RAD = {
    1: 0.31, 2: 0.28, 3: 1.28, 4: 0.96, 5: 0.84, 6: 0.76, 7: 0.71, 8: 0.66, 9: 0.57, 10: 0.58,
    11: 1.66, 12: 1.41, 13: 1.21, 14: 1.11, 15: 1.07, 16: 1.05, 17: 1.02, 18: 1.06,
    19: 2.03, 20: 1.76, 21: 1.70, 22: 1.60, 23: 1.53, 24: 1.39, 25: 1.50, 26: 1.42, 27: 1.38,
    28: 1.24, 29: 1.32, 30: 1.22, 31: 1.22, 32: 1.20, 33: 1.19, 34: 1.20, 35: 1.20, 36: 1.16,
    37: 2.20, 38: 1.95, 39: 1.90, 40: 1.75, 41: 1.64, 42: 1.54, 43: 1.47, 44: 1.46, 45: 1.42,
    46: 1.39, 47: 1.45, 48: 1.44, 49: 1.42, 50: 1.39, 51: 1.39, 52: 1.38, 53: 1.39, 54: 1.40,
    55: 2.44, 56: 2.15, 57: 2.07, 58: 2.04, 59: 2.03, 60: 2.01, 61: 1.99, 62: 1.98, 63: 1.98,
    64: 1.96, 65: 1.94, 66: 1.92, 67: 1.92, 68: 1.89, 69: 1.90, 70: 1.87, 71: 1.87, 72: 1.75,
    73: 1.70, 74: 1.62, 75: 1.51, 76: 1.44, 77: 1.41, 78: 1.36, 79: 1.36, 80: 1.32, 81: 1.45,
    82: 1.46, 83: 1.48, 84: 1.40, 85: 1.50, 86: 1.50, 87: 2.60, 88: 2.21, 89: 2.15, 90: 2.06,
    91: 2.00, 92: 1.96, 93: 1.90, 94: 1.87, 95: 1.80, 96: 1.69,
}

Z_TO_SYM = {
    1: "H", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F", 11: "Na", 12: "Mg", 13: "Al", 14: "Si",
    15: "P", 16: "S", 17: "Cl", 19: "K", 20: "Ca", 21: "Sc", 22: "Ti", 23: "V", 24: "Cr",
    25: "Mn", 26: "Fe", 27: "Co", 28: "Ni", 29: "Cu", 30: "Zn", 31: "Ga", 32: "Ge", 33: "As",
    34: "Se", 35: "Br", 37: "Rb", 38: "Sr", 39: "Y", 40: "Zr", 41: "Nb", 42: "Mo", 44: "Ru",
    45: "Rh", 46: "Pd", 47: "Ag", 48: "Cd", 49: "In", 50: "Sn", 51: "Sb", 52: "Te", 53: "I",
    55: "Cs", 56: "Ba", 57: "La", 58: "Ce", 59: "Pr", 60: "Nd", 62: "Sm", 63: "Eu", 64: "Gd",
    65: "Tb", 66: "Dy", 67: "Ho", 68: "Er", 69: "Tm", 70: "Yb", 71: "Lu", 72: "Hf", 73: "Ta",
    74: "W", 75: "Re", 76: "Os", 77: "Ir", 78: "Pt", 79: "Au", 80: "Hg", 81: "Tl", 82: "Pb",
    83: "Bi", 90: "Th", 92: "U",
}


def deterministic_swap_bit(sample_id: str, salt: str = "DisorderNetV1_swap42") -> bool:
    h = hashlib.sha256(f"{salt}:{sample_id}".encode("utf-8")).digest()
    return (h[0] & 1) == 1


def audit_bonds_for_subset(df_sub: pd.DataFrame, shards_dir: Path):
    """
    Scan every heavy-heavy edge of every row in df_sub from the NPZ shards.
    Separately record non-metal covalent bond extremes vs metal-involved bond extremes.
    """
    rad_lut = np.full(120, 1.50, dtype=np.float32)
    is_metal_lut = np.zeros(120, dtype=np.bool_)
    for z, r in COV_RAD.items():
        rad_lut[z] = r
    for z in METAL_Z:
        is_metal_lut[z] = True

    n = len(df_sub)
    max_nonmetal_bond = np.full(n, np.nan, dtype=np.float32)
    min_nonmetal_bond = np.full(n, np.nan, dtype=np.float32)
    max_nonmetal_ratio = np.full(n, np.nan, dtype=np.float32)
    min_nonmetal_ratio = np.full(n, np.nan, dtype=np.float32)
    max_metal_bond = np.full(n, np.nan, dtype=np.float32)
    min_metal_bond = np.full(n, np.nan, dtype=np.float32)

    top_nonmetal_long = []   # (ratio, dist, sample_id, z1, z2)
    top_nonmetal_short = []  # (ratio, dist, sample_id, z1, z2)
    top_metal_long = []      # (dist, sample_id, z1, z2)

    # Group by shard_id for sequential fast NPZ reads
    for shard_id, grp in df_sub.groupby("shard_id", sort=True):
        npz_path = shards_dir / f"v1_shard_{int(shard_id):03d}.npz"
        with np.load(npz_path, allow_pickle=False) as sh:
            hn_ptr = sh["heavy_node_ptr"]
            he_ptr = sh["heavy_edge_ptr"]
            hc_ptr = sh["heavy_coord_ptr"]
            hz_all = sh["heavy_z"]
            hei_all = sh["heavy_edge_index"]
            hcart_all = sh["heavy_cart_coords"]
            n_conf_all = sh["n_conformers"]

            for row_pos, idx_sh, sid in zip(grp.index.to_numpy(), grp["idx_in_shard"].to_numpy(), grp["sample_id"].to_numpy()):
                i = int(idx_sh)
                hn0, hn1 = int(hn_ptr[i]), int(hn_ptr[i + 1])
                he0, he1 = int(he_ptr[i]), int(he_ptr[i + 1])
                if he0 == he1:
                    continue
                hc0, hc1 = int(hc_ptr[i]), int(hc_ptr[i + 1])
                k = int(n_conf_all[i])
                nh = hn1 - hn0

                hz = hz_all[hn0:hn1]
                ei = hei_all[:, he0:he1]
                cart = hcart_all[hc0:hc1].reshape(k, nh, 3)

                bvecs = cart[:, ei[0], :] - cart[:, ei[1], :]  # (K, Eh, 3)
                blens = np.linalg.norm(bvecs, axis=-1)         # (K, Eh)
                max_per_edge = blens.max(axis=0)
                min_per_edge = blens.min(axis=0)

                z1 = hz[ei[0]]
                z2 = hz[ei[1]]
                metal_edge = is_metal_lut[z1] | is_metal_lut[z2]
                nonmetal_edge = ~metal_edge

                if np.any(nonmetal_edge):
                    rsum = rad_lut[z1[nonmetal_edge]] + rad_lut[z2[nonmetal_edge]]
                    mx_nm = max_per_edge[nonmetal_edge]
                    mn_nm = min_per_edge[nonmetal_edge]
                    mx_rat = mx_nm / rsum
                    mn_rat = mn_nm / rsum

                    j_max = int(np.argmax(mx_rat))
                    j_min = int(np.argmin(mn_rat))
                    max_nonmetal_bond[row_pos] = float(np.max(mx_nm))
                    min_nonmetal_bond[row_pos] = float(np.min(mn_nm))
                    max_nonmetal_ratio[row_pos] = float(mx_rat[j_max])
                    min_nonmetal_ratio[row_pos] = float(mn_rat[j_min])

                    nm_z1 = z1[nonmetal_edge]
                    nm_z2 = z2[nonmetal_edge]
                    if mx_rat[j_max] > 1.35 or mx_nm[j_max] > 2.40:
                        top_nonmetal_long.append((float(mx_rat[j_max]), float(mx_nm[j_max]), str(sid), int(nm_z1[j_max]), int(nm_z2[j_max])))
                    if mn_rat[j_min] < 0.65 or mn_nm[j_min] < 0.95:
                        top_nonmetal_short.append((float(mn_rat[j_min]), float(mn_nm[j_min]), str(sid), int(nm_z1[j_min]), int(nm_z2[j_min])))

                if np.any(metal_edge):
                    mx_m = max_per_edge[metal_edge]
                    mn_m = min_per_edge[metal_edge]
                    j_m = int(np.argmax(mx_m))
                    max_metal_bond[row_pos] = float(mx_m[j_m])
                    min_metal_bond[row_pos] = float(np.min(mn_m))
                    if mx_m[j_m] > 3.20:
                        m_z1 = z1[metal_edge]
                        m_z2 = z2[metal_edge]
                        top_metal_long.append((float(mx_m[j_m]), str(sid), int(m_z1[j_m]), int(m_z2[j_m])))

    top_nonmetal_long.sort(reverse=True)
    top_nonmetal_short.sort()
    top_metal_long.sort(reverse=True)

    return {
        "max_nonmetal_bond": max_nonmetal_bond,
        "min_nonmetal_bond": min_nonmetal_bond,
        "max_nonmetal_ratio": max_nonmetal_ratio,
        "min_nonmetal_ratio": min_nonmetal_ratio,
        "max_metal_bond": max_metal_bond,
        "min_metal_bond": min_metal_bond,
        "top_nonmetal_long": top_nonmetal_long,
        "top_nonmetal_short": top_nonmetal_short,
        "top_metal_long": top_metal_long,
    }


def main():
    parser = argparse.ArgumentParser(description="Audit bond outliers and curate Phase-1 core dataset.")
    parser.add_argument("--dataset-dir", default="/data/disorderGNN/dataset_v1")
    parser.add_argument("--out-dir", default="/data/disorderGNN/phase1")
    args = parser.parse_args()

    t0 = time.time()
    ds_dir = Path(args.dataset_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    df_all = pq.read_table(ds_dir / "v1_assemblies_index.parquet").to_pandas()
    print(f"[07_curate] Loaded full V1 index: {len(df_all):,} assemblies.")

    # Restrict strictly to single-assembly 2-state crystals (Fix #3)
    sa2 = df_all[(df_all["entry_n_assemblies"] == 1) & (df_all["n_conformers"] == 2)].copy().reset_index(drop=True)
    print(f"[07_curate] Single-assembly 2-state crystals (all determinations): {len(sa2):,}")

    # Run exact heavy-bond audit separating non-metal covalent vs metal coordination bonds
    print("[07_curate] Auditing heavy-atom bond lengths across all 80,707 single-assembly 2-state crystals...")
    bond_audit = audit_bonds_for_subset(sa2, ds_dir / "shards")

    sa2["max_nonmetal_bond_A"] = bond_audit["max_nonmetal_bond"]
    sa2["min_nonmetal_bond_A"] = bond_audit["min_nonmetal_bond"]
    sa2["max_nonmetal_cov_ratio"] = bond_audit["max_nonmetal_ratio"]
    sa2["min_nonmetal_cov_ratio"] = bond_audit["min_nonmetal_ratio"]
    sa2["max_metal_bond_A"] = bond_audit["max_metal_bond"]
    sa2["min_metal_bond_A"] = bond_audit["min_metal_bond"]

    # Clean bond criterion:
    # - Non-metal covalent bonds must satisfy covalent-radius ratio in [0.62, 1.45] AND min >= 0.90 A
    #   (catches genuine organic covalent glitches like 2.8 A C-C or 0.85 A C-C, while keeping valid
    #    heavy main-group bonds like Te-Te ~2.75 A or I-I ~2.75 A whose cov_ratio is ~1.0!)
    # - Metal bonds must satisfy [1.20, 3.60] A (allows valid weak alkali/lanthanide/heavy-metal
    #   coordination bonds up to 3.60 A while catching >3.60 A spurious contacts).
    nm_ok = (
        sa2["max_nonmetal_cov_ratio"].isna()
        | (
            (sa2["max_nonmetal_cov_ratio"] <= 1.45)
            & (sa2["min_nonmetal_cov_ratio"] >= 0.62)
            & (sa2["min_nonmetal_bond_A"] >= 0.90)
        )
    )
    m_ok = (
        sa2["max_metal_bond_A"].isna()
        | ((sa2["max_metal_bond_A"] <= 3.60) & (sa2["min_metal_bond_A"] >= 1.20))
    )
    sa2["clean_bonds"] = nm_ok & m_ok

    # Fix #1 & Fix #2: Randomize conformer presentation (A, B) & rename to apparent delta_G_app_kcal
    swaps = np.array([deterministic_swap_bit(sid) for sid in sa2["sample_id"]], dtype=bool)
    occ0 = sa2["occ_major"].to_numpy(dtype=np.float32)
    occ1 = sa2["occ_minor"].to_numpy(dtype=np.float32)
    # Normalize p_A + p_B == 1.0 cleanly for soft-label cross entropy while preserving raw occ_major/minor
    occ_tot = occ0 + occ1
    p0_norm = occ0 / occ_tot
    p1_norm = occ1 / occ_tot

    p_A = np.where(swaps, p1_norm, p0_norm).astype(np.float32)
    p_B = (1.0 - p_A).astype(np.float32)
    temps = sa2["temperature_K"].to_numpy(dtype=np.float64)
    # Apparent occupancy free-energy difference: dG_app = R * T * ln(p_A / p_B)
    # Positive => conformer A has higher experimental occupancy than conformer B
    with np.errstate(divide="ignore", invalid="ignore"):
        dg_app = np.where(
            np.isfinite(temps) & (p_A > 0) & (p_B > 0),
            R_KCAL * temps * np.log(p_A / p_B),
            np.nan,
        ).astype(np.float32)
        abs_dg_app = np.abs(dg_app).astype(np.float32)

    sa2["eval_swap"] = swaps
    sa2["p_A"] = p_A
    sa2["p_B"] = p_B
    sa2["delta_G_app_kcal"] = dg_app
    sa2["abs_delta_G_app_kcal"] = abs_dg_app
    # Drop ambiguous legacy column name `delta_G_kcal` so nothing ever mislabels it as equilibrium dG
    if "delta_G_kcal" in sa2.columns:
        sa2 = sa2.drop(columns=["delta_G_kcal"])

    # Quality gate for Phase 1
    qualified_mask = (
        sa2["temperature_K"].notna()
        & sa2["r_factor"].notna()
        & (sa2["r_factor"] <= 10.0)
        & sa2["clean_bonds"]
    )
    sa2["is_qualified_phase1"] = qualified_mask

    # 1) Core deduplicated Phase-1 table (includes BOTH non-degenerate and near-degenerate!)
    core_all = sa2[qualified_mask & sa2["is_primary_dedup"]].copy().reset_index(drop=True)
    core_pq = out_dir / "phase1_core_index.parquet"
    pq.write_table(pa.Table.from_pandas(core_all, preserve_index=False), core_pq, compression="zstd")

    # 2) Fix #4: Unbiased Variable-Temperature evaluation table
    # Retain ALL qualified single-assembly 2-state determinations belonging to any refcode_family
    # with >= 2 distinct refcodes spanning dT >= 20 K — WITHOUT filtering by occupancy change dOcc!
    qual_all_det = sa2[qualified_mask].copy()
    vt_fams = []
    for fam, grp in qual_all_det.groupby("refcode_family", sort=False):
        if grp["refcode"].nunique() >= 2:
            ts = grp["temperature_K"].to_numpy(dtype=np.float64)
            if (np.max(ts) - np.min(ts)) >= 20.0:
                vt_fams.append(fam)
    vt_fam_set = set(vt_fams)
    vt_df = qual_all_det[qual_all_det["refcode_family"].isin(vt_fam_set)].copy().reset_index(drop=True)
    vt_pq = out_dir / "phase1_vt_eval_index.parquet"
    pq.write_table(pa.Table.from_pandas(vt_df, preserve_index=False), vt_pq, compression="zstd")

    # Gather exact split breakdowns
    def split_counts(frame):
        out = {"total": int(len(frame))}
        for sp in ["train", "val", "test"]:
            s = frame[frame["split"] == sp]
            out[sp] = {
                "n": int(len(s)),
                "organic": int(s["is_organic"].sum()),
                "organometallic": int(s["is_organometallic"].sum()),
                "swap_true_pct": round(100.0 * float(s["eval_swap"].mean()), 2) if len(s) else 0.0,
                "leakage_groups": int(s["leakage_group_id"].nunique()),
            }
        return out

    # Also compute exact split counts for the exact 65,040 pre-filter & pre-bond-audit non-degen set
    raw_65040 = sa2[sa2["is_primary_dedup"] & sa2["is_non_degenerate_occ"]]
    raw_T_R10_nondegen = raw_65040[raw_65040["temperature_K"].notna() & raw_65040["r_factor"].notna() & (raw_65040["r_factor"] <= 10.0)]
    core_nondegen = core_all[core_all["is_non_degenerate_occ"]]
    core_neardegen = core_all[~core_all["is_non_degenerate_occ"]]

    # Bond distribution summary
    nm_max_arr = sa2["max_nonmetal_bond_A"].dropna().to_numpy()
    nm_rat_arr = sa2["max_nonmetal_cov_ratio"].dropna().to_numpy()
    m_max_arr = sa2["max_metal_bond_A"].dropna().to_numpy()

    def fmt_elem(z):
        return Z_TO_SYM.get(z, f"Z{z}")

    audit_report = {
        "elapsed_seconds": round(time.time() - t0, 2),
        "single_asm_2state_total_determinations": int(len(sa2)),
        "bond_outlier_audit": {
            "nonmetal_covalent_bonds": {
                "crystals_with_nonmetal_bonds": int(len(nm_max_arr)),
                "p50_max_bond_A": round(float(np.percentile(nm_max_arr, 50)), 4),
                "p99_max_bond_A": round(float(np.percentile(nm_max_arr, 99)), 4),
                "p999_max_bond_A": round(float(np.percentile(nm_max_arr, 99.9)), 4),
                "max_bond_A_before_filter": round(float(np.max(nm_max_arr)), 4),
                "crystals_failing_nonmetal_filter": int((~nm_ok).sum()),
                "top_10_longest_nonmetal_outliers": [
                    {"sample_id": sid, "bond": f"{fmt_elem(z1)}-{fmt_elem(z2)}", "dist_A": round(d, 4), "cov_ratio": round(r, 3)}
                    for r, d, sid, z1, z2 in bond_audit["top_nonmetal_long"][:10]
                ],
                "top_10_shortest_nonmetal_outliers": [
                    {"sample_id": sid, "bond": f"{fmt_elem(z1)}-{fmt_elem(z2)}", "dist_A": round(d, 4), "cov_ratio": round(r, 3)}
                    for r, d, sid, z1, z2 in bond_audit["top_nonmetal_short"][:10]
                ],
            },
            "metal_coordination_bonds": {
                "crystals_with_metal_bonds": int(len(m_max_arr)),
                "p50_max_bond_A": round(float(np.percentile(m_max_arr, 50)), 4),
                "p99_max_bond_A": round(float(np.percentile(m_max_arr, 99)), 4),
                "max_bond_A_before_filter": round(float(np.max(m_max_arr)), 4),
                "crystals_failing_metal_filter": int((~m_ok).sum()),
                "top_10_longest_metal_bonds": [
                    {"sample_id": sid, "bond": f"{fmt_elem(z1)}-{fmt_elem(z2)}", "dist_A": round(d, 4)}
                    for d, sid, z1, z2 in bond_audit["top_metal_long"][:10]
                ],
            },
            "total_removed_by_clean_bonds_filter": int((~sa2["clean_bonds"]).sum()),
            "after_filter_max_nonmetal_bond_A": round(float(core_all["max_nonmetal_bond_A"].max()), 4),
            "after_filter_min_nonmetal_bond_A": round(float(core_all["min_nonmetal_bond_A"].min()), 4),
            "after_filter_max_metal_bond_A": round(float(core_all["max_metal_bond_A"].max()), 4),
        },
        "subset_counts_by_split": {
            "raw_65040_single_asm_2state_nondegen_dedup": split_counts(raw_65040),
            "raw_T_R10_nondegen_before_bond_filter": split_counts(raw_T_R10_nondegen),
            "phase1_core_ALL_qualified_incl_neardegen": split_counts(core_all),
            "phase1_core_non_degenerate_only": split_counts(core_nondegen),
            "phase1_core_near_degenerate_only": split_counts(core_neardegen),
        },
        "unbiased_variable_temperature_eval": {
            "total_families_dT_ge_20K": int(len(vt_fam_set)),
            "total_determinations": int(len(vt_df)),
            "by_split": {
                sp: {
                    "families": int(vt_df[vt_df["split"] == sp]["refcode_family"].nunique()),
                    "determinations": int((vt_df["split"] == sp).sum()),
                }
                for sp in ["train", "val", "test"]
            },
        },
        "outputs": {
            "phase1_core_index": str(core_pq),
            "phase1_vt_eval_index": str(vt_pq),
        },
    }

    rep_path = out_dir / "phase1_curation_audit.json"
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(audit_report, f, indent=2, ensure_ascii=False)

    print(f"\n[07_curate] DONE in {time.time() - t0:.1f}s -> {rep_path}")
    print(f"  Bond outliers removed (out of 80,707): nonmetal={(~nm_ok).sum()}, metal={(~m_ok).sum()}, union={(~sa2['clean_bonds']).sum()}")
    for name, sc in audit_report["subset_counts_by_split"].items():
        print(f"  {name:44s}: total={sc['total']:6,d} | train={sc['train']['n']:6,d} | val={sc['val']['n']:5,d} | test={sc['test']['n']:5,d}")
    print(f"  Unbiased VT eval families (dT>=20K, no dOcc filter): {len(vt_fam_set):,} families ({len(vt_df):,} determinations)")


if __name__ == "__main__":
    main()
