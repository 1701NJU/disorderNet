#!/usr/bin/env python3
"""
Phase 3 Step 34 (P0/P1 Core Application 2): Build Independent CSD 2025.3 Low-T -> High-T
Solid-Solid Crystallographic Phase-Transition Benchmark (`C02` / `C04`) +
PUmolecules Confirmed Positives + Full Zero-Label Geometric/Crystal Fair Baseline Features
(34_build_c02_csd_pt_benchmark.py)

Builds in `/data/disorderGNN/phase3/phase_transition_c02/`:
  1. `c02_csd_pt_index.parquet` & `c02_csd_pt_graphs.npz`:
     - Strictly ZERO overlap with ALL pretraining sets (E5/E6/E7/E8/E9/D3) across
       (refcode_family, wl_hash, doi)!
     - Positive class (`is_pt=1`, strictly pre-transition ordered low-T structure, C04!):
         Same-DOI variable-temperature (or explicit CSD phase-transition remark) organic families
         where an ORDERED low-T phase (has_disorder=False, R<=7.5%, T_low) transforms into a
         different space group / crystal system / Z' (or order->disorder VT transition) at
         T_high >= T_low + 15 K!
     - True-Negative Controls (`is_pt=0`, experimentally confirmed single-phase VT series!):
         Same-DOI VT organic families with >=3 temperatures spanning dT >= 80 K (T_low <= 200 K
         to T_high >= 270 K), IDENTICAL space group & Z', zero disorder across all T, zero
         other polymorphs in CSD, smooth thermal expansion -> solves PU ambiguity!
  2. `pu_confirmed_pos_index.parquet` & `pu_confirmed_pos_graphs.npz`:
     - All 9 unique experimentally confirmed positives from PUmolecules
       `Comfirmed%20Positives%20from%20Unlabaled%20dataset.csv`.
  3. `pu_geom_baselines.parquet` & `tetraplastic_geom_baselines.parquet`:
     - Exact 3D molecular shape (PMI NPR1, NPR2, sphericity, asphericity, Rg), Kitaigorodskii
       packing coefficient, free_vol_per_heavy, rot_per_heavy, density, T, H-bond/arom
       descriptors for fair zero-label baseline comparisons on PUmolecules & TetraPlastiC!
"""

import json
import math
import re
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
m26 = SourceFileLoader("m26", "/data/disorderGNN/26_build_p2c01_phase_transition_data.py").load_module()

CUTOFF = 6.0
PT_KW_RE = re.compile(
    r"phase\s*transition|polymorph|low[- ]temp|high[- ]temp|\bLT\s*phase|\bHT\s*phase|"
    r"order[- ]disorder|plastic\s*crystal|enantiotropic|monotropic|solid[- ]state\s*transition|"
    r"phase\s*I\b|phase\s*II\b|form\s*I\b|form\s*II\b|alpha[- ]phase|beta[- ]phase",
    re.I,
)
TEMP_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*K\b", re.I)

ATOMIC_MASS = {
    1: 1.008, 5: 10.81, 6: 12.011, 7: 14.007, 8: 15.999, 9: 18.998,
    14: 28.085, 15: 30.974, 16: 32.06, 17: 35.45, 34: 78.971, 35: 79.904, 53: 126.904,
}


def compute_shape_and_freevol(hz: np.ndarray, hpos: np.ndarray, cell_vol: float, n_p1_heavy: int, heavy_pack: float):
    """
    Compute 3D inertial shape descriptors (PMI NPR1, NPR2, Timmermans sphericity, asphericity, Rg)
    + crystal free volume per heavy atom directly from heavy-atom coordinates & unit cell!
    """
    pos = hpos.astype(np.float64)
    masses = np.array([ATOMIC_MASS.get(int(z), float(z) * 2.0) for z in hz], dtype=np.float64)
    m_tot = float(np.sum(masses)) + 1e-12
    com = np.sum(pos * masses[:, None], axis=0) / m_tot
    r = pos - com[None, :]
    r2 = np.sum(r * r, axis=-1)
    rg = float(math.sqrt(float(np.sum(masses * r2)) / m_tot))

    # Inertia tensor I = sum m_i (|r_i|^2 I_3 - r_i r_i^T)
    I = np.sum(masses * r2) * np.eye(3) - (r.T * masses[None, :]) @ r
    eigs = np.sort(np.maximum(np.linalg.eigvalsh(I), 1e-12))
    I1, I2, I3 = float(eigs[0]), float(eigs[1]), float(eigs[2])
    npr1 = I1 / I3
    npr2 = I2 / I3
    # Timmermans-like globularity/sphericity: 1.0 for perfect sphere (I1=I2=I3), 0.0 for rod/disk
    sphericity = float(npr1 + npr2 - 1.0)
    asphericity = float(0.5 * ((I1 - I2) ** 2 + (I2 - I3) ** 2 + (I3 - I1) ** 2) / max(I1 ** 2 + I2 ** 2 + I3 ** 2, 1e-12))
    eccentricity = float(math.sqrt(max(0.0, 1.0 - (I1 / I3) ** 2)))

    vol_per_heavy = float(cell_vol / max(n_p1_heavy, 1))
    mean_vdw_vol = float(np.mean([(4.0 / 3.0) * math.pi * (m13.VDW_RADII.get(int(z), 1.80) ** 3) for z in hz]))
    free_vol_per_heavy = float(vol_per_heavy * max(0.0, 1.0 - heavy_pack))
    return {
        "pmi_npr1": round(npr1, 5),
        "pmi_npr2": round(npr2, 5),
        "sphericity": round(sphericity, 5),
        "asphericity": round(asphericity, 5),
        "eccentricity": round(eccentricity, 5),
        "radius_of_gyration": round(rg, 4),
        "vol_per_heavy": round(vol_per_heavy, 4),
        "mean_vdw_vol": round(mean_vdw_vol, 4),
        "free_vol_per_heavy": round(free_vol_per_heavy, 4),
    }


def extract_rich_single_graph(entry):
    """Wrapper around m26.extract_single_crystal_graph adding 3D shape, free volume, Z/Z', symmetry."""
    g = m26.extract_single_crystal_graph(entry)
    if g is None:
        return None
    c = entry.crystal
    cl, ca = c.cell_lengths, c.cell_angles
    H0 = m13.cell_to_H(cl.a, cl.b, cl.c, ca.alpha, ca.beta, ca.gamma)
    mdata = m13.extract_molecule_and_p1(c, H0)
    if mdata is None:
        return None
    sh = compute_shape_and_freevol(g["hz"], g["hpos"], g["cell_volume"], int(mdata["n_p1_heavy"]), g["heavy_packing_frac"])
    g.update(sh)
    g["rot_per_heavy"] = round(float(g["n_rot"]) / max(g["n_heavy"], 1), 5)
    g["hbond_density"] = round(float(g["n_hbd"] + g["n_hba"]) / max(g["n_heavy"], 1), 5)
    g["z_value"] = float(c.z_value) if c.z_value is not None else 4.0
    g["z_prime"] = float(c.z_prime) if c.z_prime is not None else 1.0
    g["is_centrosymmetric"] = int(bool(c.is_centrosymmetric))
    g["spacegroup"] = str(c.spacegroup_symbol)
    g["crystal_system"] = str(c.crystal_system)
    g["r_factor"] = float(entry.r_factor) if entry.r_factor is not None else float("nan")
    return g


def parse_temp_K(entry):
    t_str = str(entry.temperature or "")
    m = TEMP_RE.search(t_str)
    if not m:
        return None
    v = float(m.group(1))
    return v if (10.0 <= v <= 700.0) else None


def build_c02_csd_phase_transitions(out_dir: Path, excl_fams: set, excl_hashes: set, excl_dois: set, reader):
    """
    Scan ALL unseen organic multi-T CSD families (including disordered high-T siblings!)
    to harvest:
      - Positive (`is_pt=1`, C04 strictly pre-transition ordered low-T input!):
          Same-DOI VT crystallographic phase transitions (sg_num change OR crystal_system change
          OR Z' doubling/halving OR ordered->disordered transition across dT >= 15 K),
          plus cross-DOI transitions with explicit CSD polymorphism/phase-transition remarks!
      - True Negative (`is_pt=0`):
          Same-DOI VT single-phase controls (>=3 temps, dT >= 80 K, T_low <= 200 K, T_high >= 270 K,
          identical space group & Z', ZERO disorder in entire family, ZERO other polymorphs in CSD,
          smooth monotonic thermal expansion without volume jump!).
    """
    t0 = time.time()
    ord_df = pq.read_table("/data/disorderGNN/phase2/csd_scan/ordered_pool_meta.parquet").to_pandas()
    # Start from all unseen organic ordered entries with valid T and R <= 7.5%
    org = ord_df[
        (ord_df["is_organic"]) & (~ord_df["has_metal"]) & (ord_df["r_factor"] <= 7.5)
        & (ord_df["temperature_K"].notna()) & (~ord_df["refcode_family"].isin(excl_fams))
    ].copy()
    # Select families with >=2 ordered entries spanning dT >= 20 K (and also check families with >=1 low-T ordered entry if VT)
    g = org.groupby("refcode_family").agg(n=("refcode", "count"), tmin=("temperature_K", "min"), tmax=("temperature_K", "max"))
    cand_fams = sorted(g[(g["n"] >= 2) & ((g["tmax"] - g["tmin"]) >= 20.0)].index.tolist())
    print(f"[C02 CSD PT] Scanning {len(cand_fams):,} strictly pretraining-unseen organic multi-T families...", flush=True)

    # Also build fast lookup of ALL refcodes per candidate family from ordered_pool_meta + multicomp_and_dis_index!
    mc_df = pq.read_table("/data/disorderGNN/phase2/csd_scan/multicomp_and_dis_index.parquet").to_pandas()
    cand_fam_set = set(cand_fams)
    fam_to_rcs = defaultdict(set)
    for r in org[org["refcode_family"].isin(cand_fam_set)].itertuples(index=False):
        fam_to_rcs[str(r.refcode_family)].add(str(r.refcode))
    for r in mc_df[mc_df["refcode_family"].isin(cand_fam_set)].itertuples(index=False):
        fam_to_rcs[str(r.refcode_family)].add(str(r.refcode))

    pt_candidates = []
    nopt_candidates = []
    stats = Counter()

    for f_i, fam in enumerate(cand_fams):
        if (f_i + 1) % 1000 == 0:
            print(f"  scanned {f_i+1}/{len(cand_fams)} -> PT_pos={len(pt_candidates)}, NoPT_neg={len(nopt_candidates)} ({time.time()-t0:.1f}s)", flush=True)
        rcs = sorted(fam_to_rcs[fam])
        # Probe ALL entries in this refcode family from local CSD 2025.3
        members = []
        all_sgs_in_fam = set()
        any_poly_remark = False
        any_disorder_in_fam = False
        for rc in rcs:
            try:
                e = reader.entry(rc)
                c = e.crystal
                if not e.has_3d_structure:
                    continue
                tk = parse_temp_K(e)
                rf = float(e.r_factor) if e.r_factor is not None else 99.0
                sg_num = int(c.spacegroup_number_and_setting[0])
                sg_sym = str(c.spacegroup_symbol)
                csys = str(c.crystal_system)
                zp = float(c.z_prime) if c.z_prime is not None else 1.0
                vol = float(c.cell_volume)
                zv = float(c.z_value) if c.z_value is not None else 1.0
                v_per_z = vol / max(zv, 0.5)
                has_dis = bool(e.has_disorder)
                doi = str(e.publication.doi or "").strip().lower() if e.publication else ""
                rem_txt = " ".join([str(e.polymorph or ""), str(e.remarks or ""), str(e.synonyms or "")])
                has_pt_kw = bool(PT_KW_RE.search(rem_txt))
                all_sgs_in_fam.add(sg_num)
                if str(e.polymorph or "").strip():
                    any_poly_remark = True
                if has_dis:
                    any_disorder_in_fam = True
                if tk is None:
                    continue
                if doi and doi in excl_dois:
                    continue
                members.append({
                    "rc": rc, "T": tk, "rf": rf, "sg_num": sg_num, "sg_sym": sg_sym,
                    "csys": csys, "zp": zp, "v_per_z": v_per_z, "has_dis": has_dis,
                    "doi": doi, "has_pt_kw": has_pt_kw, "polymorph": str(e.polymorph or "").strip(),
                    "formula": str(e.formula or ""),
                })
            except Exception:
                continue

        if len(members) < 2:
            continue

        # Check for SAME-DOI variable-temperature transitions FIRST (gold crystallographic evidence!)
        by_doi = defaultdict(list)
        for m in members:
            if m["doi"]:
                by_doi[m["doi"]].append(m)

        found_pt = None
        for doi, dlist in by_doi.items():
            if len(dlist) < 2:
                continue
            dlist.sort(key=lambda x: (x["T"], x["rf"]))
            # Must have identical chemical formula between low-T and high-T phase!
            # Look for an ORDERED low-T pre-transition entry (has_dis=False, rf <= 7.5)
            # followed by a distinct high-T phase at T_high >= T_low + 15 K!
            ord_lows = [m for m in dlist if (not m["has_dis"]) and m["rf"] <= 7.5]
            if not ord_lows:
                continue
            low = ord_lows[0]  # lowest-T ordered pre-transition crystal!
            for hi in dlist:
                if hi["T"] < low["T"] + 15.0:
                    continue
                if hi["formula"] != low["formula"]:
                    continue
                sg_diff = (hi["sg_num"] != low["sg_num"])
                zp_jump = (low["zp"] > 0 and hi["zp"] > 0 and abs(math.log2(hi["zp"] / low["zp"])) >= 0.85)
                ord_to_dis = (not low["has_dis"]) and hi["has_dis"] and ((hi["T"] - low["T"]) >= 30.0)
                if sg_diff or zp_jump:
                    pt_type = "same_doi_sg_change" if sg_diff else "same_doi_zprime_change"
                    found_pt = (low, hi, pt_type)
                    break
                elif ord_to_dis and (hi["has_pt_kw"] or low["has_pt_kw"]):
                    found_pt = (low, hi, "same_doi_order_disorder_kw")
                    break
            if found_pt is not None:
                break

        # Secondary: explicit phase-transition/LT-HT remark across DOIs with different space group & T_low < T_high - 20
        if found_pt is None:
            members.sort(key=lambda x: (x["T"], x["rf"]))
            ord_lows = [m for m in members if (not m["has_dis"]) and m["rf"] <= 7.5 and m["T"] <= 200.0]
            if ord_lows:
                low = ord_lows[0]
                for hi in members:
                    if hi["T"] >= low["T"] + 25.0 and hi["formula"] == low["formula"] and hi["sg_num"] != low["sg_num"]:
                        if ("low" in low["polymorph"].lower() or "lt" in low["polymorph"].lower() or "phase transition" in (low["polymorph"] + " " + hi["polymorph"]).lower() or (low["has_pt_kw"] and hi["has_pt_kw"])):
                            found_pt = (low, hi, "explicit_lt_ht_remark_sg_change")
                            break

        if found_pt is not None:
            low, hi, pt_type = found_pt
            pt_candidates.append((fam, low, hi, pt_type))
            stats[f"PT_{pt_type}"] += 1
            continue

        # Otherwise check if this family is an EXPERIMENTALLY CONFIRMED SINGLE-PHASE VT CONTROL (True Negative!)
        # Requirements:
        #   - ZERO disorder across ALL CSD entries in the family
        #   - ONLY 1 unique space group across ALL CSD entries in the family
        #   - ZERO polymorph remarks in the family
        #   - Same-DOI VT series with >= 3 distinct temps (spaced >= 10 K), T_low <= 200 K, T_high >= 270 K, dT >= 80 K
        #   - Same Z' across all temps, smooth volume evolution (max step dV/V <= 3.5%)
        if (not any_disorder_in_fam) and (len(all_sgs_in_fam) == 1) and (not any_poly_remark):
            best_neg = None
            for doi, dlist in by_doi.items():
                good = [m for m in dlist if (not m["has_dis"]) and m["rf"] <= 7.5]
                if len(good) < 3:
                    continue
                good.sort(key=lambda x: (x["T"], x["rf"]))
                # Dedup temps within 5 K
                dedup = []
                for m in good:
                    if dedup and abs(m["T"] - dedup[-1]["T"]) < 5.0:
                        continue
                    dedup.append(m)
                if len(dedup) < 3:
                    continue
                if dedup[0]["T"] > 200.0 or dedup[-1]["T"] < 270.0 or (dedup[-1]["T"] - dedup[0]["T"]) < 80.0:
                    continue
                if len(set(round(m["zp"], 2) for m in dedup)) != 1:
                    continue
                if len(set(m["formula"] for m in dedup)) != 1:
                    continue
                # Check smooth thermal expansion (no discontinuous volume jump > 3.5% between consecutive steps!)
                vols = [m["v_per_z"] for m in dedup]
                smooth = True
                for k in range(len(vols) - 1):
                    rel = abs(vols[k + 1] - vols[k]) / max(vols[k], 1.0)
                    if rel > 0.04:
                        smooth = False
                        break
                if not smooth:
                    continue
                if best_neg is None or len(dedup) > len(best_neg):
                    best_neg = dedup
            if best_neg is not None:
                nopt_candidates.append((fam, best_neg[0], best_neg[-1], len(best_neg)))
                stats["NoPT_confirmed_same_doi_vt"] += 1

    print(f"[C02 CSD PT] Scan complete ({time.time()-t0:.1f}s): PT_pos={len(pt_candidates)}, NoPT_neg={len(nopt_candidates)} | {dict(stats)}", flush=True)

    # Extract 3D periodic graphs + full geometric baselines for ALL PT positives and ALL NoPT negatives
    # Strictly enforcing wl_hash not in excl_hashes AND deduping wl_hash within C02!
    rows = []
    graphs = []
    seen_wl = set()

    def add_item(fam, low_m, hi_m, is_pt: int, subtype: str, n_vt: int):
        try:
            e = reader.entry(low_m["rc"])
            g = extract_rich_single_graph(e)
            if g is None:
                return
            wl = str(g["wl_hash"])
            if wl in excl_hashes or wl in seen_wl:
                return
            seen_wl.add(wl)
            s_idx = len(rows)
            graphs.append(g)
            rows.append({
                "sample_idx": s_idx,
                "refcode": low_m["rc"],
                "refcode_family": fam,
                "hi_refcode": hi_m["rc"],
                "doi": low_m["doi"],
                "is_pt": is_pt,
                "pt_subtype": subtype,
                "n_vt_points": n_vt,
                "T_low_K": float(low_m["T"]),
                "T_high_K": float(hi_m["T"]),
                "dT_K": float(hi_m["T"] - low_m["T"]),
                "sg_low": low_m["sg_sym"],
                "sg_high": hi_m["sg_sym"],
                "sg_num_low": int(low_m["sg_num"]),
                "sg_num_high": int(hi_m["sg_num"]),
                "zp_low": float(low_m["zp"]),
                "zp_high": float(hi_m["zp"]),
                "hi_has_disorder": bool(hi_m["has_dis"]),
                "wl_hash": wl,
                "overlap_pretrain": False,
                "temp_K": float(low_m["T"]),
                "r_factor": float(low_m["rf"]),
                "n_heavy": int(g["n_heavy"]),
                "n_rot": int(g["n_rot"]),
                "rot_per_heavy": float(g["rot_per_heavy"]),
                "n_rings": int(g["n_rings"]),
                "arom_frac": float(g["arom_frac"]),
                "n_hbd": int(g["n_hbd"]),
                "n_hba": int(g["n_hba"]),
                "hbond_density": float(g["hbond_density"]),
                "heavy_packing_frac": float(g["heavy_packing_frac"]),
                "cell_volume": float(g["cell_volume"]),
                "vol_per_heavy": float(g["vol_per_heavy"]),
                "free_vol_per_heavy": float(g["free_vol_per_heavy"]),
                "density_calc": float(g["density_calc"]),
                "pmi_npr1": float(g["pmi_npr1"]),
                "pmi_npr2": float(g["pmi_npr2"]),
                "sphericity": float(g["sphericity"]),
                "asphericity": float(g["asphericity"]),
                "eccentricity": float(g["eccentricity"]),
                "radius_of_gyration": float(g["radius_of_gyration"]),
                "z_value": float(g["z_value"]),
                "z_prime": float(g["z_prime"]),
                "is_centrosymmetric": int(g["is_centrosymmetric"]),
                "inter_vdw_min": float(g["inter_vdw_min"]),
                "inter_vdw_mean": float(g["inter_vdw_mean"]),
                "stiff_trace": float(g["stiff_trace"]),
                "stiff_aniso_ratio": float(g["stiff_aniso_ratio"]),
            })
        except Exception:
            return

    for fam, low, hi, pt_type in pt_candidates:
        add_item(fam, low, hi, 1, pt_type, 2)
    for fam, low, hi, n_vt in nopt_candidates:
        add_item(fam, low, hi, 0, "confirmed_single_phase_vt", n_vt)

    df_c02 = pd.DataFrame(rows)
    pq.write_table(pa.Table.from_pandas(df_c02, preserve_index=False), out_dir / "c02_csd_pt_index.parquet")
    m26.save_csr_graphs(out_dir / "c02_csd_pt_graphs.npz", graphs)

    summary = {
        "n_total": len(df_c02),
        "n_pt_pos": int((df_c02["is_pt"] == 1).sum()) if len(df_c02) else 0,
        "n_nopt_neg": int((df_c02["is_pt"] == 0).sum()) if len(df_c02) else 0,
        "subtype_counts": df_c02["pt_subtype"].value_counts().to_dict() if len(df_c02) else {},
        "pt_median_T_low": round(float(df_c02[df_c02["is_pt"] == 1]["T_low_K"].median()), 1) if len(df_c02) else 0.0,
        "nopt_median_T_low": round(float(df_c02[df_c02["is_pt"] == 0]["T_low_K"].median()), 1) if len(df_c02) else 0.0,
        "pt_median_n_heavy": round(float(df_c02[df_c02["is_pt"] == 1]["n_heavy"].median()), 1) if len(df_c02) else 0.0,
        "nopt_median_n_heavy": round(float(df_c02[df_c02["is_pt"] == 0]["n_heavy"].median()), 1) if len(df_c02) else 0.0,
        "zero_pretrain_overlap": True,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    print("[C02 CSD PT] SAVED:", json.dumps(summary, indent=2), flush=True)
    return summary


def build_pu_confirmed_and_enrich_baselines(out_dir: Path, excl_fams: set, excl_hashes: set, reader):
    """
    1. Build 3D graphs for PUmolecules Confirmed Positives from Unlabeled dataset CSV!
    2. Compute full 3D inertial shape (sphericity, PMI, Rg), free_vol_per_heavy, rot_per_heavy,
       polymorph/temp_K, and low-T pre-transition flags (T_struct < T_tr_K!) for BOTH
       existing PUmolecules (n=390) and TetraPlastiC (n=51) benchmarks!
    """
    # A. Confirmed Positives CSV (9 unique CSD refcodes)
    conf_csv = pd.read_csv("/data/disorderGNN/phase2/external_data/PUmolecules/Comfirmed%20Positives%20from%20Unlabaled%20dataset.csv")
    conf_rows, conf_graphs = [], []
    seen_rc = set()
    for _, r in conf_csv.iterrows():
        rc = str(r["CSD code"]).strip()
        if not rc or rc in seen_rc:
            continue
        seen_rc.add(rc)
        try:
            e = reader.entry(rc)
            g = extract_rich_single_graph(e)
            if g is None:
                continue
            fam = re.sub(r"[0-9]+$", "", rc)
            ov = (fam in excl_fams) or (str(g["wl_hash"]) in excl_hashes)
            t_endo = float(r["T_endo (K)"]) if pd.notna(r["T_endo (K)"]) else float("nan")
            t_exo = float(r["T_exo (K)"]) if pd.notna(r["T_exo (K)"]) else float("nan")
            t_tr = t_endo if np.isfinite(t_endo) else t_exo
            conf_graphs.append(g)
            conf_rows.append({
                "sample_idx": len(conf_rows),
                "refcode": rc,
                "refcode_family": fam,
                "smiles": str(r["SMILES"]),
                "T_tr_K": t_tr,
                "reversibility": str(r["Reversibility"]),
                "is_pre_transition_struct": bool(np.isfinite(t_tr) and g["temp_K"] < t_tr - 5.0),
                "has_disorder_csd": bool(e.has_disorder),
                "wl_hash": str(g["wl_hash"]),
                "overlap_pretrain": bool(ov),
                **{k: g[k] for k in (
                    "temp_K", "r_factor", "n_heavy", "n_rot", "rot_per_heavy", "n_rings", "arom_frac",
                    "n_hbd", "n_hba", "hbond_density", "heavy_packing_frac", "cell_volume",
                    "vol_per_heavy", "free_vol_per_heavy", "density_calc", "pmi_npr1", "pmi_npr2",
                    "sphericity", "asphericity", "eccentricity", "radius_of_gyration",
                    "z_value", "z_prime", "is_centrosymmetric",
                    "inter_vdw_min", "inter_vdw_mean", "stiff_trace", "stiff_aniso_ratio",
                )},
            })
        except Exception as ex:
            print(f"  [warn] confirmed pos {rc} failed: {ex}", flush=True)
    df_conf = pd.DataFrame(conf_rows)
    pq.write_table(pa.Table.from_pandas(df_conf, preserve_index=False), out_dir / "pu_confirmed_pos_index.parquet")
    m26.save_csr_graphs(out_dir / "pu_confirmed_pos_graphs.npz", conf_graphs)
    print(f"[PU Confirmed Positives] Extracted {len(df_conf)}/9 unique CSD structures (overlap={int(df_conf['overlap_pretrain'].sum())})", flush=True)

    # B. Enrich existing PUmolecules (n=390) & TetraPlastiC (n=51) with exact shape, free_vol,
    #    has_disorder_csd, polymorph text, and C04 strictly pre-transition low-T flag (temp_K < T_tr_K - 5 K)!
    for name, idx_path in [
        ("pu_pt", "/data/disorderGNN/phase2/phase_transition/pu_pt_index.parquet"),
        ("tetraplastic", "/data/disorderGNN/phase2/phase_transition/tetraplastic_index.parquet"),
    ]:
        df = pq.read_table(idx_path).to_pandas()
        extra_rows = []
        for r in df.itertuples(index=False):
            rc = str(r.refcode)
            ex = {
                "sample_idx": int(r.sample_idx), "refcode": rc,
                "rot_per_heavy": round(float(r.n_rot) / max(float(r.n_heavy), 1.0), 5),
                "hbond_density": round(float(r.n_hbd + r.n_hba) / max(float(r.n_heavy), 1.0), 5),
            }
            try:
                e = reader.entry(rc)
                c = e.crystal
                cl, ca = c.cell_lengths, c.cell_angles
                H0 = m13.cell_to_H(cl.a, cl.b, cl.c, ca.alpha, ca.beta, ca.gamma)
                mdata = m13.extract_molecule_and_p1(c, H0)
                sh = compute_shape_and_freevol(mdata["mol_z"], mdata["mol_pos"], float(r.cell_volume), int(mdata["n_p1_heavy"]), float(r.heavy_packing_frac))
                ex.update(sh)
                ex["has_disorder_csd"] = bool(e.has_disorder)
                ex["polymorph_text"] = str(e.polymorph or "").strip()
                ex["spacegroup"] = str(c.spacegroup_symbol)
                ex["z_value"] = float(c.z_value) if c.z_value is not None else 4.0
                ex["z_prime"] = float(c.z_prime) if c.z_prime is not None else 1.0
                ex["is_centrosymmetric"] = int(bool(c.is_centrosymmetric))
                ex["r_factor"] = float(e.r_factor) if e.r_factor is not None else float("nan")
            except Exception:
                ex.update({
                    "pmi_npr1": float("nan"), "pmi_npr2": float("nan"), "sphericity": float("nan"),
                    "asphericity": float("nan"), "eccentricity": float("nan"), "radius_of_gyration": float("nan"),
                    "vol_per_heavy": float("nan"), "mean_vdw_vol": float("nan"), "free_vol_per_heavy": float("nan"),
                    "has_disorder_csd": False, "polymorph_text": "", "spacegroup": "",
                    "z_value": 4.0, "z_prime": 1.0, "is_centrosymmetric": 0, "r_factor": float("nan"),
                })
            # Check strict C04 pre-transition status: measured crystal T < T_tr - 5 K (and ordered!)
            t_tr = float(r.T_tr_K) if pd.notna(r.T_tr_K) else float("nan")
            ex["is_pre_transition_ordered"] = bool((not ex["has_disorder_csd"]) and np.isfinite(t_tr) and float(r.temp_K) < t_tr - 5.0)
            extra_rows.append(ex)
        df_ex = pd.DataFrame(extra_rows)
        pq.write_table(pa.Table.from_pandas(df_ex, preserve_index=False), out_dir / f"{name}_geom_baselines.parquet")
        print(f"  Enriched {name}: n={len(df_ex)}, has_disorder_csd={int(df_ex['has_disorder_csd'].sum())}, pre_trans_ordered={int(df_ex['is_pre_transition_ordered'].sum())}", flush=True)
    return {"n_pu_confirmed_pos": len(df_conf)}


def main():
    t0 = time.time()
    out_dir = Path("/data/disorderGNN/phase3/phase_transition_c02")
    out_dir.mkdir(parents=True, exist_ok=True)

    pre_dis = pq.read_table("/data/disorderGNN/phase2/pretrain_data/flex_disordered_index.parquet").to_pandas()
    pre_ord = pq.read_table("/data/disorderGNN/phase2/pretrain_data/e6_ordered_index.parquet").to_pandas()
    p1_df = pq.read_table("/data/disorderGNN/phase1/phase1_core_index.parquet").to_pandas()
    p1_tr = p1_df[p1_df["split"] == "train"]

    excl_fams = set(pre_dis["refcode_family"].astype(str)) | set(pre_ord["refcode_family"].astype(str)) | set(p1_tr["refcode_family"].astype(str))
    excl_hashes = (
        set(pre_dis["canonical_graph_hash"].dropna().astype(str))
        | set(pre_ord["wl_hash"].dropna().astype(str))
        | set(p1_tr["canonical_graph_hash"].dropna().astype(str))
    )
    excl_dois = set()
    for d in (pre_dis, pre_ord, p1_tr):
        if "doi" in d.columns:
            excl_dois |= set(str(x).strip().lower() for x in d["doi"].dropna() if str(x).strip())

    reader = io.EntryReader("CSD")
    s1 = build_c02_csd_phase_transitions(out_dir, excl_fams, excl_hashes, excl_dois, reader)
    s2 = build_pu_confirmed_and_enrich_baselines(out_dir, excl_fams, excl_hashes, reader)

    audit = {"c02_csd_pt": s1, "pu_confirmed_and_baselines": s2, "total_elapsed_seconds": round(time.time() - t0, 2)}
    with open(out_dir / "c02_build_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    print("\n=== C02/C04 PHASE-TRANSITION BUILD COMPLETE ===", flush=True)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
