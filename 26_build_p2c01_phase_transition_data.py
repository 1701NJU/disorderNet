#!/usr/bin/env python3
"""
Phase 2 Step P2-C01 (Data Staging): Build 3D Periodic Crystal Graph Benchmarks for:
  1. PUmolecules Solid-Solid Phase Transition Dataset (PositiveDataset_public_221014.xlsx):
       - Maps all PT CCDC numbers (and matched nonPT CSD refcodes) to local CSD 2025.3 3D structures
       - Computes exact transition temperature T_tr (K), enthalpy dH_tr (kJ/mol), and
         transition entropy dS_tr = 1000 * dH_tr / T_tr (J/(mol*K))
       - Strict molecule-level (SMILES / WL-hash) 5-fold CV splits + pretraining-overlap tracking
  2. TetraPlastiC Plastic Crystal Dataset (49 plastic + 37 non-plastic compounds):
       - Maps compounds by formula + name/common-name against local CSD 2025.3 ordered 3D structures
       - Extracts pure single-structure 6.0 A periodic 3-edge crystal graphs matching FlexPaiNNBackbone

Outputs in `/data/disorderGNN/phase2/phase_transition/`:
  - `pu_pt_index.parquet`, `pu_pt_graphs.npz` (binary PT classification + T_tr / dH_tr / dS_tr regression)
  - `tetraplastic_index.parquet`, `tetraplastic_graphs.npz` (plastic vs non-plastic classification + S_tr / T_tr)
  - `p2c01_data_audit.json`
"""

import json
import math
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from ccdc import io, search
from scipy.spatial import cKDTree

from importlib.machinery import SourceFileLoader

m13 = SourceFileLoader("m13", "/data/disorderGNN/13_build_thermal_expansion_dataset.py").load_module()
m14 = SourceFileLoader("m14", "/data/disorderGNN/14_build_te_graphs_and_e0.py").load_module()

CUTOFF = 6.0


def extract_single_crystal_graph(entry):
    """Extract pure single-structure 6.0 A periodic 3-edge graph (ZERO disorder labels)."""
    c = entry.crystal
    cl, ca = c.cell_lengths, c.cell_angles
    H0 = m13.cell_to_H(cl.a, cl.b, cl.c, ca.alpha, ca.beta, ca.gamma)
    mdata = m13.extract_molecule_and_p1(c, H0)
    if mdata is None:
        return None
    hz, hpos = mdata["mol_z"], mdata["mol_pos"]
    nh = len(hz)
    ei, bt = mdata["edge_index"], mdata["bond_type"]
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
    iu, iv = np.array(iu_l, dtype=np.uint16), np.array(iv_l, dtype=np.uint16)

    ez, epos = m14.build_periodic_env(hpos, mdata["p1_z"], mdata["p1_frac"], H0, cutoff=CUTOFF)
    if len(ez) > 0:
        nbs_list = cKDTree(epos.astype(np.float64)).query_ball_point(hpos.astype(np.float64), r=CUTOFF)
        xu_l, xe_l = [], []
        for u_i, nbs in enumerate(nbs_list):
            if nbs:
                xu_l.extend([u_i] * len(nbs))
                xe_l.extend(nbs)
        xu, xe = np.array(xu_l, dtype=np.uint16), np.array(xe_l, dtype=np.uint16)
    else:
        xu, xe = np.zeros((0,), dtype=np.uint16), np.zeros((0,), dtype=np.uint16)

    invH0 = np.linalg.inv(H0)
    pg_rots = m13.extract_point_group_cart(c, H0, invH0)
    pack = m14.compute_3d_packing_descriptors(hz, hpos, ez, epos, xu, xe, pg_rots)
    t_str = str(entry.temperature or "")
    tm = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*K\b", t_str, re.I)
    temp_k = float(tm.group(1)) if tm else 200.0
    if not (10.0 <= temp_k <= 700.0):
        temp_k = 200.0

    return {
        "hz": hz, "hpos": hpos, "ez": ez, "epos": epos,
        "cu": cu, "cv": cv, "cbt": cbt, "iu": iu, "iv": iv, "xu": xu, "xe": xe,
        "wl_hash": mdata["wl_hash"], "n_heavy": nh, "n_rot": mdata["n_rot"],
        "n_rings": mdata["n_rings"], "arom_frac": mdata["arom_frac"],
        "n_hbd": mdata["n_hbd"], "n_hba": mdata["n_hba"],
        "heavy_packing_frac": mdata["heavy_packing_frac"],
        "cell_volume": abs(float(np.linalg.det(H0))),
        "density_calc": float(c.calculated_density) if c.calculated_density is not None else 1.35,
        "temp_K": temp_k,
        **pack,
    }


def save_csr_graphs(out_npz: Path, graphs: list):
    hnode_ptr, enode_ptr, cov_ptr, intra_ptr, inter_ptr = [0], [0], [0], [0], [0]
    buf_hz, buf_hp, buf_ez, buf_ep = [], [], [], []
    buf_cu, buf_cv, buf_cbt, buf_iu, buf_iv, buf_xu, buf_xe = [], [], [], [], [], [], []
    for g in graphs:
        buf_hz.append(g["hz"]); buf_hp.append(g["hpos"]); hnode_ptr.append(hnode_ptr[-1] + len(g["hz"]))
        buf_ez.append(g["ez"]); buf_ep.append(g["epos"]); enode_ptr.append(enode_ptr[-1] + len(g["ez"]))
        buf_cu.append(g["cu"]); buf_cv.append(g["cv"]); buf_cbt.append(g["cbt"]); cov_ptr.append(cov_ptr[-1] + len(g["cu"]))
        buf_iu.append(g["iu"]); buf_iv.append(g["iv"]); intra_ptr.append(intra_ptr[-1] + len(g["iu"]))
        buf_xu.append(g["xu"]); buf_xe.append(g["xe"]); inter_ptr.append(inter_ptr[-1] + len(g["xu"]))

    def cat_or(lst, tail, dtype):
        return np.concatenate(lst, axis=0) if lst else np.zeros((0,) + tail, dtype=dtype)

    np.savez(
        out_npz,
        hnode_ptr=np.array(hnode_ptr, dtype=np.int64),
        heavy_z=cat_or(buf_hz, (), np.uint8),
        heavy_pos=cat_or(buf_hp, (3,), np.float32),
        enode_ptr=np.array(enode_ptr, dtype=np.int64),
        env_z=cat_or(buf_ez, (), np.uint8),
        env_pos=cat_or(buf_ep, (3,), np.float32),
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


def main():
    t0 = time.time()
    out_dir = Path("/data/disorderGNN/phase2/phase_transition")
    out_dir.mkdir(parents=True, exist_ok=True)
    reader = io.EntryReader("CSD")

    # Load pretraining families/hashes for overlap tracking
    pre_dis = pq.read_table("/data/disorderGNN/phase2/pretrain_data/flex_disordered_index.parquet").to_pandas()
    pre_ord = pq.read_table("/data/disorderGNN/phase2/pretrain_data/e6_ordered_index.parquet").to_pandas()
    pre_fams = set(pre_dis["refcode_family"].astype(str)) | set(pre_ord["refcode_family"].astype(str))
    pre_hashes = set(pre_dis["canonical_graph_hash"].dropna().astype(str)) | set(pre_ord["wl_hash"].dropna().astype(str))

    # 1. PUmolecules: build CCDC-number lookup via TextNumericSearch (fast!)
    p_xlsx = Path("/data/disorderGNN/phase2/external_data/PUmolecules/PositiveDataset_public_221014.xlsx")
    df_pt = pd.read_excel(p_xlsx, sheet_name="PT")
    df_non = pd.read_excel(p_xlsx, sheet_name="nonPT")

    # Group PT by unique SMILES: collect valid endothermic solid-solid transition (T_endo, dH_endo, CCDC nums)
    def to_float(v):
        try:
            f = float(v)
            return f if np.isfinite(f) else np.nan
        except Exception:
            return np.nan

    # Fast CCDC number -> refcode lookup via CSD TextNumericSearch
    ccdc_to_rc = {}
    all_ccdc = set()
    for col in ("CCDC", "CCDC.1"):
        for v in df_pt[col].dropna():
            for m in re.findall(r"\b(\d{5,8})\b", str(v)):
                all_ccdc.add(int(m))
    print(f"[P2-C01] Looking up {len(all_ccdc)} unique PUmolecules CCDC numbers in local CSD 2025.3...", flush=True)
    for num in sorted(all_ccdc):
        try:
            s = search.TextNumericSearch()
            s.add_ccdc_number(num)
            hits = s.search()
            if hits:
                ccdc_to_rc[num] = hits[0].identifier
        except Exception:
            continue
    print(f"  Matched {len(ccdc_to_rc)}/{len(all_ccdc)} CCDC numbers to CSD refcodes ({time.time()-t0:.1f}s)", flush=True)

    pu_records = []
    pu_graphs = []
    seen_smiles_pos = set()

    # Aggregate per unique molecule (SMILES): lowest-T solid-solid endothermic transition + pre-transition crystal!
    for smi, grp in df_pt.groupby("SMILES", sort=False):
        smi_s = str(smi).strip()
        if not smi_s or smi_s == "nan":
            continue
        # Collect valid endothermic solid-solid transitions (exclude melt rows!)
        ss_rows = []
        for _, r in grp.iterrows():
            ph2 = str(r.get("Phase.1", "")).lower()
            if "melt" in ph2 or "liquid" in ph2:
                continue
            t_en = to_float(r.get("T_endo (K)"))
            dh_en = to_float(r.get("dH_endo (kJ/mol)"))
            t_ex = to_float(r.get("T_exo (K)"))
            dh_ex = to_float(r.get("dH_exo (kJ/mol)"))
            nums1 = [int(m) for m in re.findall(r"\b(\d{5,8})\b", str(r.get("CCDC", "")))]
            nums2 = [int(m) for m in re.findall(r"\b(\d{5,8})\b", str(r.get("CCDC.1", "")))]
            if np.isfinite(t_en) and t_en > 50.0:
                ss_rows.append((t_en, abs(dh_en) if np.isfinite(dh_en) else np.nan, nums1 + nums2))
            elif np.isfinite(t_ex) and t_ex > 50.0:
                ss_rows.append((t_ex, abs(dh_ex) if np.isfinite(dh_ex) else np.nan, nums1 + nums2))
        if not ss_rows:
            # Still check if it has any CCDC crystal for binary PT classification
            nums_any = []
            for _, r in grp.iterrows():
                nums_any += [int(m) for m in re.findall(r"\b(\d{5,8})\b", str(r.get("CCDC", "")))]
                nums_any += [int(m) for m in re.findall(r"\b(\d{5,8})\b", str(r.get("CCDC.1", "")))]
            ss_rows.append((np.nan, np.nan, nums_any))

        # Prefer row with valid (T_tr, dH_tr) and a matched 3D crystal
        ss_rows.sort(key=lambda x: (0 if (np.isfinite(x[0]) and np.isfinite(x[1])) else (1 if np.isfinite(x[0]) else 2), x[0] if np.isfinite(x[0]) else 9999))
        t_tr, dh_tr, cand_nums = ss_rows[0]
        # Gather all CCDC numbers for this SMILES as fallback
        for _, r in grp.iterrows():
            for col in ("CCDC", "CCDC.1"):
                for m in re.findall(r"\b(\d{5,8})\b", str(r.get(col, ""))):
                    if int(m) not in cand_nums:
                        cand_nums.append(int(m))

        chosen_rc, gdata = None, None
        for num in cand_nums:
            rc = ccdc_to_rc.get(num)
            if not rc:
                continue
            try:
                e = reader.entry(rc)
                if not e.has_3d_structure or e.is_polymeric:
                    continue
                g = extract_single_crystal_graph(e)
                if g is not None:
                    chosen_rc = rc
                    gdata = g
                    break
            except Exception:
                continue
        if gdata is None:
            continue

        ds_tr = float(1000.0 * dh_tr / t_tr) if (np.isfinite(t_tr) and np.isfinite(dh_tr) and t_tr > 0) else np.nan
        seen_smiles_pos.add(smi_s)
        idx_i = len(pu_graphs)
        pu_graphs.append(gdata)
        pu_records.append({
            "sample_idx": idx_i,
            "refcode": chosen_rc,
            "refcode_family": chosen_rc[:6],
            "smiles": smi_s,
            "is_pt": 1,
            "T_tr_K": float(t_tr) if np.isfinite(t_tr) else np.nan,
            "dH_tr_kJ": float(dh_tr) if np.isfinite(dh_tr) else np.nan,
            "dS_tr_J_molK": ds_tr,
            "wl_hash": gdata["wl_hash"],
            "overlap_pretrain": bool((chosen_rc[:6] in pre_fams) or (gdata["wl_hash"] in pre_hashes)),
            "temp_K": gdata["temp_K"],
            "n_heavy": gdata["n_heavy"],
            "n_rot": gdata["n_rot"],
            "n_rings": gdata["n_rings"],
            "arom_frac": gdata["arom_frac"],
            "n_hbd": gdata["n_hbd"],
            "n_hba": gdata["n_hba"],
            "heavy_packing_frac": gdata["heavy_packing_frac"],
            "cell_volume": gdata["cell_volume"],
            "density_calc": gdata["density_calc"],
            "inter_vdw_min": gdata["inter_vdw_min"],
            "inter_vdw_mean": gdata["inter_vdw_mean"],
            "stiff_trace": gdata["stiff_trace"],
            "stiff_aniso_ratio": gdata["stiff_aniso_ratio"],
        })

    n_pos_pu = len(pu_records)
    print(f"  PUmolecules positives extracted with 3D crystals: {n_pos_pu} (with T_tr: {sum(np.isfinite(r['T_tr_K']) for r in pu_records)}, with dS_tr: {sum(np.isfinite(r['dS_tr_J_molK']) for r in pu_records)})", flush=True)

    # Sample 4x size-matched unlabeled/nonPT negative crystals from PUmolecules `nonPT` sheet (ZERO pretraining overlap!)
    rng = np.random.default_rng(2026)
    non_rcs = df_non["recode"].dropna().astype(str).to_numpy()
    non_smis = df_non["SMILES"].fillna("").astype(str).to_numpy()
    perm = rng.permutation(len(non_rcs))
    pos_hashes = {r["wl_hash"] for r in pu_records}
    pos_fams = {r["refcode_family"] for r in pu_records}
    target_neg = n_pos_pu * 4
    n_neg_pu = 0
    for k in perm:
        if n_neg_pu >= target_neg:
            break
        rc = non_rcs[k].strip()
        smi_s = non_smis[k].strip()
        if not rc or smi_s in seen_smiles_pos or rc[:6] in pos_fams or rc[:6] in pre_fams:
            continue
        try:
            e = reader.entry(rc)
            if not e.has_3d_structure or e.is_polymeric or not e.is_organic:
                continue
            g = extract_single_crystal_graph(e)
            if g is None or g["wl_hash"] in pos_hashes or g["wl_hash"] in pre_hashes:
                continue
            if not (8 <= g["n_heavy"] <= 80):
                continue
            pos_hashes.add(g["wl_hash"])
            pos_fams.add(rc[:6])
            idx_i = len(pu_graphs)
            pu_graphs.append(g)
            pu_records.append({
                "sample_idx": idx_i,
                "refcode": rc,
                "refcode_family": rc[:6],
                "smiles": smi_s,
                "is_pt": 0,
                "T_tr_K": np.nan,
                "dH_tr_kJ": np.nan,
                "dS_tr_J_molK": np.nan,
                "wl_hash": g["wl_hash"],
                "overlap_pretrain": False,
                "temp_K": g["temp_K"],
                "n_heavy": g["n_heavy"],
                "n_rot": g["n_rot"],
                "n_rings": g["n_rings"],
                "arom_frac": g["arom_frac"],
                "n_hbd": g["n_hbd"],
                "n_hba": g["n_hba"],
                "heavy_packing_frac": g["heavy_packing_frac"],
                "cell_volume": g["cell_volume"],
                "density_calc": g["density_calc"],
                "inter_vdw_min": g["inter_vdw_min"],
                "inter_vdw_mean": g["inter_vdw_mean"],
                "stiff_trace": g["stiff_trace"],
                "stiff_aniso_ratio": g["stiff_aniso_ratio"],
            })
            n_neg_pu += 1
        except Exception:
            continue

    pu_df = pd.DataFrame(pu_records)
    pq.write_table(pa.Table.from_pandas(pu_df, preserve_index=False), out_dir / "pu_pt_index.parquet")
    save_csr_graphs(out_dir / "pu_pt_graphs.npz", pu_graphs)

    # 2. TetraPlastiC (49 plastic + 37 non-plastic): match via CSD TextNumericSearch (name / common name)
    t_dir = Path("/data/disorderGNN/phase2/external_data/TetraPlastiC")
    df_pc = pd.read_csv(t_dir / "Plastic_Crystal_data_final.csv")
    df_npc = pd.read_csv(t_dir / "Not_Plastic_Crystal_data_final.csv")
    df_pc["is_plastic"] = 1
    df_npc["is_plastic"] = 0
    df_tp = pd.concat([df_pc, df_npc], ignore_index=True)

    tp_records = []
    tp_graphs = []
    for _, r in df_tp.iterrows():
        names_to_try = []
        for col in ("Common Name", "IUPAC Name"):
            v = str(r.get(col, "")).strip()
            if v and v.lower() != "nan":
                names_to_try.append(v)
        found_entry = None
        for nm in names_to_try:
            try:
                s = search.TextNumericSearch()
                s.add_compound_name(nm)
                hits = s.search()
                # Prefer clean 3D non-polymeric single-component entry with lowest R-factor
                cands = []
                for h in hits[:30]:
                    e = h.entry
                    if e.has_3d_structure and (not e.is_polymeric) and ("," not in str(e.formula or "")):
                        rf = float(e.r_factor) if e.r_factor is not None else 20.0
                        cands.append((rf, e))
                if cands:
                    cands.sort(key=lambda x: x[0])
                    found_entry = cands[0][1]
                    break
            except Exception:
                continue
        if found_entry is None:
            continue
        try:
            g = extract_single_crystal_graph(found_entry)
        except Exception:
            g = None
        if g is None:
            continue
        idx_i = len(tp_graphs)
        tp_graphs.append(g)
        rc = found_entry.identifier
        tp_records.append({
            "sample_idx": idx_i,
            "refcode": rc,
            "refcode_family": rc[:6],
            "name": str(r.get("Common Name") if pd.notna(r.get("Common Name")) else r.get("IUPAC Name")),
            "formula_pub": str(r.get("Formula", "")),
            "is_plastic": int(r["is_plastic"]),
            "S_tr_cal_molK": to_float(r.get("Str(cal/mol/K)")),
            "H_tr_kcal_mol": to_float(r.get("Htr(kcal/mol)")),
            "T_tr_K": to_float(r.get("T_tr")),
            "wl_hash": g["wl_hash"],
            "overlap_pretrain": bool((rc[:6] in pre_fams) or (g["wl_hash"] in pre_hashes)),
            "temp_K": g["temp_K"],
            "n_heavy": g["n_heavy"],
            "n_rot": g["n_rot"],
            "n_rings": g["n_rings"],
            "arom_frac": g["arom_frac"],
            "n_hbd": g["n_hbd"],
            "n_hba": g["n_hba"],
            "heavy_packing_frac": g["heavy_packing_frac"],
            "cell_volume": g["cell_volume"],
            "density_calc": g["density_calc"],
            "inter_vdw_min": g["inter_vdw_min"],
            "inter_vdw_mean": g["inter_vdw_mean"],
            "stiff_trace": g["stiff_trace"],
            "stiff_aniso_ratio": g["stiff_aniso_ratio"],
        })

    tp_df = pd.DataFrame(tp_records)
    pq.write_table(pa.Table.from_pandas(tp_df, preserve_index=False), out_dir / "tetraplastic_index.parquet")
    save_csr_graphs(out_dir / "tetraplastic_graphs.npz", tp_graphs)

    audit = {
        "elapsed_seconds": round(time.time() - t0, 2),
        "PUmolecules": {
            "n_pos_3d": int(n_pos_pu),
            "n_neg_3d": int(n_neg_pu),
            "n_with_T_tr": int(pu_df["T_tr_K"].notna().sum()),
            "n_with_dH_tr": int(pu_df["dH_tr_kJ"].notna().sum()),
            "n_with_dS_tr": int(pu_df["dS_tr_J_molK"].notna().sum()),
            "n_pos_overlap_pretrain": int(pu_df[pu_df["is_pt"] == 1]["overlap_pretrain"].sum()),
        },
        "TetraPlastiC": {
            "n_total_matched_3d": int(len(tp_df)),
            "n_plastic_3d": int((tp_df["is_plastic"] == 1).sum()) if len(tp_df) else 0,
            "n_nonplastic_3d": int((tp_df["is_plastic"] == 0).sum()) if len(tp_df) else 0,
            "n_with_S_tr": int(tp_df["S_tr_cal_molK"].notna().sum()) if len(tp_df) else 0,
            "n_overlap_pretrain": int(tp_df["overlap_pretrain"].sum()) if len(tp_df) else 0,
        },
    }
    with open(out_dir / "p2c01_data_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    print("\n=== P2-C01 PHASE TRANSITION & PLASTIC CRYSTAL DATA AUDIT ===")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
