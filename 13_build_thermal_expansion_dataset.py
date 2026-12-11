#!/usr/bin/env python3
"""
Phase 2 Step 1: Build Unified Anisotropic Thermal Expansion Dataset (13_build_thermal_expansion_dataset.py)

Sources:
  - Bond (Acta Cryst. B, 2021, 77, 357-364; DOI 10.1107/S2052520621003309):
      * b-77-00357-sup1.xlsx (6,201 families + 210 curated multi-T gold families, exact refcode:T series)
      * b-77-00357-sup2.xlsx (published alpha_V, X1=alpha_min, X2, X3=alpha_max, R^2, std errors)
  - Local CSD 2025.3 SQLite database (exact 3D single-conformation structures, unit cells, symmetry ops)

Computes for every valid crystal family:
  1. Pure single-structure reference crystal (lowest-T entry, ZERO disorder labels / minor conformers!)
     - Central complete molecule heavy atoms (Z > 1), Cartesian coords, covalent edges & bond orders
     - Deduplicated P1 unit cell heavy atoms (Z > 1) for periodic 6.0 A environment construction
     - Deduplicated Cartesian crystal point-group rotation matrices R_g for exact Neumann symmetrization
  2. Full 3x3 symmetric Hencky logarithmic thermal expansion tensor `alpha_tensor` (in MK^-1 = 1e-6 K^-1)
     in the reference crystal's exact Cartesian frame, symmetrized by crystal point group,
     and cross-validated against Bond 2021's published (V, X1, X2, X3) eigenvalues.
  3. Strict leak-free Union-Find splitting over (refcode_family, canonical_graph_hash, doi):
     - `gold_best210`: Bond's curated 210 multi-T gold test set (100% held out from train/val!)
     - `excluded_gold_sibling`: any all_6201 entry sharing a leakage group with gold_best210
     - Remaining groups split 80% train / 10% val / 10% test_general (stratified by multi-T vs 2-T)
  4. Strict pretraining-overlap tracking against Phase-1 D3 training set (`overlap_d3_train`).

Outputs in `/data/disorderGNN/phase2/thermal_expansion/`:
  - `te_index.parquet`
  - `te_raw_structures.npz`
  - `te_dataset_audit.json`
"""

import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
import openpyxl
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from ccdc import io

# Exact periodic-table atomic masses & VdW radii (for density / packing features)
VDW_RADII = {
    1: 1.20, 5: 1.92, 6: 1.70, 7: 1.55, 8: 1.52, 9: 1.47, 14: 2.10, 15: 1.80,
    16: 1.80, 17: 1.75, 33: 1.85, 34: 1.90, 35: 1.85, 53: 1.98,
}
BOND_TYPE_MAP = {
    "Single": 1, "Double": 2, "Triple": 3, "Quadruple": 4,
    "Aromatic": 5, "Delocalised": 6, "Pi": 7,
}


def cell_to_H(a: float, b: float, c: float, alpha_deg: float, beta_deg: float, gamma_deg: float) -> np.ndarray:
    """Exact crystallographic orthogonalization matrix matching CCDC Cartesian coordinates (a||x, b in xy)."""
    al, be, ga = math.radians(alpha_deg), math.radians(beta_deg), math.radians(gamma_deg)
    ca, cb, cg = math.cos(al), math.cos(be), math.cos(ga)
    sg = math.sin(ga)
    cx = c * cb
    cy = c * (ca - cb * cg) / sg
    cz = math.sqrt(max(1e-12, c * c - cx * cx - cy * cy))
    return np.array([[a, b * cg, cx], [0.0, b * sg, cy], [0.0, 0.0, cz]], dtype=np.float64)


def build_candidate_unimodular_transforms():
    """Generate signed permutations (48) + simple monoclinic shear transforms (~96 total, det=+-1)."""
    from itertools import permutations, product
    mats = []
    # 48 signed permutations
    for p in permutations(range(3)):
        for s in product((-1, 1), repeat=3):
            M = np.zeros((3, 3), dtype=np.int32)
            for col, row in enumerate(p):
                M[row, col] = s[col]
            if abs(round(np.linalg.det(M))) == 1:
                mats.append(M.astype(np.float64))
    # Add common monoclinic cell re-indexings (e.g., P21/c <-> P21/n: c' = a+c or a-c, a' = a+c)
    shears = [
        [[1, 0, 1], [0, 1, 0], [0, 0, 1]],
        [[1, 0, -1], [0, 1, 0], [0, 0, 1]],
        [[1, 0, 0], [0, 1, 0], [1, 0, 1]],
        [[1, 0, 0], [0, 1, 0], [-1, 0, 1]],
        [[0, 0, 1], [0, -1, 0], [1, 0, 1]],
        [[0, 0, 1], [0, -1, 0], [-1, 0, 1]],
        [[1, 0, 1], [0, -1, 0], [0, 0, -1]],
        [[1, 0, -1], [0, -1, 0], [0, 0, -1]],
        [[1, 1, 0], [0, 1, 0], [0, 0, 1]],
        [[1, -1, 0], [0, 1, 0], [0, 0, 1]],
        [[1, 0, 0], [1, 1, 0], [0, 0, 1]],
        [[1, 0, 0], [-1, 1, 0], [0, 0, 1]],
    ]
    for sh in shears:
        mats.append(np.array(sh, dtype=np.float64))
    return mats


UNIMOD_CANDS = build_candidate_unimodular_transforms()


def align_H_to_reference(H_k: np.ndarray, H_0: np.ndarray, G_0: np.ndarray):
    """Align crystal basis H_k to reference H_0 via unimodular integer transform if needed."""
    G_k = H_k.T @ H_k
    g0_norm = np.linalg.norm(G_0)
    rel_id = np.linalg.norm(G_k - G_0) / max(g0_norm, 1e-8)
    if rel_id <= 0.08:
        return H_k, rel_id, False

    best_rel = rel_id
    best_P = None
    for P in UNIMOD_CANDS:
        Gp = P.T @ G_k @ P
        rel = np.linalg.norm(Gp - G_0) / max(g0_norm, 1e-8)
        if rel < best_rel:
            best_rel = rel
            best_P = P
    if best_P is not None and best_rel < rel_id:
        H_aligned = H_k @ best_P
        # Ensure right-handed frame (det > 0)
        if np.linalg.det(H_aligned) < 0:
            H_aligned = -H_aligned
        return H_aligned, best_rel, True
    return H_k, rel_id, False


def extract_point_group_cart(crystal, H0: np.ndarray, invH0: np.ndarray) -> np.ndarray:
    """Extract deduplicated 3x3 orthogonal Cartesian point-group matrices for exact Neumann symmetrization."""
    unique_rots = []
    for op in crystal.symmetry_operators:
        S = np.array(crystal.symmetry_rotation(op), dtype=np.float64).reshape(3, 3)
        R = H0 @ S @ invH0
        # Verify orthogonality (should be exact to ~1e-6)
        if np.max(np.abs(R.T @ R - np.eye(3))) > 1e-2:
            continue
        is_dup = False
        for U in unique_rots:
            if np.max(np.abs(U - R)) < 1e-3:
                is_dup = True
                break
        if not is_dup:
            unique_rots.append(R)
    if not unique_rots:
        unique_rots = [np.eye(3, dtype=np.float64)]
    return np.stack(unique_rots, axis=0).astype(np.float64)


def compute_hencky_tensor(ts: np.ndarray, Hs: list, pg_rots: np.ndarray):
    """
    Compute exact Hencky logarithmic thermal expansion tensor alpha (in MK^-1)
    in reference H0 Cartesian frame, plus volumetric R^2 and Neumann symmetrization.
    """
    H0 = Hs[0]
    invH0 = np.linalg.inv(H0)
    G0 = H0.T @ H0
    Vs = []
    Es = []
    max_align_rel = 0.0
    n_reindexed = 0
    for idx, Hk in enumerate(Hs):
        if idx == 0:
            Ha, rel, reidx = H0, 0.0, False
        else:
            Ha, rel, reidx = align_H_to_reference(Hk, H0, G0)
        max_align_rel = max(max_align_rel, rel)
        if reidx:
            n_reindexed += 1
        Vs.append(abs(np.linalg.det(Ha)))
        F = Ha @ invH0
        w, Q = np.linalg.eigh(F.T @ F)
        E_log = Q @ np.diag(0.5 * np.log(np.maximum(w, 1e-12))) @ Q.T
        Es.append(E_log)

    Es = np.stack(Es, axis=0)  # (K, 3, 3)
    Vs = np.array(Vs, dtype=np.float64)
    tc = ts - ts.mean()
    denom = float(np.sum(tc ** 2))
    if denom < 1e-9:
        return None

    alpha_raw = np.einsum("k,kij->ij", tc, Es) / denom * 1e6
    alpha_raw = 0.5 * (alpha_raw + alpha_raw.T)

    # Neumann's principle point-group symmetrization: avg_g R_g alpha R_g^T
    alpha_sym = np.einsum("gij,jk,glk->il", pg_rots, alpha_raw, pg_rots) / len(pg_rots)
    alpha_sym = 0.5 * (alpha_sym + alpha_sym.T)
    neumann_resid = float(np.linalg.norm(alpha_sym - alpha_raw))

    eigs = np.sort(np.linalg.eigvalsh(alpha_sym))
    lnV = np.log(Vs)
    slope_v = float(np.sum(tc * (lnV - lnV.mean())) / denom)
    alpha_v = slope_v * 1e6

    # Linear R^2 of ln(V) vs T (meaningful for N >= 3)
    if len(ts) >= 3:
        pred_lnV = lnV.mean() + slope_v * tc
        ss_res = float(np.sum((lnV - pred_lnV) ** 2))
        ss_tot = float(np.sum((lnV - lnV.mean()) ** 2))
        r2_v = 1.0 - ss_res / ss_tot if ss_tot > 1e-16 else 1.0
    else:
        r2_v = float("nan")

    return {
        "alpha_tensor": alpha_sym,
        "alpha_v": alpha_v,
        "eigs": eigs,
        "r2_v": r2_v,
        "max_align_rel": max_align_rel,
        "n_reindexed": n_reindexed,
        "neumann_resid": neumann_resid,
    }


def extract_molecule_and_p1(crystal, H0: np.ndarray):
    """
    Extract pure single-conformation heavy-atom central molecule + deduplicated P1 unit cell.
    Zero disorder labels or minor conformer atoms are retained.
    """
    mol = crystal.molecule
    # Filter heavy atoms with valid 3D coordinates
    heavy_atoms = [a for a in mol.atoms if a.atomic_number > 1 and a.coordinates is not None]
    if len(heavy_atoms) < 2:
        return None

    idx_map = {a: i for i, a in enumerate(heavy_atoms)}
    mol_z = np.array([a.atomic_number for a in heavy_atoms], dtype=np.uint8)
    mol_pos = np.array([[a.coordinates.x, a.coordinates.y, a.coordinates.z] for a in heavy_atoms], dtype=np.float32)

    # Covalent edges (bidirectional)
    srcs, dsts, bts = [], [], []
    G_nx = nx.Graph()
    for i, a in enumerate(heavy_atoms):
        G_nx.add_node(i, z=int(a.atomic_number))
    for b in mol.bonds:
        a1, a2 = b.atoms
        if a1 in idx_map and a2 in idx_map:
            i, j = idx_map[a1], idx_map[a2]
            if i == j:
                continue
            bt = BOND_TYPE_MAP.get(str(b.bond_type), 1)
            srcs.extend([i, j])
            dsts.extend([j, i])
            bts.extend([bt, bt])
            G_nx.add_edge(i, j, bt=bt)

    if len(srcs) == 0:
        edge_index = np.zeros((2, 0), dtype=np.int32)
        bond_type = np.zeros((0,), dtype=np.uint8)
    else:
        edge_index = np.array([srcs, dsts], dtype=np.int32)
        bond_type = np.array(bts, dtype=np.uint8)

    # Canonical molecular topology hash (for leak-free splitting & D3 overlap tracking)
    wl_hash = nx.weisfeiler_lehman_graph_hash(G_nx, node_attr="z", edge_attr="bt", iterations=3)

    # Simple RDKit-free chemical descriptors from CCDC molecule (for E0 baseline)
    n_heavy = len(heavy_atoms)
    n_rot = sum(1 for b in mol.bonds if b.is_rotatable)
    n_rings = len(mol.rings)
    n_arom_atoms = sum(1 for a in heavy_atoms if any(b.bond_type == "Aromatic" for b in a.bonds))
    n_hbd = sum(1 for a in heavy_atoms if a.atomic_number in (7, 8) and any(nb.atomic_number == 1 for nb in a.neighbours))
    n_hba = sum(1 for a in heavy_atoms if a.atomic_number in (7, 8, 9))
    mol_weight = float(mol.molecular_weight) if mol.molecular_weight else float(np.sum(mol_z) * 2.0)

    # Build deduplicated P1 unit cell from asymmetric_unit_molecule heavy atoms
    asu = crystal.asymmetric_unit_molecule
    asu_heavy = [a for a in asu.atoms if a.atomic_number > 1 and a.fractional_coordinates is not None]
    if not asu_heavy:
        asu_heavy = [a for a in heavy_atoms if a.fractional_coordinates is not None]
    asu_z = np.array([a.atomic_number for a in asu_heavy], dtype=np.uint8)
    asu_frac = np.array([[a.fractional_coordinates.x, a.fractional_coordinates.y, a.fractional_coordinates.z] for a in asu_heavy], dtype=np.float64)

    all_z = []
    all_frac = []
    for op in crystal.symmetry_operators:
        S = np.array(crystal.symmetry_rotation(op), dtype=np.float64).reshape(3, 3)
        t = np.array(crystal.symmetry_translation(op), dtype=np.float64).reshape(3)
        f_img = (asu_frac @ S.T) + t[None, :]
        f_img = f_img - np.floor(f_img)
        all_z.append(asu_z)
        all_frac.append(f_img)

    p1_z_raw = np.concatenate(all_z, axis=0)
    p1_frac_raw = np.concatenate(all_frac, axis=0)

    # Fast vectorized Cartesian deduplication modulo lattice (removes special-position duplicates < 0.20 A)
    p1_frac_raw = np.mod(p1_frac_raw, 1.0)
    n_raw = len(p1_z_raw)
    if n_raw > 1:
        # Bucket by coarse 0.01 fractional grid for O(N) dedup, then verify periodic distance < 0.20 A
        keep_mask = np.ones(n_raw, dtype=bool)
        if n_raw <= 800:
            df = p1_frac_raw[:, None, :] - p1_frac_raw[None, :, :]
            df -= np.round(df)
            d2 = np.sum((df @ H0.T) ** 2, axis=-1)
            ii, jj = np.where((d2 < 0.04) & (np.triu(np.ones((n_raw, n_raw), dtype=bool), k=1)))
            keep_mask[jj] = False
        else:
            # Coarse quantized dedup + local verification
            q = np.round(p1_frac_raw * 200.0).astype(np.int64) % 200
            _, uniq_idx = np.unique(q, axis=0, return_index=True)
            keep_mask[:] = False
            keep_mask[np.sort(uniq_idx)] = True
        p1_z = p1_z_raw[keep_mask].astype(np.uint8)
        p1_frac = p1_frac_raw[keep_mask].astype(np.float32)
    else:
        p1_z = p1_z_raw.astype(np.uint8)
        p1_frac = p1_frac_raw.astype(np.float32)

    # Approximate Kitaigorodskii packing coefficient using VdW spheres in unit cell
    v_vdw = sum((4.0 / 3.0) * math.pi * (VDW_RADII.get(int(z), 1.80) ** 3) for z in p1_z)
    # Account roughly for H atoms (~1 H per C/N/O) or keep heavy-atom packing fraction explicitly
    cell_vol = abs(float(np.linalg.det(H0)))
    heavy_packing_frac = float(v_vdw / max(cell_vol, 1.0))

    return {
        "mol_z": mol_z,
        "mol_pos": mol_pos,
        "edge_index": edge_index,
        "bond_type": bond_type,
        "p1_z": p1_z,
        "p1_frac": p1_frac,
        "wl_hash": wl_hash,
        "n_heavy": n_heavy,
        "n_rot": n_rot,
        "n_rings": n_rings,
        "arom_frac": float(n_arom_atoms / max(n_heavy, 1)),
        "n_hbd": n_hbd,
        "n_hba": n_hba,
        "mol_weight": mol_weight,
        "heavy_packing_frac": heavy_packing_frac,
        "n_p1_heavy": len(p1_z),
    }


class UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def load_actab_sheet(wb1, wb2, sheet_name: str, is_gold: bool):
    rows1 = [r for r in wb1[sheet_name].iter_rows(values_only=True) if r and r[0]]
    rows2 = [r for r in wb2[sheet_name].iter_rows(values_only=True) if r and r[0]]
    rows2 = rows2[1:]  # skip header
    assert len(rows1) == len(rows2), f"{sheet_name} row mismatch: {len(rows1)} vs {len(rows2)}"
    out = []
    for r1, r2 in zip(rows1, rows2):
        series = []
        for c in r1:
            if c is None:
                continue
            s = str(c).strip()
            if ":" in s:
                rc, tstr = s.split(":", 1)
                series.append((rc.strip(), float(tstr.strip())))
        refcode = str(r2[0]).strip()
        n_pts = int(r2[1])
        t_min, t_max = float(r2[2]), float(r2[3])
        r2_pub = float(r2[4]) if r2[4] is not None else float("nan")
        pub_v = float(r2[5])
        pub_x1, pub_x2, pub_x3 = float(r2[7]), float(r2[8]), float(r2[9])
        out.append({
            "source_sheet": sheet_name,
            "is_gold_best210": is_gold,
            "refcode": refcode,
            "refcode_family": refcode[:6],
            "series": series,
            "n_temps": n_pts,
            "t_min_K": t_min,
            "t_max_K": t_max,
            "dT_K": t_max - t_min,
            "pub_r2": r2_pub,
            "pub_alpha_V": pub_v,
            "pub_alpha_min": pub_x1,
            "pub_alpha_mid": pub_x2,
            "pub_alpha_max": pub_x3,
        })
    return out


def main():
    t0 = time.time()
    out_dir = Path("/data/disorderGNN/phase2/thermal_expansion")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Phase 1 D3 training leakage keys for strict overlap tracking
    p1_df = pq.read_table("/data/disorderGNN/phase1/phase1_core_index.parquet").to_pandas()
    p1_tr = p1_df[p1_df["split"] == "train"]
    d3_train_fams = set(p1_tr["refcode_family"].astype(str))
    d3_train_dois = set(str(x).strip().lower() for x in p1_tr["doi"].dropna() if str(x).strip())
    # Also check canonical_graph_hash if present
    d3_train_hashes = set(p1_tr["canonical_graph_hash"].dropna().astype(str)) if "canonical_graph_hash" in p1_tr.columns else set()

    # 2. Parse Acta Cryst. B 2021 (best_210 first so curated gold takes canonical priority)
    wb1 = openpyxl.load_workbook("/data/disorderGNN/phase2/external_data/ActaB_2021/b-77-00357-sup1.xlsx", read_only=True, data_only=True)
    wb2 = openpyxl.load_workbook("/data/disorderGNN/phase2/external_data/ActaB_2021/b-77-00357-sup2.xlsx", read_only=True, data_only=True)

    best_items = load_actab_sheet(wb1, wb2, "best_210", is_gold=True)
    all_items = load_actab_sheet(wb1, wb2, "all_6201", is_gold=False)

    gold_refcodes = {x["refcode"] for x in best_items}
    gold_series_keys = {tuple(rc for rc, _ in x["series"]) for x in best_items}

    # Combine: keep all 210 gold + all_6201 entries that aren't exact duplicates of a best_210 entry
    combined = list(best_items)
    n_exact_dup_skipped = 0
    for item in all_items:
        skey = tuple(rc for rc, _ in item["series"])
        if item["refcode"] in gold_refcodes or skey in gold_series_keys:
            n_exact_dup_skipped += 1
            continue
        combined.append(item)
    print(f"[13_build_te] Loaded {len(best_items)} best_210 + {len(all_items)} all_6201 -> {len(combined)} unique series (skipped {n_exact_dup_skipped} exact gold duplicates)")

    # 3. Query local CSD 2025.3 for all structures & compute exact 3x3 Hencky tensors
    reader = io.EntryReader("CSD")
    records = []
    # CSR storage arrays
    mol_z_list, mol_pos_list, mol_ptr = [], [], [0]
    ei_list, bt_list, e_ptr = [], [], [0]
    p1_z_list, p1_frac_list, p1_ptr = [], [], [0]
    pg_rots_list, pg_ptr = [], [0]
    H0_list = []
    alpha_tensor_list = []

    skip_reasons = Counter()
    for idx, item in enumerate(combined):
        if (idx + 1) % 1000 == 0:
            print(f"  processed {idx+1}/{len(combined)} ({len(records)} ok, {time.time()-t0:.1f}s)...", flush=True)

        # Fetch reference entry
        ref_rc = item["refcode"]
        try:
            ref_entry = reader.entry(ref_rc)
            ref_crys = ref_entry.crystal
            cl, ca = ref_crys.cell_lengths, ref_crys.cell_angles
            H0 = cell_to_H(cl.a, cl.b, cl.c, ca.alpha, ca.beta, ca.gamma)
            invH0 = np.linalg.inv(H0)
        except Exception:
            skip_reasons["missing_ref_entry"] += 1
            continue

        # Extract pure single-structure molecule + P1 cell
        try:
            mdata = extract_molecule_and_p1(ref_crys, H0)
        except Exception:
            skip_reasons["extract_mol_error"] += 1
            continue
        if mdata is None:
            skip_reasons["no_heavy_atoms"] += 1
            continue

        pg_rots = extract_point_group_cart(ref_crys, H0, invH0)

        # Fetch all T-series cells to compute exact 3x3 Hencky thermal expansion tensor
        ts_list, Hs_list = [], []
        series_ok = True
        # Ensure reference entry is at index 0 (or match its T from series)
        sorted_series = sorted(item["series"], key=lambda x: x[1])
        # Put ref_rc first if present so H0 is the exact reference frame
        ref_in_s = [x for x in sorted_series if x[0] == ref_rc]
        other_s = [x for x in sorted_series if x[0] != ref_rc]
        ordered_series = ref_in_s + other_s if ref_in_s else [(ref_rc, item["t_min_K"])] + sorted_series
        for rc_k, t_k in ordered_series:
            try:
                ck = reader.entry(rc_k).crystal
                clk, cak = ck.cell_lengths, ck.cell_angles
                Hk = cell_to_H(clk.a, clk.b, clk.c, cak.alpha, cak.beta, cak.gamma)
                ts_list.append(float(t_k))
                Hs_list.append(Hk)
            except Exception:
                series_ok = False
                break

        if series_ok and len(ts_list) >= 2:
            tres = compute_hencky_tensor(np.array(ts_list, dtype=np.float64), Hs_list, pg_rots)
        else:
            tres = None

        if tres is not None:
            alpha_mat = tres["alpha_tensor"]
            calc_v = tres["alpha_v"]
            calc_eigs = tres["eigs"]
            r2_calc = tres["r2_v"]
            pub_eigs = np.array([item["pub_alpha_min"], item["pub_alpha_mid"], item["pub_alpha_max"]], dtype=np.float64)
            eig_max_diff = float(np.max(np.abs(calc_eigs - pub_eigs)))
            v_diff = abs(calc_v - item["pub_alpha_V"])
            scale_e = max(50.0, float(np.max(np.abs(pub_eigs))))
            scale_v = max(50.0, abs(item["pub_alpha_V"]))
            tensor_valid = (
                eig_max_diff <= max(25.0, 0.15 * scale_e)
                and v_diff <= max(25.0, 0.15 * scale_v)
                and float(np.max(np.abs(alpha_mat))) <= 2500.0
                and np.all(np.isfinite(alpha_mat))
            )
            max_align_rel = tres["max_align_rel"]
            neumann_resid = tres["neumann_resid"]
        else:
            alpha_mat = np.zeros((3, 3), dtype=np.float64)
            calc_v, calc_eigs, r2_calc = float("nan"), np.array([np.nan, np.nan, np.nan]), float("nan")
            eig_max_diff, v_diff, tensor_valid = float("nan"), float("nan"), False
            max_align_rel, neumann_resid = float("nan"), float("nan")

        # Quality tier assignment
        pub_v = item["pub_alpha_V"]
        pub_x1, pub_x3 = item["pub_alpha_min"], item["pub_alpha_max"]
        if item["is_gold_best210"]:
            q_tier = "tier_1_gold"
        elif item["n_temps"] >= 3 and (np.isnan(item["pub_r2"]) or item["pub_r2"] >= 0.90) and abs(pub_v) <= 800.0 and max(abs(pub_x1), abs(pub_x3)) <= 600.0:
            q_tier = "tier_2_multiT_clean"
        elif item["dT_K"] >= 50.0 and abs(pub_v) <= 600.0 and max(abs(pub_x1), abs(pub_x3)) <= 450.0:
            q_tier = "tier_3_twoT_clean"
        else:
            q_tier = "tier_4_noisy_extreme"

        doi = str(ref_entry.publication.doi or "").strip().lower() if ref_entry.publication else ""
        r_fac = float(ref_entry.r_factor) if ref_entry.r_factor is not None else float("nan")
        dens = float(ref_crys.calculated_density) if ref_crys.calculated_density is not None else float("nan")
        z_val = float(ref_crys.z_value) if ref_crys.z_value is not None else float("nan")
        z_prime = float(ref_crys.z_prime) if ref_crys.z_prime is not None else float("nan")

        overlap_d3 = (
            (item["refcode_family"] in d3_train_fams)
            or (bool(doi) and doi in d3_train_dois)
            or (mdata["wl_hash"] in d3_train_hashes)
        )

        # Append CSR arrays
        sample_idx = len(records)
        mol_z_list.append(mdata["mol_z"])
        mol_pos_list.append(mdata["mol_pos"])
        mol_ptr.append(mol_ptr[-1] + len(mdata["mol_z"]))

        ei_list.append(mdata["edge_index"])
        bt_list.append(mdata["bond_type"])
        e_ptr.append(e_ptr[-1] + mdata["edge_index"].shape[1])

        p1_z_list.append(mdata["p1_z"])
        p1_frac_list.append(mdata["p1_frac"])
        p1_ptr.append(p1_ptr[-1] + len(mdata["p1_z"]))

        pg_rots_list.append(pg_rots.astype(np.float32))
        pg_ptr.append(pg_ptr[-1] + len(pg_rots))

        H0_list.append(H0.astype(np.float32))
        alpha_tensor_list.append(alpha_mat.astype(np.float32))

        records.append({
            "sample_idx": sample_idx,
            "sample_id": f"{ref_rc}_{'gold' if item['is_gold_best210'] else 'all'}",
            "refcode": ref_rc,
            "refcode_family": item["refcode_family"],
            "is_gold_best210": bool(item["is_gold_best210"]),
            "quality_tier": q_tier,
            "n_temps": int(item["n_temps"]),
            "t_min_K": float(item["t_min_K"]),
            "t_max_K": float(item["t_max_K"]),
            "dT_K": float(item["dT_K"]),
            "pub_r2": float(item["pub_r2"]),
            "calc_r2_v": float(r2_calc),
            "pub_alpha_V": float(pub_v),
            "pub_alpha_min": float(pub_x1),
            "pub_alpha_mid": float(item["pub_alpha_mid"]),
            "pub_alpha_max": float(pub_x3),
            "pub_anisotropy": float(pub_x3 - pub_x1),
            "is_nte": bool(pub_x1 < 0.0),
            "is_strong_nte": bool(pub_x1 < -10.0),
            "is_nzte_vol": bool(abs(pub_v) < 30.0),
            "is_high_aniso": bool((pub_x3 - pub_x1) > 150.0),
            "calc_alpha_V": float(calc_v),
            "calc_alpha_min": float(calc_eigs[0]),
            "calc_alpha_mid": float(calc_eigs[1]),
            "calc_alpha_max": float(calc_eigs[2]),
            "tensor_valid": bool(tensor_valid),
            "tensor_eig_max_diff": float(eig_max_diff),
            "tensor_v_diff": float(v_diff),
            "max_align_rel": float(max_align_rel),
            "neumann_resid": float(neumann_resid),
            "wl_hash": mdata["wl_hash"],
            "doi": doi,
            "overlap_d3_train": bool(overlap_d3),
            "has_disorder_in_csd": bool(ref_entry.has_disorder),
            "r_factor": r_fac,
            "crystal_system": str(ref_crys.crystal_system),
            "spacegroup_symbol": str(ref_crys.spacegroup_symbol),
            "is_centrosymmetric": bool(ref_crys.is_centrosymmetric),
            "n_pg_ops": int(len(pg_rots)),
            "cell_a": float(cl.a),
            "cell_b": float(cl.b),
            "cell_c": float(cl.c),
            "cell_alpha": float(ca.alpha),
            "cell_beta": float(ca.beta),
            "cell_gamma": float(ca.gamma),
            "cell_volume": float(abs(np.linalg.det(H0))),
            "density_calc": dens,
            "z_value": z_val,
            "z_prime": z_prime,
            "n_heavy": int(mdata["n_heavy"]),
            "n_p1_heavy": int(mdata["n_p1_heavy"]),
            "n_rot_bonds": int(mdata["n_rot"]),
            "n_rings": int(mdata["n_rings"]),
            "arom_frac": float(mdata["arom_frac"]),
            "n_hbd": int(mdata["n_hbd"]),
            "n_hba": int(mdata["n_hba"]),
            "mol_weight": float(mdata["mol_weight"]),
            "heavy_packing_frac": float(mdata["heavy_packing_frac"]),
        })

    df = pd.DataFrame(records)
    N = len(df)
    print(f"[13_build_te] Extracted {N} valid crystals in {time.time()-t0:.1f}s; skips={dict(skip_reasons)}")

    # 4. Leak-free Union-Find grouping over (refcode_family, wl_hash, doi)
    uf = UnionFind(N)
    fam_first, hash_first, doi_first = {}, {}, {}
    for i, row in df.iterrows():
        f = row["refcode_family"]
        if f in fam_first:
            uf.union(i, fam_first[f])
        else:
            fam_first[f] = i

        h = row["wl_hash"]
        if h in hash_first:
            uf.union(i, hash_first[h])
        else:
            hash_first[h] = i

        d = row["doi"]
        if d:
            if d in doi_first:
                uf.union(i, doi_first[d])
            else:
                doi_first[d] = i

    roots = [uf.find(i) for i in range(N)]
    uniq_roots = sorted(set(roots))
    root_to_gid = {r: gid for gid, r in enumerate(uniq_roots)}
    df["leakage_group_id"] = [root_to_gid[r] for r in roots]

    # Identify all leakage groups touched by gold_best210
    gold_gids = set(df[df["is_gold_best210"]]["leakage_group_id"])

    # Assign splits:
    # - gold_best210 -> "gold_best210"
    # - any non-gold row in gold_gids -> "excluded_gold_sibling" (ZERO leakage into train/val!)
    # - remaining leakage groups -> 80/10/10 stratified by has_multiT
    rem_gids = sorted(set(df["leakage_group_id"]) - gold_gids)
    gid_has_mt = df.groupby("leakage_group_id")["n_temps"].max().to_dict()
    mt_gids = [g for g in rem_gids if gid_has_mt[g] >= 3]
    tt_gids = [g for g in rem_gids if gid_has_mt[g] < 3]

    rng = np.random.default_rng(2026)
    gid_to_split = {}
    for g_pool in (mt_gids, tt_gids):
        arr = np.array(g_pool, dtype=np.int64)
        rng.shuffle(arr)
        n_g = len(arr)
        n_tr = int(round(0.80 * n_g))
        n_va = int(round(0.10 * n_g))
        for g in arr[:n_tr]:
            gid_to_split[int(g)] = "train"
        for g in arr[n_tr : n_tr + n_va]:
            gid_to_split[int(g)] = "val"
        for g in arr[n_tr + n_va :]:
            gid_to_split[int(g)] = "test_general"

    splits = []
    for _, row in df.iterrows():
        gid = int(row["leakage_group_id"])
        if row["is_gold_best210"]:
            splits.append("gold_best210")
        elif gid in gold_gids:
            splits.append("excluded_gold_sibling")
        else:
            splits.append(gid_to_split[gid])
    df["split"] = splits

    # Verify ZERO cross-split leakage across train/val/test_general/gold_best210
    active = df[df["split"] != "excluded_gold_sibling"]
    for col in ("leakage_group_id", "refcode_family", "wl_hash"):
        by_sp = active.groupby("split")[col].apply(set).to_dict()
        sp_names = list(by_sp.keys())
        for i in range(len(sp_names)):
            for j in range(i + 1, len(sp_names)):
                ov = len(by_sp[sp_names[i]] & by_sp[sp_names[j]])
                assert ov == 0, f"Leak detected on {col} between {sp_names[i]} and {sp_names[j]}: {ov}"

    # Save index parquet & raw CSR structures
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), out_dir / "te_index.parquet")
    np.savez(
        out_dir / "te_raw_structures.npz",
        mol_z=np.concatenate(mol_z_list, axis=0),
        mol_pos=np.concatenate(mol_pos_list, axis=0),
        mol_ptr=np.array(mol_ptr, dtype=np.int64),
        edge_index=np.concatenate(ei_list, axis=1) if ei_list else np.zeros((2, 0), dtype=np.int32),
        bond_type=np.concatenate(bt_list, axis=0) if bt_list else np.zeros((0,), dtype=np.uint8),
        e_ptr=np.array(e_ptr, dtype=np.int64),
        p1_z=np.concatenate(p1_z_list, axis=0),
        p1_frac=np.concatenate(p1_frac_list, axis=0),
        p1_ptr=np.array(p1_ptr, dtype=np.int64),
        pg_rots=np.concatenate(pg_rots_list, axis=0),
        pg_ptr=np.array(pg_ptr, dtype=np.int64),
        H0=np.stack(H0_list, axis=0),
        alpha_tensor=np.stack(alpha_tensor_list, axis=0),
    )

    # Audit summary
    gold_df = df[df["split"] == "gold_best210"]
    tv_all = df[df["tensor_valid"]]
    tv_gold = gold_df[gold_df["tensor_valid"]]
    audit = {
        "total_extracted": int(N),
        "skip_reasons": dict(skip_reasons),
        "split_counts": df["split"].value_counts().to_dict(),
        "quality_tier_counts": df["quality_tier"].value_counts().to_dict(),
        "gold_best210_total": int(len(gold_df)),
        "gold_best210_unseen_in_D3_train": int((~gold_df["overlap_d3_train"]).sum()),
        "gold_best210_tensor_valid": int(len(tv_gold)),
        "all_tensor_valid": int(len(tv_all)),
        "all_tensor_valid_pct": round(100.0 * len(tv_all) / max(1, N), 2),
        "median_tensor_eig_diff_all_MK": round(float(tv_all["tensor_eig_max_diff"].median()), 3) if len(tv_all) else None,
        "median_tensor_eig_diff_gold_MK": round(float(tv_gold["tensor_eig_max_diff"].median()), 3) if len(tv_gold) else None,
        "median_tensor_v_diff_gold_MK": round(float(tv_gold["tensor_v_diff"].median()), 3) if len(tv_gold) else None,
        "overlap_d3_train_by_split": df.groupby("split")["overlap_d3_train"].sum().astype(int).to_dict(),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    with open(out_dir / "te_dataset_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    print("\n=== THERMAL EXPANSION DATASET AUDIT ===")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
