#!/usr/bin/env python3
"""
Phase 3 Step 32 (P0 Core Application 1): Build `CrystalSwitch-Bench`
Multi-Environment Conformational Control Benchmark (32_build_crystalswitch_bench.py)

Builds TWO strictly D3-unseen (zero overlap on refcode_family, doi, AND canonical_graph_hash)
multi-environment (M >= 3 distinct crystal environments per host) benchmarks across 4 axes:
  1. counterion_swap   (P0: ionic host + M >= 3 distinct counterions)
  2. solvate_swap      (P0: same host + M >= 3 distinct solvents / unsolvated vs solvates)
  3. cocrystal_swap    (P1: neutral organic host + M >= 3 distinct non-solvent organic coformers)
  4. metal_partner_swap(P2: flexible organic host/ligand + M >= 3 distinct metal partners)

Tiers generated in `/data/disorderGNN/phase3/crystalswitch_bench/`:
  Tier A: `CS-Ordered-MultiEnv` (clean ordered R <= 7.5% crystals):
    - Includes BOTH switching families (host switches between distinct conformers A & B across M>=3 envs)
      AND non-switching control families (host retains single conformer across M>=3 envs)!
    - Tags EVERY 6 A external environment atom with `env_role` (0=host_copy, 1=counterion,
      2=solvent, 3=coformer, 4=metal_partner) and `env_is_arom` for surgical contact ablations!
    - Records exact `CS-3a` (cross-environment blind template transfer: target env conformer hidden,
      candidate templates A & B sourced strictly from OTHER environments m' != m!)
    - Generates `CS-3b` (pure de novo RDKit ETKDGv3+MMFF94 blind templates from 2D graph ONLY!)
  Tier B: `CS-Disordered-MultiEnv` (strictly D3-unseen M >= 3 disordered environments per host):
    - Continuous experimental occupancy p_A(E_m) aligned to consistent (A, B) orientation across M>=3 envs,
      including BOTH reversed and non-reversed families!
"""

import json
import math
import re
import signal
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from ccdc import io
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from scipy.spatial import cKDTree

from importlib.machinery import SourceFileLoader

RDLogger.DisableLog("rdApp.*")

m13 = SourceFileLoader("m13", "/data/disorderGNN/13_build_thermal_expansion_dataset.py").load_module()
m14 = SourceFileLoader("m14", "/data/disorderGNN/14_build_te_graphs_and_e0.py").load_module()
m23 = SourceFileLoader("m23", "/data/disorderGNN/23_routeB_align_and_eval_switching.py").load_module()

CUTOFF = 6.0
ELEM_RE = re.compile(r"([A-Z][a-z]?)([0-9.]*)")

# Hill-normalized (explicit '1' stripped!) common crystallization solvents
COMMON_SOLVENTS_NORM = {
    "H2O", "CH4O", "C2H6O", "C3H8O", "C4H10O", "C2H3N", "CH2Cl2", "CHCl3", "CCl4",
    "C4H8O", "C4H8O2", "C3H6O", "C3H7NO", "C2H6OS", "C6H6", "C7H8", "C8H10",
    "C6H14", "C5H12", "C7H16", "C6H12", "C4H9NO", "C5H5N", "C2H4Cl2", "C6H5Cl",
    "C2H4O2", "CH2O2", "C6H14O", "C2H6O2", "C3H6O2", "C5H9NO", "CH3NO2",
    "C4H10O2", "C6H15N", "C4H11N", "C2H6O2", "C3H8O2", "C4H8OS", "CS2",
    "C6H5NO2", "C7H5N", "C4H4O", "C5H10O", "C6H12O", "C3H6O2", "C2H3Cl3",
    "C2H2Cl4", "C6H4Cl2", "C6H5F", "C6F6", "C2HF3O2", "C3H8O", "C4H10O",
    "C3H9N", "C2H7NO", "C4H9N", "C5H11N", "C4H9NO", "C2H5NO", "CH3NO",
    "C2D3N", "CDCl3", "D2O", "C2D6OS", "CD4O",
}

METAL_ELEMENTS = {
    "Li", "Be", "Na", "Mg", "Al", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co",
    "Ni", "Cu", "Zn", "Ga", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd",
    "Ag", "Cd", "In", "Sn", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd",
    "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt",
    "Au", "Hg", "Tl", "Pb", "Bi", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu",
}
METAL_Z = {
    3, 4, 11, 12, 13, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
    37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50,
    55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71,
    72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 87, 88, 89, 90, 91, 92, 93, 94,
}
BOND_TYPE_MAP = {"Single": 1, "Double": 2, "Triple": 3, "Aromatic": 4, "Delocalised": 4, "Quadruple": 1, "Pi": 1}


def norm_comp_v2(comp_str: str):
    """Hill-normalized component parser stripping explicit '1' counts & '1+/-' charges."""
    s = comp_str.strip()
    s = re.sub(r"^[0-9.]+\s*\((.*)\)$", r"\1", s).strip()
    chg_m = re.search(r"([0-9]*[+-])$", s)
    chg_raw = chg_m.group(1) if chg_m else ""
    if chg_raw in ("1+", "1-"):
        chg = chg_raw[1]
    else:
        chg = chg_raw
    body = s[: chg_m.start()].strip() if chg_m else s
    n_heavy = 0
    has_metal = False
    elems = []
    for sym, cnt_s in ELEM_RE.findall(body):
        if sym in METAL_ELEMENTS:
            has_metal = True
        try:
            cnt = int(round(float(cnt_s))) if cnt_s else 1
        except ValueError:
            cnt = 1
        if sym not in ("H", "D", "T"):
            n_heavy += cnt
        elems.append((sym, cnt))
    # Build canonical compact formula stripping count==1
    norm_body = "".join(f"{sym}{'' if cnt == 1 else cnt}" for sym, cnt in elems)
    compact = norm_body + chg
    is_solv = (not chg) and (not has_metal) and (compact in COMMON_SOLVENTS_NORM)
    return {
        "key": compact,
        "charged": bool(chg),
        "chg": chg,
        "n_heavy": n_heavy,
        "has_metal": has_metal,
        "is_solvent": is_solv,
    }


def parse_formula_v2(formula_str: str):
    if not formula_str:
        return None
    parts = [p.strip() for p in str(formula_str).split(",") if p.strip()]
    parsed = [norm_comp_v2(p) for p in parts]
    # Host = largest heavy-atom component
    parsed.sort(key=lambda x: (-x["n_heavy"], x["key"]))
    host = parsed[0]
    if not (12 <= host["n_heavy"] <= 65):
        return None
    partners = parsed[1:]
    # Partner role decomposition
    ci_keys = tuple(sorted(set(p["key"] for p in partners if p["charged"])))
    solv_keys = tuple(sorted(set(p["key"] for p in partners if p["is_solvent"])))
    metal_keys = tuple(sorted(set(p["key"] for p in partners if p["has_metal"])))
    cof_keys = tuple(sorted(set(p["key"] for p in partners if (not p["charged"]) and (not p["is_solvent"]) and (not p["has_metal"]) and p["n_heavy"] >= 5)))
    all_p_key = "|".join(sorted(p["key"] for p in partners)) if partners else "NONE"
    return {
        "host_key": host["key"],
        "host_charged": host["charged"],
        "host_has_metal": host["has_metal"],
        "host_n_heavy": host["n_heavy"],
        "partners_key": all_p_key,
        "ci_key": "|".join(ci_keys) if ci_keys else "NONE",
        "solv_key": "|".join(solv_keys) if solv_keys else "NONE",
        "metal_key": "|".join(metal_keys) if metal_keys else "NONE",
        "cof_key": "|".join(cof_keys) if cof_keys else "NONE",
        "partners": partners,
    }


def extract_ordered_host_and_env_rich(entry):
    """
    Extract largest heavy-atom host component + 6 A periodic crystal environment where EVERY
    external environment atom carries explicit role metadata:
      env_role: 0=host_copy, 1=counterion, 2=solvent, 3=coformer, 4=metal_partner
      env_is_arom: 0/1
    """
    c = entry.crystal
    cl, ca = c.cell_lengths, c.cell_angles
    H0 = m13.cell_to_H(cl.a, cl.b, cl.c, ca.alpha, ca.beta, ca.gamma)
    invH0 = np.linalg.inv(H0)
    mol = c.molecule
    heavy_atoms = [a for a in mol.atoms if a.atomic_number > 1 and a.coordinates is not None]
    if len(heavy_atoms) < 10:
        return None

    idx_map = {a: i for i, a in enumerate(heavy_atoms)}
    mol_z = np.array([a.atomic_number for a in heavy_atoms], dtype=np.uint8)
    mol_pos = np.array([[a.coordinates.x, a.coordinates.y, a.coordinates.z] for a in heavy_atoms], dtype=np.float64)
    mol_arom = np.array([1 if any(str(b.bond_type) in ("Aromatic", "Delocalised") for b in a.bonds) else 0 for a in heavy_atoms], dtype=np.uint8)

    G_all = nx.Graph()
    for i in range(len(heavy_atoms)):
        G_all.add_node(i, z=int(mol_z[i]))
    srcs, dsts, bts = [], [], []
    for b in mol.bonds:
        a1, a2 = b.atoms
        if a1 in idx_map and a2 in idx_map:
            i, j = idx_map[a1], idx_map[a2]
            if i == j:
                continue
            bt = BOND_TYPE_MAP.get(str(b.bond_type), 1)
            G_all.add_edge(i, j, bt=bt)
            srcs.extend([i, j]); dsts.extend([j, i]); bts.extend([bt, bt])

    comps = sorted([sorted(list(cc)) for cc in nx.connected_components(G_all)], key=len, reverse=True)
    if not comps or not (10 <= len(comps[0]) <= 70):
        return None

    host_nodes = comps[0]
    host_set = set(host_nodes)
    old2new = {o: n for n, o in enumerate(host_nodes)}
    hz = mol_z[host_nodes]
    hpos = mol_pos[host_nodes]
    harom = mol_arom[host_nodes]
    su, sv, sbt = [], [], []
    for u, v, bt in zip(srcs, dsts, bts):
        if u in old2new and v in old2new:
            su.append(old2new[u]); sv.append(old2new[v]); sbt.append(bt)
    hei = np.array([su, sv], dtype=np.int32) if su else np.zeros((2, 0), dtype=np.int32)
    hbt = np.array(sbt, dtype=np.uint8) if sbt else np.zeros((0,), dtype=np.uint8)

    Gh = m23.build_nx_graph(hz, hei, hbt)
    wl_h = nx.weisfeiler_lehman_graph_hash(Gh, node_attr="z", edge_attr="bt", iterations=3)
    nhashes = nx.weisfeiler_lehman_subgraph_hashes(Gh, node_attr="z", edge_attr="bt", iterations=3)
    for ni, hl in nhashes.items():
        Gh.nodes[ni]["wl_col"] = hl[-1]
    if max(Counter(nx.get_node_attributes(Gh, "wl_col").values()).values()) > 10:
        return None

    # Classify each connected component in `mol` into role: 0=host, 1=counterion, 2=solvent, 3=coformer, 4=metal_partner
    mol_role = np.full(len(heavy_atoms), 3, dtype=np.uint8)
    partner_sizes = []
    partner_polar_atoms = 0
    partner_total_atoms = 0
    for ci, cnodes in enumerate(comps):
        if ci == 0:
            mol_role[cnodes] = 0
            continue
        cz = mol_z[cnodes]
        subG = G_all.subgraph(cnodes)
        # Check if same WL topology as host (Z' > 1 symmetry-independent host copy!)
        if len(cnodes) == len(host_nodes):
            c_wl = nx.weisfeiler_lehman_graph_hash(subG, node_attr="z", edge_attr="bt", iterations=3)
            if c_wl == wl_h:
                mol_role[cnodes] = 0
                continue
        c_atoms = [heavy_atoms[k] for k in cnodes]
        c_chg = sum(int(a.formal_charge or 0) for a in c_atoms)
        c_has_metal = any(int(z) in METAL_Z for z in cz)
        # Estimate component formula for solvent check
        el_cnt = Counter(a.atomic_symbol for a in c_atoms)
        # Build Hill-ish check for common small solvents (excluding H)
        is_small_solv = (not c_has_metal) and (c_chg == 0) and (len(cnodes) <= 7) and all(int(z) in (6, 7, 8, 16, 17, 9) for z in cz)
        # Refine counterion detection: formal charge != 0 OR classic inorganic anions (BF4, PF6, ClO4, NO3, SO4, CF3SO3, halides)
        el_set = set(int(z) for z in cz)
        is_classic_ion = (
            (len(cnodes) == 1 and int(cz[0]) in (9, 17, 35, 53))
            or (len(cnodes) == 5 and el_set == {5, 9})
            or (len(cnodes) == 7 and el_set == {15, 9})
            or (len(cnodes) == 5 and el_set == {17, 8})
            or (len(cnodes) == 4 and el_set == {7, 8})
            or (len(cnodes) == 8 and el_set == {6, 9, 8, 16})
            or (len(cnodes) == 5 and el_set == {16, 8})
            or (len(cnodes) == 7 and el_set == {51, 9})
            or (len(cnodes) == 3 and el_set == {53})
        )
        if c_has_metal:
            role = 4
        elif c_chg != 0 or is_classic_ion:
            role = 1
        elif is_small_solv:
            role = 2
        else:
            role = 3
        mol_role[cnodes] = role
        partner_sizes.append(len(cnodes))
        partner_total_atoms += len(cnodes)
        partner_polar_atoms += sum(1 for z in cz if int(z) in (7, 8, 9, 15, 16, 17, 35, 53) or int(z) in METAL_Z)

    # Map roles & aromaticity onto asymmetric_unit_molecule atoms via periodic fractional proximity
    mol_frac = np.mod(mol_pos @ invH0.T, 1.0)
    asu = c.asymmetric_unit_molecule
    asu_heavy = [a for a in asu.atoms if a.atomic_number > 1 and a.fractional_coordinates is not None]
    if not asu_heavy:
        asu_heavy = [a for a in heavy_atoms if a.fractional_coordinates is not None]
    asu_z = np.array([a.atomic_number for a in asu_heavy], dtype=np.uint8)
    asu_frac = np.array([[a.fractional_coordinates.x, a.fractional_coordinates.y, a.fractional_coordinates.z] for a in asu_heavy], dtype=np.float64)
    asu_frac_mod = np.mod(asu_frac, 1.0)

    # Match each asu atom to nearest mol atom modulo lattice to inherit exact component role & aromaticity
    asu_role = np.zeros(len(asu_heavy), dtype=np.uint8)
    asu_arom = np.zeros(len(asu_heavy), dtype=np.uint8)
    df_ma = asu_frac_mod[:, None, :] - mol_frac[None, :, :]
    df_ma -= np.round(df_ma)
    d2_ma = np.sum((df_ma @ H0.T) ** 2, axis=-1)
    best_m = np.argmin(d2_ma, axis=1)
    asu_role = mol_role[best_m]
    asu_arom = mol_arom[best_m]

    # Expand P1 symmetry copies with role & arom preserved
    all_z, all_frac, all_role, all_arom = [], [], [], []
    for op in c.symmetry_operators:
        S = np.array(c.symmetry_rotation(op), dtype=np.float64).reshape(3, 3)
        t = np.array(c.symmetry_translation(op), dtype=np.float64).reshape(3)
        f_img = np.mod((asu_frac @ S.T) + t[None, :], 1.0)
        all_z.append(asu_z); all_frac.append(f_img); all_role.append(asu_role); all_arom.append(asu_arom)
    p1_z_raw = np.concatenate(all_z)
    p1_frac_raw = np.concatenate(all_frac, axis=0)
    p1_role_raw = np.concatenate(all_role)
    p1_arom_raw = np.concatenate(all_arom)

    # Deduplicate P1 unit cell
    n_raw = len(p1_z_raw)
    if n_raw > 1:
        if n_raw <= 800:
            keep = np.ones(n_raw, dtype=bool)
            df = p1_frac_raw[:, None, :] - p1_frac_raw[None, :, :]
            df -= np.round(df)
            d2 = np.sum((df @ H0.T) ** 2, axis=-1)
            _, jj = np.where((d2 < 0.04) & (np.triu(np.ones((n_raw, n_raw), dtype=bool), k=1)))
            keep[jj] = False
        else:
            q = np.round(p1_frac_raw * 200.0).astype(np.int64) % 200
            _, uniq_idx = np.unique(q, axis=0, return_index=True)
            keep = np.zeros(n_raw, dtype=bool)
            keep[np.sort(uniq_idx)] = True
        p1_z = p1_z_raw[keep]
        p1_frac = p1_frac_raw[keep]
        p1_role = p1_role_raw[keep]
        p1_arom = p1_arom_raw[keep]
    else:
        p1_z, p1_frac, p1_role, p1_arom = p1_z_raw, p1_frac_raw, p1_role_raw, p1_arom_raw

    # Build 6.0 A periodic environment around host (excluding self-atoms < 0.25 A!)
    hfrac = hpos @ invH0.T
    f_min = np.floor(hfrac.min(axis=0)) - 2
    f_max = np.ceil(hfrac.max(axis=0)) + 2
    # Bound lattice shifts conservatively around host
    pad_a = max(1, int(math.ceil(CUTOFF / max(cl.a * 0.5, 1.0))) + 1)
    pad_b = max(1, int(math.ceil(CUTOFF / max(cl.b * 0.5, 1.0))) + 1)
    pad_c = max(1, int(math.ceil(CUTOFF / max(cl.c * 0.5, 1.0))) + 1)
    sh_a = range(int(np.floor(hfrac[:, 0].min())) - pad_a, int(np.ceil(hfrac[:, 0].max())) + pad_a + 1)
    sh_b = range(int(np.floor(hfrac[:, 1].min())) - pad_b, int(np.ceil(hfrac[:, 1].max())) + pad_b + 1)
    sh_c = range(int(np.floor(hfrac[:, 2].min())) - pad_c, int(np.ceil(hfrac[:, 2].max())) + pad_c + 1)

    p1_cart_base = p1_frac @ H0.T
    shifts = np.array([(i, j, k) for i in sh_a for j in sh_b for k in sh_c], dtype=np.float64)
    shift_carts = shifts @ H0.T  # (S, 3)

    h_min = hpos.min(axis=0) - (CUTOFF + 0.5)
    h_max = hpos.max(axis=0) + (CUTOFF + 0.5)
    cand_pos_l, cand_z_l, cand_role_l, cand_arom_l = [], [], [], []
    for sc in shift_carts:
        pts = p1_cart_base + sc[None, :]
        in_box = np.all((pts >= h_min) & (pts <= h_max), axis=1)
        if np.any(in_box):
            cand_pos_l.append(pts[in_box])
            cand_z_l.append(p1_z[in_box])
            cand_role_l.append(p1_role[in_box])
            cand_arom_l.append(p1_arom[in_box])
    if not cand_pos_l:
        return None
    cpos = np.concatenate(cand_pos_l, axis=0)
    cz = np.concatenate(cand_z_l)
    crole = np.concatenate(cand_role_l)
    carom = np.concatenate(cand_arom_l)

    htree = cKDTree(hpos)
    dists, _ = htree.query(cpos, k=1)
    # Keep strictly external environment atoms: > 0.25 A from host AND <= CUTOFF + 2.5 A (buffer for docked alt conformer!)
    keep_e = (dists > 0.25) & (dists <= CUTOFF + 2.5)
    if not np.any(keep_e):
        return None
    ez = cz[keep_e].astype(np.uint8)
    epos = cpos[keep_e].astype(np.float64)
    erole = crole[keep_e].astype(np.uint8)
    earom = carom[keep_e].astype(np.uint8)

    # Physical crystal-environment descriptors
    cell_vol = abs(float(np.linalg.det(H0)))
    v_vdw = sum((4.0 / 3.0) * math.pi * (m13.VDW_RADII.get(int(z), 1.80) ** 3) for z in p1_z)
    heavy_pack = float(v_vdw / max(cell_vol, 1.0))
    dens = float(c.calculated_density) if c.calculated_density is not None else 1.35

    # Short H-bond (<3.3 A N/O/F/Cl/S) & pi-pi (<4.2 A aromatic-aromatic) contacts with observed host
    polar_h = np.isin(hz, [7, 8, 9, 16])
    polar_e = np.isin(ez, [7, 8, 9, 16, 17])
    n_hb = 0
    if np.any(polar_h) and np.any(polar_e):
        d_hb = np.linalg.norm(hpos[polar_h][:, None, :] - epos[polar_e][None, :, :], axis=-1)
        n_hb = int(np.sum(d_hb < 3.3))
    n_pipi = 0
    if np.any(harom > 0) and np.any(earom > 0):
        d_pi = np.linalg.norm(hpos[harom > 0][:, None, :] - epos[earom > 0][None, :, :], axis=-1)
        n_pipi = int(np.sum(d_pi < 4.2))

    # Role counts within 6.0 A of observed host
    within6 = dists[keep_e] <= CUTOFF
    er6 = erole[within6]
    n_e6 = max(len(er6), 1)
    return {
        "z": hz, "pos": hpos, "arom": harom, "ei": hei, "bt": hbt, "G": Gh, "wl": wl_h,
        "env_z": ez, "env_pos": epos, "env_role": erole, "env_arom": earom,
        "spacegroup": str(c.spacegroup_symbol),
        "density_calc": dens,
        "cell_vol_per_heavy": cell_vol / max(len(p1_z), 1),
        "heavy_packing_frac": heavy_pack,
        "partner_n_heavy": float(np.mean(partner_sizes)) if partner_sizes else 0.0,
        "partner_polarity": float(partner_polar_atoms / max(partner_total_atoms, 1)),
        "n_hbond_3p3": n_hb,
        "n_pipi_4p2": n_pipi,
        "env_frac_hostcopy": float(np.mean(er6 == 0)) if len(er6) else 0.0,
        "env_frac_counterion": float(np.mean(er6 == 1)) if len(er6) else 0.0,
        "env_frac_solvent": float(np.mean(er6 == 2)) if len(er6) else 0.0,
        "env_frac_coformer": float(np.mean(er6 == 3)) if len(er6) else 0.0,
        "env_frac_metal": float(np.mean(er6 == 4)) if len(er6) else 0.0,
    }


def align_pair_rigid_core(h1: dict, h2: dict, max_isos: int = 16):
    """Exact WL-colored GraphMatcher + iteratively reweighted Kabsch alignment of h1 onto h2."""
    if h1["wl"] != h2["wl"] or len(h1["z"]) != len(h2["z"]) or h1["G"].number_of_edges() != h2["G"].number_of_edges():
        return None

    def _to(signum, frame):
        raise TimeoutError()
    old_h = signal.signal(signal.SIGALRM, _to)
    signal.alarm(1)
    try:
        GM = nx.algorithms.isomorphism.GraphMatcher(
            h1["G"], h2["G"],
            node_match=lambda a, b: a["wl_col"] == b["wl_col"],
            edge_match=lambda a, b: a["bt"] == b["bt"],
        )
        mappings = []
        for mp in GM.isomorphisms_iter():
            mappings.append(mp)
            if len(mappings) >= max_isos:
                break
    except TimeoutError:
        mappings = []
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_h)
    if not mappings:
        return None

    nh = len(h1["z"])
    best = None
    for mp in mappings:
        perm = np.array([mp[i] for i in range(nh)], dtype=np.int64)
        P = h1["pos"]
        Q = h2["pos"][perm]
        R, t, _, _ = m23.kabsch_transform(P, Q, allow_reflection=True)
        for _ in range(3):
            dists = np.linalg.norm((P @ R.T + t) - Q, axis=-1)
            thr = max(0.35, float(np.percentile(dists, 60)))
            new_core = dists <= thr
            if int(new_core.sum()) < max(6, int(0.45 * nh)):
                idx_s = np.argsort(dists)[: max(6, int(0.55 * nh))]
                new_core = np.zeros(nh, dtype=bool)
                new_core[idx_s] = True
            R, t, _, _ = m23.kabsch_transform(P[new_core], Q[new_core], allow_reflection=True)

        P_in_2 = P @ R.T + t
        dists = np.linalg.norm(P_in_2 - Q, axis=-1)
        core_mask = dists <= 0.35
        flex_mask = ~core_mask
        n_core = int(core_mask.sum())
        n_flex = int(flex_mask.sum())
        if n_core < max(6, int(0.45 * nh)):
            continue
        R, t, core_rmsd, _ = m23.kabsch_transform(P[core_mask], Q[core_mask], allow_reflection=True)
        if core_rmsd > 0.30:
            continue
        P_in_2 = P @ R.T + t
        dists = np.linalg.norm(P_in_2 - Q, axis=-1)
        full_rmsd = float(np.sqrt(np.mean(dists ** 2)))
        flex_rmsd = float(np.sqrt(np.mean(dists[flex_mask] ** 2))) if n_flex > 0 else 0.0
        max_shift = float(np.max(dists)) if nh > 0 else 0.0
        if best is None or full_rmsd < best["full_rmsd"]:
            best = {
                "perm": perm, "R": R, "t": t,
                "full_rmsd": full_rmsd, "core_rmsd": core_rmsd,
                "flex_rmsd": flex_rmsd, "max_shift": max_shift,
                "core_mask": core_mask, "flex_mask": flex_mask,
                "n_core": n_core, "n_flex": n_flex,
            }
    return best


def align_onto_fixed_core(h_ref: dict, core_mask: np.ndarray, h_tgt: dict, max_isos: int = 16):
    """
    Map h_tgt's atoms onto h_ref's canonical atom order & rigid-core frame!
    Returns h_tgt coordinates expressed in h_ref's frame, plus (R_ref2tgt, t_ref2tgt, core_rmsd, perm).
    """
    if h_ref["wl"] != h_tgt["wl"] or len(h_ref["z"]) != len(h_tgt["z"]):
        return None
    def _to(signum, frame):
        raise TimeoutError()
    old_h = signal.signal(signal.SIGALRM, _to)
    signal.alarm(1)
    try:
        GM = nx.algorithms.isomorphism.GraphMatcher(
            h_ref["G"], h_tgt["G"],
            node_match=lambda a, b: a["wl_col"] == b["wl_col"],
            edge_match=lambda a, b: a["bt"] == b["bt"],
        )
        mappings = []
        for mp in GM.isomorphisms_iter():
            mappings.append(mp)
            if len(mappings) >= max_isos:
                break
    except TimeoutError:
        mappings = []
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_h)
    if not mappings:
        return None

    nh = len(h_ref["z"])
    P_ref = h_ref["pos"]
    best = None
    for mp in mappings:
        perm = np.array([mp[i] for i in range(nh)], dtype=np.int64)
        Q_tgt = h_tgt["pos"][perm]
        R, t, core_rmsd, _ = m23.kabsch_transform(P_ref[core_mask], Q_tgt[core_mask], allow_reflection=True)
        # Transform Q_tgt back into P_ref's canonical frame
        Q_in_ref = (Q_tgt - t[None, :]) @ R
        full_rmsd = float(np.sqrt(np.mean(np.sum((Q_in_ref - P_ref) ** 2, axis=-1))))
        if best is None or (core_rmsd < best["core_rmsd"] - 0.03) or (abs(core_rmsd - best["core_rmsd"]) <= 0.03 and full_rmsd < best["full_rmsd"]):
            best = {
                "perm": perm, "R_ref2tgt": R, "t_ref2tgt": t,
                "core_rmsd": float(core_rmsd), "full_rmsd": full_rmsd,
                "pos_in_ref": Q_in_ref,
            }
    if best is None or best["core_rmsd"] > 0.35:
        return None
    return best


def _rdkit_mmff_worker(args):
    """Isolated worker for CS-3b RDKit ETKDGv3+MMFF94 (safe against C++ macrocycle hangs)."""
    hz, hei, hbt, pos_A_ref, pos_B_ref, core_mask = args
    if len(hz) > 48 or any(int(z) in METAL_Z for z in hz):
        return None
    try:
        rw = Chem.RWMol()
        for z in hz:
            rw.AddAtom(Chem.Atom(int(z)))
        bt_rd = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE, 4: Chem.BondType.AROMATIC}
        seen_e = set()
        for k in range(hei.shape[1]):
            u, v = int(hei[0, k]), int(hei[1, k])
            if u == v:
                continue
            ek = (min(u, v), max(u, v))
            if ek in seen_e:
                continue
            seen_e.add(ek)
            rw.AddBond(ek[0], ek[1], bt_rd.get(int(hbt[k]), Chem.BondType.SINGLE))
        mol = rw.GetMol()
        try:
            Chem.SanitizeMol(mol)
        except Exception:
            for atom in mol.GetAtoms():
                if atom.GetAtomicNum() == 7 and atom.GetExplicitValence() == 4:
                    atom.SetFormalCharge(1)
                elif atom.GetAtomicNum() == 5 and atom.GetExplicitValence() == 4:
                    atom.SetFormalCharge(-1)
                elif atom.GetAtomicNum() == 15 and atom.GetExplicitValence() == 4:
                    atom.SetFormalCharge(1)
                elif atom.GetAtomicNum() == 8 and atom.GetExplicitValence() == 1 and atom.GetDegree() == 1:
                    atom.SetFormalCharge(-1)
            Chem.SanitizeMol(mol)
        mol_h = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = 2026
        params.numThreads = 1
        params.pruneRmsThresh = 0.30
        params.maxIterations = 250
        cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=32, params=params))
        if not cids:
            return None
        try:
            AllChem.MMFFOptimizeMoleculeConfs(mol_h, numThreads=1, maxIters=120)
        except Exception:
            try:
                AllChem.UFFOptimizeMoleculeConfs(mol_h, numThreads=1, maxIters=120)
            except Exception:
                pass

        nh = len(hz)
        flex_mask = ~core_mask
        best_A, best_B = None, None
        for cid in cids:
            conf = mol_h.GetConformer(cid)
            pts = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(nh)], dtype=np.float64)
            R, t, c_rmsd, _ = m23.kabsch_transform(pts[core_mask], pos_A_ref[core_mask], allow_reflection=True)
            if c_rmsd > 0.45:
                continue
            pts_ref = pts @ R.T + t
            if pos_B_ref is None:
                # Non-switching control: find ANY realistic MMFF94 alternative conformer distinct from pos_A_ref!
                dists = np.linalg.norm(pts_ref - pos_A_ref, axis=-1)
                cm = dists <= 0.35
                fm = ~cm
                if int(cm.sum()) >= max(6, int(0.45 * nh)) and int(fm.sum()) >= 2:
                    R2, t2, crm, _ = m23.kabsch_transform(pts[cm], pos_A_ref[cm], allow_reflection=True)
                    if crm <= 0.30:
                        pts_r2 = pts @ R2.T + t2
                        d2 = np.linalg.norm(pts_r2 - pos_A_ref, axis=-1)
                        frm = float(np.sqrt(np.mean(d2[fm] ** 2)))
                        if 0.75 <= frm <= 4.5 and float(np.max(d2)) >= 1.0:
                            return (pts_r2, cm, frm, float(np.max(d2)), crm)
            else:
                dA = float(np.sqrt(np.mean(np.sum((pts_ref[flex_mask] - pos_A_ref[flex_mask]) ** 2, axis=-1))))
                dB = float(np.sqrt(np.mean(np.sum((pts_ref[flex_mask] - pos_B_ref[flex_mask]) ** 2, axis=-1))))
                if best_A is None or dA < best_A[0]:
                    best_A = (dA, pts_ref)
                if best_B is None or dB < best_B[0]:
                    best_B = (dB, pts_ref)
        if pos_B_ref is None:
            return None
        if best_A is None or best_B is None:
            return None
        sep = float(np.sqrt(np.mean(np.sum((best_A[1][flex_mask] - best_B[1][flex_mask]) ** 2, axis=-1))))
        if best_A[0] > 1.10 or best_B[0] > 1.10 or sep < 0.65:
            return None
        return (best_A[1], best_B[1], best_A[0], best_B[0], sep, len(cids))
    except Exception:
        return None


def _csd_extract_chunk(args):
    """Parallel CSD worker extracting rich host+env for a chunk of refcodes."""
    rcs, d3_train_hashes = args
    import sys
    sys.path.insert(0, "/data/disorderGNN")
    from ccdc import io as ccdc_io
    reader = ccdc_io.EntryReader("CSD")
    out = {}
    for rc in rcs:
        try:
            e = reader.entry(rc)
            h = extract_ordered_host_and_env_rich(e)
            if h is not None and h["wl"] not in d3_train_hashes:
                # Strip NetworkX graph (rebuild trivially or pickle cleanly — nx.Graph pickles cleanly!)
                out[rc] = h
        except Exception:
            continue
    return out


def generate_rdkit_mmff_templates(hz: np.ndarray, hei: np.ndarray, hbt: np.ndarray, pos_A_ref: np.ndarray, pos_B_ref: np.ndarray, core_mask: np.ndarray, timeout_s: float = 5.0):
    """Run _rdkit_mmff_worker in a fresh fork/process with hard wall-clock timeout (kills C++ hangs!)."""
    import multiprocessing as mp
    if len(hz) > 48 or any(int(z) in METAL_Z for z in hz):
        return None
    q = mp.Queue(maxsize=1)
    def _run():
        res = _rdkit_mmff_worker((hz, hei, hbt, pos_A_ref, pos_B_ref, core_mask))
        try:
            q.put(res)
        except Exception:
            pass
    p = mp.Process(target=_run)
    p.start()
    p.join(timeout=timeout_s)
    if p.is_alive():
        p.terminate()
        p.join(timeout=1.0)
        if p.is_alive():
            p.kill()
            p.join(timeout=1.0)
        return None
    return q.get() if not q.empty() else None


def build_ordered_multienv(out_dir: Path, d3_train_fams: set, d3_train_dois: set, d3_train_hashes: set):
    t0 = time.time()
    mc_df = pq.read_table("/data/disorderGNN/phase2/csd_scan/multicomp_and_dis_index.parquet").to_pandas()
    ord_df = pq.read_table("/data/disorderGNN/phase2/csd_scan/ordered_pool_meta.parquet").to_pandas()

    # Strictly D3-unseen ordered multi-component entries (R <= 7.5%)
    mc_ord = mc_df[
        (~mc_df["has_disorder"]) & (mc_df["n_comps"] >= 2) & (mc_df["r_factor"] <= 7.5)
        & (~mc_df["refcode_family"].isin(d3_train_fams))
        & (~mc_df["doi"].fillna("").str.strip().str.lower().isin(d3_train_dois))
    ].copy()

    # Also index clean unsolvated single-component crystals so solvate_swap can include unsolvated hosts!
    sc_ord = ord_df[
        (ord_df["n_comps"] == 1) & (ord_df["r_factor"] <= 7.5)
        & (~ord_df["refcode_family"].isin(d3_train_fams))
        & (~ord_df["doi"].fillna("").str.strip().str.lower().isin(d3_train_dois))
    ]
    unsolv_by_host = {}
    for r in sc_ord.itertuples(index=False):
        p = parse_formula_v2(r.formula)
        if p is not None and p["host_key"] not in unsolv_by_host:
            unsolv_by_host[p["host_key"]] = (str(r.refcode), float(r.temperature_K) if pd.notna(r.temperature_K) else 150.0, p)

    # Group multi-component entries by (axis, host_key, fixed_background) -> distinct partner environments!
    #   counterion_swap    : ionic host, varying ci_key (group by (host_key, solv_key) for PURE counterion swap first!)
    #   solvate_swap       : any host, fixed (ci_key, cof_key, metal_key), varying solv_key (incl. NONE!)
    #   cocrystal_swap     : neutral non-metal host, fixed solv_key=='NONE', varying cof_key
    #   metal_partner_swap : non-metal host, varying metal_key
    axis_groups = {
        "counterion_swap": defaultdict(dict),
        "solvate_swap": defaultdict(dict),
        "cocrystal_swap": defaultdict(dict),
        "metal_partner_swap": defaultdict(dict),
    }

    for r in mc_ord.itertuples(index=False):
        p = parse_formula_v2(r.formula)
        if p is None:
            continue
        hk = p["host_key"]
        rc = str(r.refcode)
        tk = float(r.temperature_K) if pd.notna(r.temperature_K) else 150.0
        rec = (rc, tk, p)

        # 1. Counterion swap (pure: identical solvent background, ionic host, non-metal counterions preferred!)
        if p["host_charged"] and p["ci_key"] != "NONE" and p["metal_key"] == "NONE":
            gkey = (hk, p["solv_key"])
            if p["ci_key"] not in axis_groups["counterion_swap"][gkey]:
                axis_groups["counterion_swap"][gkey][p["ci_key"]] = rec

        # 2. Solvate swap (same host + same non-solvent partners, varying solvent!)
        if p["solv_key"] != "NONE":
            gkey = (hk, p["ci_key"], p["cof_key"], p["metal_key"])
            if p["solv_key"] not in axis_groups["solvate_swap"][gkey]:
                axis_groups["solvate_swap"][gkey][p["solv_key"]] = rec

        # 3. Cocrystal coformer swap (neutral non-metal host, no metal, varying organic coformer!)
        if (not p["host_charged"]) and (not p["host_has_metal"]) and p["cof_key"] != "NONE" and p["metal_key"] == "NONE" and p["ci_key"] == "NONE":
            gkey = (hk, p["solv_key"])
            if p["cof_key"] not in axis_groups["cocrystal_swap"][gkey]:
                axis_groups["cocrystal_swap"][gkey][p["cof_key"]] = rec

        # 4. Metal-partner swap (non-metal organic host paired with distinct metal-containing partners!)
        if (not p["host_has_metal"]) and p["metal_key"] != "NONE":
            gkey = (hk, p["solv_key"])
            if p["metal_key"] not in axis_groups["metal_partner_swap"][gkey]:
                axis_groups["metal_partner_swap"][gkey][p["metal_key"]] = rec

    # Add unsolvated crystal ("NONE") to pure neutral solvate_swap families if available!
    for gkey, env_map in axis_groups["solvate_swap"].items():
        hk, ci_k, cof_k, met_k = gkey
        if ci_k == "NONE" and cof_k == "NONE" and met_k == "NONE" and hk in unsolv_by_host:
            env_map["NONE"] = unsolv_by_host[hk]

    # Deduplicate by host_key within each axis (keep the group with largest M >= 3 environments!)
    rng = np.random.default_rng(2026)
    selected_hosts = {}
    for axis in ("counterion_swap", "solvate_swap", "cocrystal_swap", "metal_partner_swap"):
        best_per_host = {}
        for gkey, env_map in axis_groups[axis].items():
            if len(env_map) < 3:
                continue
            hk = gkey[0]
            if hk not in best_per_host or len(env_map) > len(best_per_host[hk][1]):
                best_per_host[hk] = (gkey, env_map)
        cands = list(best_per_host.items())
        # Sort deterministically, prefer M in [4, 10] (rich for CS-2 ranking & CS-3a cross-env blind!), sample up to 240/axis
        cands.sort(key=lambda x: (-min(len(x[1][1]), 10), x[0]))
        if len(cands) > 240:
            # Take top 120 richest M>=4 + 120 random from remainder for chemical diversity
            top_c = cands[:120]
            rem = cands[120:]
            pick_idx = rng.choice(len(rem), size=120, replace=False)
            cands = top_c + [rem[i] for i in pick_idx]
        selected_hosts[axis] = cands
        print(f"  [Ordered Axis: {axis:18s}] M>=3 available={len(best_per_host):4d} -> selected={len(cands):3d}", flush=True)

    # Collect unique refcodes to extract from local CSD 2025.3
    needed_rcs = set()
    for axis, cands in selected_hosts.items():
        for hk, (gkey, env_map) in cands:
            items = list(env_map.items())
            if len(items) > 10:
                items = items[:10]
            for _, (rc, _, _) in items:
                needed_rcs.add(rc)
    print(f"Extracting 3D rich host+env for {len(needed_rcs):,} unique ordered CSD refcodes across 24 workers...", flush=True)
    rc_list = sorted(needed_rcs)
    chunks = [(rc_list[i : i + 250], d3_train_hashes) for i in range(0, len(rc_list), 250)]
    extracted = {}
    t_ext = time.time()
    with ProcessPoolExecutor(max_workers=24) as ex:
        for ci, res_d in enumerate(ex.map(_csd_extract_chunk, chunks)):
            extracted.update(res_d)
            if (ci + 1) % 6 == 0 or (ci + 1) == len(chunks):
                print(f"  chunk {ci+1}/{len(chunks)} -> {len(extracted):,} valid ({time.time()-t_ext:.1f}s)", flush=True)
    print(f"Extracted {len(extracted):,}/{len(needed_rcs):,} valid strictly-D3-unseen ordered crystals ({time.time()-t_ext:.1f}s)", flush=True)

    # Process each multi-environment host family: conformer clustering, switching vs control, CS-3a & CS-3b!
    fam_rows = []
    env_rows = []
    # CSR graph storage for all environments + canonical conformer A/B templates per family!
    fam_hz_ptr, fam_cov_ptr = [0], [0]
    buf_fhz, buf_fharom, buf_fposA, buf_fposB, buf_fcore = [], [], [], [], []
    buf_fmmffA, buf_fmmffB = [], []
    buf_fcu, buf_fcv, buf_fcbt = [], [], []

    env_hpos_ptr, env_e_ptr = [0], [0]
    buf_ehpos_obs, buf_ehpos_A, buf_ehpos_B = [], [], []
    buf_ehpos_A_blind, buf_ehpos_B_blind = [], []
    buf_ehpos_A_mmff, buf_ehpos_B_mmff = [], []
    buf_ez, buf_epos, buf_erole, buf_earom = [], [], [], []

    seen_axis_wl = set()
    ctrl_counts = Counter()
    sw_counts = Counter()
    mmff_ok = 0

    for axis in ("counterion_swap", "solvate_swap", "cocrystal_swap", "metal_partner_swap"):
        print(f"  Clustering & aligning axis={axis} ({len(selected_hosts[axis])} candidate hosts)...", flush=True)
        for hk, (gkey, env_map) in selected_hosts[axis]:
            items = list(env_map.items())[:10]
            valid_envs = []
            for p_var, (rc, tk, pinfo) in items:
                if rc in extracted:
                    valid_envs.append((p_var, rc, tk, pinfo, extracted[rc]))
            if len(valid_envs) < 3:
                continue

            # Group by exact WL topology (handles constitutional isomers with same formula!)
            by_wl = defaultdict(list)
            for ve in valid_envs:
                by_wl[ve[4]["wl"]].append(ve)
            top_wl, grp = max(by_wl.items(), key=lambda kv: len(kv[1]))
            if len(grp) < 3 or (axis, top_wl) in seen_axis_wl:
                continue

            # Pairwise rigid-core Kabsch check to identify the dominant conformational switching mode!
            M = len(grp)
            best_sw = None
            max_pair_flex = -1.0
            any_valid_pair = False
            for i in range(M):
                for j in range(i + 1, M):
                    al = align_pair_rigid_core(grp[i][4], grp[j][4])
                    if al is None:
                        continue
                    any_valid_pair = True
                    if al["flex_rmsd"] > max_pair_flex:
                        max_pair_flex = al["flex_rmsd"]
                    if al["n_flex"] >= 2 and 0.75 <= al["flex_rmsd"] and 1.0 <= al["max_shift"] <= 6.5:
                        if best_sw is None or al["flex_rmsd"] > best_sw[2]["flex_rmsd"]:
                            best_sw = (i, j, al)

            if not any_valid_pair:
                continue

            is_switching = best_sw is not None
            if not is_switching:
                # Non-switching control: require genuinely similar conformer across all envs!
                if max_pair_flex >= 0.45 or ctrl_counts[axis] >= 25:
                    continue
                # Use env 0 as reference, align all M envs onto env 0
                ref_idx = 0
                h_ref = grp[ref_idx][4]
                core_mask = np.ones(len(h_ref["z"]), dtype=bool)
                aligned_envs = []
                for m_i, (p_var, rc, tk, pinfo, hm) in enumerate(grp):
                    if m_i == ref_idx:
                        aligned_envs.append((m_i, p_var, rc, tk, pinfo, hm, np.eye(3), np.zeros(3), 0.0, h_ref["pos"]))
                    else:
                        al = align_onto_fixed_core(h_ref, core_mask, hm)
                        if al is not None:
                            aligned_envs.append((m_i, p_var, rc, tk, pinfo, hm, al["R_ref2tgt"], al["t_ref2tgt"], al["core_rmsd"], al["pos_in_ref"]))
                if len(aligned_envs) < 3:
                    continue
                # Generate an alternative RDKit conformer B_alt (with hard 4s timeout!) for non-switching control testing
                pos_A_ref = h_ref["pos"].copy()
                mmff_alt = generate_rdkit_mmff_templates(h_ref["z"], h_ref["ei"], h_ref["bt"], pos_A_ref, None, core_mask, timeout_s=4.0)
                if mmff_alt is None:
                    continue
                pos_B_ref, core_mask, flex_rmsd_fam, max_shift_fam, core_rmsd_fam = mmff_alt
                has_mmff = False
                mmff_A_ref = pos_A_ref.copy()
                mmff_B_ref = pos_B_ref.copy()
                mmff_dA, mmff_dB = 0.0, 0.0
                # All aligned environments are label=1 (conformer A); use env 0 as template A, RDKit as B
                env_entries = []
                for tup in aligned_envs:
                    m_i, p_var, rc, tk, pinfo, hm, R_r2t, t_r2t, c_rmsd, pos_in_ref = tup
                    env_entries.append({
                        "m_i": m_i, "p_var": p_var, "rc": rc, "tk": tk, "pinfo": pinfo, "hm": hm,
                        "R_r2t": R_r2t, "t_r2t": t_r2t, "core_rmsd": c_rmsd, "pos_in_ref": pos_in_ref,
                        "true_label": 1, "rmsd_to_A": float(np.sqrt(np.mean(np.sum((pos_in_ref - pos_A_ref) ** 2, axis=-1)))),
                        "rmsd_to_B": float(np.sqrt(np.mean(np.sum((pos_in_ref - pos_B_ref) ** 2, axis=-1)))),
                    })
                ctrl_counts[axis] += 1
            else:
                # SWITCHING FAMILY!
                i_A, j_B, sw_al = best_sw
                h_ref = grp[i_A][4]
                core_mask = sw_al["core_mask"]
                flex_mask = sw_al["flex_mask"]
                pos_A_ref = h_ref["pos"].copy()
                # Transform j_B back into i_A's canonical reference frame
                Q_B_perm = grp[j_B][4]["pos"][sw_al["perm"]]
                pos_B_ref = (Q_B_perm - sw_al["t"][None, :]) @ sw_al["R"]
                core_rmsd_fam = float(sw_al["core_rmsd"])
                flex_rmsd_fam = float(sw_al["flex_rmsd"])
                max_shift_fam = float(sw_al["max_shift"])

                # Align ALL M environments onto h_ref's rigid core & assign to conformer cluster A (1) or B (0)
                env_entries = []
                for m_i, (p_var, rc, tk, pinfo, hm) in enumerate(grp):
                    if m_i == i_A:
                        R_r2t, t_r2t, c_rmsd, pos_in_ref = np.eye(3), np.zeros(3), 0.0, pos_A_ref.copy()
                    else:
                        al = align_onto_fixed_core(h_ref, core_mask, hm)
                        if al is None:
                            continue
                        R_r2t, t_r2t, c_rmsd, pos_in_ref = al["R_ref2tgt"], al["t_ref2tgt"], al["core_rmsd"], al["pos_in_ref"]
                    dA = float(np.sqrt(np.mean(np.sum((pos_in_ref[flex_mask] - pos_A_ref[flex_mask]) ** 2, axis=-1))))
                    dB = float(np.sqrt(np.mean(np.sum((pos_in_ref[flex_mask] - pos_B_ref[flex_mask]) ** 2, axis=-1))))
                    # Require crisp cluster assignment (avoid ambiguous 3rd conformers halfway between A and B!)
                    if min(dA, dB) > 0.80 and min(dA, dB) > 0.65 * max(dA, dB):
                        continue
                    lbl = 1 if dA <= dB else 0
                    env_entries.append({
                        "m_i": m_i, "p_var": p_var, "rc": rc, "tk": tk, "pinfo": pinfo, "hm": hm,
                        "R_r2t": R_r2t, "t_r2t": t_r2t, "core_rmsd": c_rmsd, "pos_in_ref": pos_in_ref,
                        "true_label": lbl, "rmsd_to_A": dA, "rmsd_to_B": dB,
                    })

                nA = sum(1 for e in env_entries if e["true_label"] == 1)
                nB = sum(1 for e in env_entries if e["true_label"] == 0)
                if len(env_entries) < 3 or nA < 1 or nB < 1:
                    continue

                # CS-3b: Pure de novo RDKit-MMFF94 blind templates from 2D graph ONLY!
                mmff_res = generate_rdkit_mmff_templates(h_ref["z"], h_ref["ei"], h_ref["bt"], pos_A_ref, pos_B_ref, core_mask)
                if mmff_res is not None:
                    mmff_A_ref, mmff_B_ref, mmff_dA, mmff_dB, _, _ = mmff_res
                    has_mmff = True
                    mmff_ok += 1
                else:
                    mmff_A_ref, mmff_B_ref = pos_A_ref.copy(), pos_B_ref.copy()
                    mmff_dA, mmff_dB = -1.0, -1.0
                    has_mmff = False
                sw_counts[axis] += 1

            seen_axis_wl.add((axis, top_wl))
            fam_id = len(fam_rows)

            # Determine CS-3a Leave-One-Out strict blind templates for EVERY environment m!
            idx_A_list = [k for k, e in enumerate(env_entries) if e["true_label"] == 1]
            idx_B_list = [k for k, e in enumerate(env_entries) if e["true_label"] == 0]

            # Save family-level canonical graph & templates
            nh = len(h_ref["z"])
            ei = h_ref["ei"]; bt = h_ref["bt"]
            if ei.shape[1] > 0:
                undir = ei[0] < ei[1]
                cu, cv, cbt = ei[0, undir].astype(np.uint16), ei[1, undir].astype(np.uint16), bt[undir].astype(np.uint8)
            else:
                cu = np.zeros((0,), dtype=np.uint16); cv = np.zeros((0,), dtype=np.uint16); cbt = np.zeros((0,), dtype=np.uint8)

            buf_fhz.append(h_ref["z"].astype(np.uint8))
            buf_fharom.append(h_ref["arom"].astype(np.uint8))
            buf_fposA.append(pos_A_ref.astype(np.float32))
            buf_fposB.append(pos_B_ref.astype(np.float32))
            buf_fmmffA.append(mmff_A_ref.astype(np.float32))
            buf_fmmffB.append(mmff_B_ref.astype(np.float32))
            buf_fcore.append(core_mask.astype(np.bool_))
            fam_hz_ptr.append(fam_hz_ptr[-1] + nh)
            buf_fcu.append(cu); buf_fcv.append(cv); buf_fcbt.append(cbt)
            fam_cov_ptr.append(fam_cov_ptr[-1] + len(cu))

            n_cs3a_blind = 0
            for k_e, ee in enumerate(env_entries):
                R, t = ee["R_r2t"], ee["t_r2t"]
                # Standard CS-2 docked templates: canonical (A, B) docked onto env m's rigid core
                pos_A_in_m = pos_A_ref @ R.T + t
                pos_B_in_m = pos_B_ref @ R.T + t
                pos_obs_in_m = ee["pos_in_ref"] @ R.T + t

                # CS-3a Strict Cross-Environment Blind Templates (source A strictly from k' != k_e, source B strictly from k'' != k_e!)
                ext_A = [k2 for k2 in idx_A_list if k2 != k_e]
                ext_B = [k2 for k2 in idx_B_list if k2 != k_e]
                if is_switching and ext_A and ext_B:
                    # Pick external A & B templates closest to cluster centroids (strictly excluding env k_e!)
                    src_A = min(ext_A, key=lambda k2: env_entries[k2]["rmsd_to_A"])
                    src_B = min(ext_B, key=lambda k2: env_entries[k2]["rmsd_to_B"])
                    pos_A_blind_in_m = env_entries[src_A]["pos_in_ref"] @ R.T + t
                    pos_B_blind_in_m = env_entries[src_B]["pos_in_ref"] @ R.T + t
                    cs3a_blind = True
                    n_cs3a_blind += 1
                else:
                    pos_A_blind_in_m = pos_A_in_m
                    pos_B_blind_in_m = pos_B_in_m
                    cs3a_blind = False

                # CS-3b Pure RDKit-MMFF94 Blind Templates docked onto env m's rigid core
                pos_A_mmff_in_m = mmff_A_ref @ R.T + t
                pos_B_mmff_in_m = mmff_B_ref @ R.T + t

                hm = ee["hm"]
                env_idx = len(env_rows)
                buf_ehpos_obs.append(pos_obs_in_m.astype(np.float32))
                buf_ehpos_A.append(pos_A_in_m.astype(np.float32))
                buf_ehpos_B.append(pos_B_in_m.astype(np.float32))
                buf_ehpos_A_blind.append(pos_A_blind_in_m.astype(np.float32))
                buf_ehpos_B_blind.append(pos_B_blind_in_m.astype(np.float32))
                buf_ehpos_A_mmff.append(pos_A_mmff_in_m.astype(np.float32))
                buf_ehpos_B_mmff.append(pos_B_mmff_in_m.astype(np.float32))
                env_hpos_ptr.append(env_hpos_ptr[-1] + nh)

                buf_ez.append(hm["env_z"].astype(np.uint8))
                buf_epos.append(hm["env_pos"].astype(np.float32))
                buf_erole.append(hm["env_role"].astype(np.uint8))
                buf_earom.append(hm["env_arom"].astype(np.uint8))
                env_e_ptr.append(env_e_ptr[-1] + len(hm["env_z"]))

                env_rows.append({
                    "env_idx": env_idx,
                    "fam_id": fam_id,
                    "axis": axis,
                    "is_switching_fam": bool(is_switching),
                    "host_key": hk,
                    "refcode": ee["rc"],
                    "partner_variant": ee["p_var"],
                    "partners_all": ee["pinfo"]["partners_key"],
                    "spacegroup": hm["spacegroup"],
                    "temp_K": float(ee["tk"]),
                    "true_label": int(ee["true_label"]),
                    "rmsd_to_A": round(float(ee["rmsd_to_A"]), 4),
                    "rmsd_to_B": round(float(ee["rmsd_to_B"]), 4),
                    "core_rmsd_env": round(float(ee["core_rmsd"]), 4),
                    "cs3a_strict_blind": bool(cs3a_blind),
                    "cs3b_has_mmff": bool(has_mmff),
                    "density_calc": round(float(hm["density_calc"]), 4),
                    "cell_vol_per_heavy": round(float(hm["cell_vol_per_heavy"]), 3),
                    "heavy_packing_frac": round(float(hm["heavy_packing_frac"]), 4),
                    "partner_n_heavy": round(float(hm["partner_n_heavy"]), 2),
                    "partner_polarity": round(float(hm["partner_polarity"]), 4),
                    "n_hbond_3p3": int(hm["n_hbond_3p3"]),
                    "n_pipi_4p2": int(hm["n_pipi_4p2"]),
                    "env_frac_hostcopy": round(float(hm["env_frac_hostcopy"]), 4),
                    "env_frac_counterion": round(float(hm["env_frac_counterion"]), 4),
                    "env_frac_solvent": round(float(hm["env_frac_solvent"]), 4),
                    "env_frac_coformer": round(float(hm["env_frac_coformer"]), 4),
                    "env_frac_metal": round(float(hm["env_frac_metal"]), 4),
                })

            fam_rows.append({
                "fam_id": fam_id,
                "axis": axis,
                "host_key": hk,
                "wl_hash": top_wl,
                "is_switching": bool(is_switching),
                "n_envs": len(env_entries),
                "n_env_A": len(idx_A_list),
                "n_env_B": len(idx_B_list),
                "n_cs3a_blind_envs": n_cs3a_blind,
                "has_cs3b_mmff": bool(has_mmff),
                "mmff_rmsd_A": round(float(mmff_dA), 4),
                "mmff_rmsd_B": round(float(mmff_dB), 4),
                "n_heavy": nh,
                "n_core": int(core_mask.sum()),
                "n_flex": int((~core_mask).sum()),
                "core_rmsd": round(core_rmsd_fam, 4),
                "flex_rmsd": round(flex_rmsd_fam, 4),
                "max_shift": round(max_shift_fam, 4),
            })

    def cat_or(lst, tail, dtype):
        return np.concatenate(lst, axis=0) if lst else np.zeros((0,) + tail, dtype=dtype)

    df_fam = pd.DataFrame(fam_rows)
    df_env = pd.DataFrame(env_rows)
    pq.write_table(pa.Table.from_pandas(df_fam, preserve_index=False), out_dir / "cs_ordered_families.parquet")
    pq.write_table(pa.Table.from_pandas(df_env, preserve_index=False), out_dir / "cs_ordered_envs.parquet")
    np.savez(
        out_dir / "cs_ordered_graphs.npz",
        fam_hz_ptr=np.array(fam_hz_ptr, dtype=np.int64),
        fam_hz=cat_or(buf_fhz, (), np.uint8),
        fam_harom=cat_or(buf_fharom, (), np.uint8),
        fam_posA=cat_or(buf_fposA, (3,), np.float32),
        fam_posB=cat_or(buf_fposB, (3,), np.float32),
        fam_mmffA=cat_or(buf_fmmffA, (3,), np.float32),
        fam_mmffB=cat_or(buf_fmmffB, (3,), np.float32),
        fam_core=cat_or(buf_fcore, (), np.bool_),
        fam_cov_ptr=np.array(fam_cov_ptr, dtype=np.int64),
        fam_cu=cat_or(buf_fcu, (), np.uint16),
        fam_cv=cat_or(buf_fcv, (), np.uint16),
        fam_cbt=cat_or(buf_fcbt, (), np.uint8),
        env_hpos_ptr=np.array(env_hpos_ptr, dtype=np.int64),
        env_hpos_obs=cat_or(buf_ehpos_obs, (3,), np.float32),
        env_hpos_A=cat_or(buf_ehpos_A, (3,), np.float32),
        env_hpos_B=cat_or(buf_ehpos_B, (3,), np.float32),
        env_hpos_A_blind=cat_or(buf_ehpos_A_blind, (3,), np.float32),
        env_hpos_B_blind=cat_or(buf_ehpos_B_blind, (3,), np.float32),
        env_hpos_A_mmff=cat_or(buf_ehpos_A_mmff, (3,), np.float32),
        env_hpos_B_mmff=cat_or(buf_ehpos_B_mmff, (3,), np.float32),
        env_e_ptr=np.array(env_e_ptr, dtype=np.int64),
        env_z=cat_or(buf_ez, (), np.uint8),
        env_pos=cat_or(buf_epos, (3,), np.float32),
        env_role=cat_or(buf_erole, (), np.uint8),
        env_arom=cat_or(buf_earom, (), np.uint8),
    )

    summary = {
        "n_families_total": len(df_fam),
        "n_switching_families": int(df_fam["is_switching"].sum()) if len(df_fam) else 0,
        "n_control_families": int((~df_fam["is_switching"]).sum()) if len(df_fam) else 0,
        "n_envs_total": len(df_env),
        "n_switching_envs": int(df_env["is_switching_fam"].sum()) if len(df_env) else 0,
        "n_cs3a_strict_blind_envs": int(df_env["cs3a_strict_blind"].sum()) if len(df_env) else 0,
        "n_cs3b_mmff_families": int(df_fam["has_cs3b_mmff"].sum()) if len(df_fam) else 0,
        "switching_by_axis": dict(sw_counts),
        "control_by_axis": dict(ctrl_counts),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    print("[Tier A: CS-Ordered-MultiEnv] COMPLETE:", json.dumps(summary, indent=2), flush=True)
    return summary


def build_disordered_multienv(out_dir: Path, d3_train_fams: set, d3_train_dois: set, d3_train_hashes: set):
    """
    Tier B: Strictly D3-unseen M >= 3 Disordered Crystal Environments per host with
    continuous experimental occupancy p_A(E_m) aligned to consistent (A, B) conformer states!
    Also stores exact cross-environment transplanted conformers (A_from_other, B_from_other)
    plus ordered external 6 A environment so Script 33 evaluates BOTH CS-2 & CS-3!
    """
    t0 = time.time()
    v1_df = pq.read_table("/data/disorderGNN/dataset_v1/v1_assemblies_index.parquet").to_pandas()
    v1_clean = v1_df[
        (v1_df["n_conformers"] == 2) & (v1_df["is_primary_dedup"])
        & (v1_df["r_factor"].notna()) & (v1_df["r_factor"] <= 10.0)
        & (~v1_df["is_solvent_or_counterion_only"])
        & (~v1_df["refcode_family"].astype(str).isin(d3_train_fams))
        & (~v1_df["doi"].fillna("").astype(str).str.strip().str.lower().isin(d3_train_dois))
        & (~v1_df["canonical_graph_hash"].astype(str).isin(d3_train_hashes))
    ].copy().reset_index(drop=True)

    by_host = defaultdict(dict)
    for r in v1_clean.itertuples(index=False):
        p = parse_formula_v2(r.formula)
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
                "pinfo": p,
                "occ_major": float(r.occ_major),
                "occ_minor": float(r.occ_minor),
                "temp_K": float(r.temperature_K) if pd.notna(r.temperature_K) else 150.0,
                "r_factor": float(r.r_factor),
                "spacegroup": str(r.spacegroup),
                "wl": str(r.canonical_graph_hash),
            }

    # Collect hosts with >= 3 distinct partner environments sharing the same WL hash
    cand_groups = []
    needed_sids = {}
    for hk, env_map in by_host.items():
        if len(env_map) < 3:
            continue
        by_wl = defaultdict(list)
        for it in env_map.values():
            by_wl[it["wl"]].append(it)
        for wl, grp in by_wl.items():
            if len(grp) >= 3:
                grp = sorted(grp, key=lambda x: x["r_factor"])[:12]
                cand_groups.append((hk, wl, grp))
                for it in grp:
                    needed_sids[it["sample_id"]] = (it["shard_id"], it["idx_in_shard"])

    print(f"[Tier B: CS-Disordered-MultiEnv] Loading {len(needed_sids)} crystals across {len(cand_groups)} D3-unseen M>=3 host groups...", flush=True)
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
                comp = m23.extract_disordered_component(rec)
                if comp is not None:
                    rec_cache[sid] = rec
                    comp_cache[sid] = comp

    fam_rows, env_rows = [], []
    # Also store exact aligned native + blind cross-transplanted coordinates + ordered 6 A env!
    env_h_ptr, env_cov_ptr, env_e_ptr = [0], [0], [0]
    buf_hz, buf_hdis = [], []
    buf_natA, buf_natB, buf_bldA, buf_bldB = [], [], [], []
    buf_cu, buf_cv, buf_cbt = [], [], []
    buf_ez, buf_epos = [], []

    for hk, wl, grp in cand_groups:
        loaded = [(it, comp_cache[it["sample_id"]], rec_cache[it["sample_id"]]) for it in grp if it["sample_id"] in comp_cache]
        if len(loaded) < 3:
            continue

        # Try picking the anchor environment that aligns with the largest number of sibling environments!
        best_cluster = None
        for anc_i in range(min(len(loaded), 4)):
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
        # Give anchor its own strictly external blind template from sibling #1!
        best_cluster[0]["bldA"] = best_cluster[1]["from_anchor_in_ref_A"]
        best_cluster[0]["bldB"] = best_cluster[1]["from_anchor_in_ref_B"]

        ref_c = best_cluster[0]["c"]
        ei = ref_c["ei"]; bt = ref_c["bt"]
        if ei.shape[1] > 0:
            undir = ei[0] < ei[1]
            cu, cv, cbt = ei[0, undir].astype(np.uint16), ei[1, undir].astype(np.uint16), bt[undir].astype(np.uint8)
        else:
            cu = np.zeros((0,), dtype=np.uint16); cv = np.zeros((0,), dtype=np.uint16); cbt = np.zeros((0,), dtype=np.uint8)

        # Build external ordered 6 A crystal env for each aligned member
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
            "fam_id": fam_id,
            "host_key": hk,
            "wl_hash": wl,
            "n_envs": len(valid_members),
            "has_reversal": bool(has_rev),
            "pA_min": round(float(min(pAs)), 4),
            "pA_max": round(float(max(pAs)), 4),
            "pA_range": round(float(max(pAs) - min(pAs)), 4),
            "n_reversed_vs_anchor": int(sum(1 for a in valid_members if a["is_rev"])),
        })
        for a in valid_members:
            it = a["it"]
            nh = len(ref_c["z"])
            env_idx = len(env_rows)
            buf_hz.append(ref_c["z"].astype(np.uint8))
            buf_hdis.append(a["both_act"].astype(np.bool_))
            buf_natA.append(a["natA"].astype(np.float32))
            buf_natB.append(a["natB"].astype(np.float32))
            buf_bldA.append(a["bldA"].astype(np.float32))
            buf_bldB.append(a["bldB"].astype(np.float32))
            env_h_ptr.append(env_h_ptr[-1] + nh)

            buf_cu.append(cu); buf_cv.append(cv); buf_cbt.append(cbt)
            env_cov_ptr.append(env_cov_ptr[-1] + len(cu))

            buf_ez.append(a["ez"].astype(np.uint8))
            buf_epos.append(a["epos"].astype(np.float32))
            env_e_ptr.append(env_e_ptr[-1] + len(a["ez"]))

            env_rows.append({
                "env_idx": env_idx,
                "fam_id": fam_id,
                "host_key": hk,
                "sample_id": it["sample_id"],
                "refcode": it["refcode"],
                "partners_key": it["partners_key"],
                "spacegroup": it["spacegroup"],
                "temp_K": float(it["temp_K"]),
                "is_reversed_vs_anchor": bool(a["is_rev"]),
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
        hz=cat_or(buf_hz, (), np.uint8),
        hdis=cat_or(buf_hdis, (), np.bool_),
        natA=cat_or(buf_natA, (3,), np.float32),
        natB=cat_or(buf_natB, (3,), np.float32),
        bldA=cat_or(buf_bldA, (3,), np.float32),
        bldB=cat_or(buf_bldB, (3,), np.float32),
        env_cov_ptr=np.array(env_cov_ptr, dtype=np.int64),
        cu=cat_or(buf_cu, (), np.uint16),
        cv=cat_or(buf_cv, (), np.uint16),
        cbt=cat_or(buf_cbt, (), np.uint8),
        env_e_ptr=np.array(env_e_ptr, dtype=np.int64),
        ez=cat_or(buf_ez, (), np.uint8),
        epos=cat_or(buf_epos, (3,), np.float32),
    )
    summary = {
        "n_disordered_families_Mge3": len(df_dfam),
        "n_disordered_envs_total": len(df_denv),
        "n_families_with_reversal": int(df_dfam["has_reversal"].sum()) if len(df_dfam) else 0,
        "n_families_non_reversal": int((~df_dfam["has_reversal"]).sum()) if len(df_dfam) else 0,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    print("[Tier B: CS-Disordered-MultiEnv] COMPLETE:", json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    t0 = time.time()
    out_dir = Path("/data/disorderGNN/phase3/crystalswitch_bench")
    out_dir.mkdir(parents=True, exist_ok=True)

    p1_df = pq.read_table("/data/disorderGNN/phase1/phase1_core_index.parquet").to_pandas()
    p1_tr = p1_df[p1_df["split"] == "train"]
    d3_train_fams = set(p1_tr["refcode_family"].astype(str))
    d3_train_dois = set(str(x).strip().lower() for x in p1_tr["doi"].dropna() if str(x).strip())
    d3_train_hashes = set(p1_tr["canonical_graph_hash"].dropna().astype(str))

    sum_a = build_ordered_multienv(out_dir, d3_train_fams, d3_train_dois, d3_train_hashes)
    sum_b = build_disordered_multienv(out_dir, d3_train_fams, d3_train_dois, d3_train_hashes)

    audit = {
        "tier_A_ordered_multienv": sum_a,
        "tier_B_disordered_multienv": sum_b,
        "strict_d3_zero_overlap": ["refcode_family", "doi", "canonical_graph_hash"],
        "total_elapsed_seconds": round(time.time() - t0, 2),
    }
    with open(out_dir / "crystalswitch_build_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    print("\n=== CRYSTALSWITCH-BENCH BUILD COMPLETE ===", flush=True)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
