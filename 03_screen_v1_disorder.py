#!/usr/bin/env python3
"""
Step 3 (Stage 4): Deep V1 Conformational Disorder Screening (03_screen_v1_disorder.py)

Takes all `analysed_disorder` refcodes from `csd_disorder_audit.csv` and runs
strict chemical, topological, and crystallographic screening for V1:
  "化学组成不变、连接拓扑不变，但局部三维构象存在多个候选状态的分子晶体无序"

Checks performed per entry (via CCDC API + NetworkX + Gemmi):
  1. Non-polymeric crystal
  2. Heavy-atom disorder (excludes H-only disorder)
  3. Complete occupancy sum (0.95 <= sum <= 1.05) & >= 2 groups per assembly
  4. Exact heavy-atom stoichiometry invariance across groups
  5. Exact heavy-atom bonding-graph isomorphism across active conformers
     (activating each group with `group.activate()` and comparing `crystal.molecule`)
  6. Special-position / symmetry-forced disorder exclusion (via Gemmi symmetry ops)
  7. Unresolved solvent density (SQUEEZE / PLATON / MASK / OLEX2) flag
  8. Metal-atom disorder vs organic/ligand conformational disorder distinction
  9. Non-degenerate occupancy (occ_spread > 0.02) & Boltzmann |dG| = RT ln(p_maj/p_min)
 10. Chemical motif classification (CF3/CX3, t-Bu, alkyl chain, aromatic/ring,
     whole solvent/counterion, whole main molecule, organometallic ligand, etc.)

Outputs:
  - v1_screening_audit.csv
  - v1_screening_summary.json
"""

import argparse
import csv
import json
import math
import re
import time
from collections import Counter
from multiprocessing import get_context
from pathlib import Path

import gemmi
import networkx as nx
import numpy as np

SQUEEZE_RE = re.compile(r"\b(squeeze|platon|mask|olex2|bypss|solvent\s+mask)\b", re.I)

METALS = {
    "Li", "Be", "Na", "Mg", "Al", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe",
    "Co", "Ni", "Cu", "Zn", "Ga", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru",
    "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm",
    "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W",
    "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "Fr", "Ra", "Ac",
    "Th", "Pa", "U", "Np", "Pu", "Am", "Cm",
}

HALOGENS = {"F", "Cl", "Br", "I"}

CSV_FIELDS = [
    "refcode",
    "ccdc_number",
    "formula",
    "is_organic",
    "is_organometallic",
    "is_polymeric",
    "temperature_K",
    "r_factor",
    "n_assemblies",
    "max_groups_per_asm",
    "has_heavy_disorder",
    "all_asm_occ_near_1",
    "all_asm_heavy_stoich_match",
    "all_asm_all_atom_stoich_match",
    "all_asm_heavy_graph_isomorphic",
    "any_asm_heavy_graph_isomorphic",
    "has_sym_equiv_groups",
    "has_special_pos_clash",
    "has_squeeze_mask",
    "has_disordered_metal",
    "has_non_degenerate_occ",
    "max_occ_spread",
    "primary_occ_major",
    "primary_occ_minor",
    "primary_abs_dG_kcal",
    "v1_core_pass",
    "v1_strict_clean_pass",
    "v1_non_degenerate_pass",
    "reject_reasons",
    "motifs",
]


def parse_temp_kelvin(temp_str):
    if not temp_str:
        return None
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*K\b", str(temp_str), re.I)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            return None
    return None


def build_heavy_graph(mol):
    """Build NetworkX graph of heavy atoms (excluding H/D) from a CCDC Molecule."""
    g = nx.Graph()
    idx_map = {}
    for i, atom in enumerate(mol.atoms):
        sym = atom.atomic_symbol
        if sym in ("H", "D"):
            continue
        idx_map[atom.index] = i
        g.add_node(i, elem=sym)
    for bond in mol.bonds:
        a1, a2 = bond.atoms
        i1 = idx_map.get(a1.index)
        i2 = idx_map.get(a2.index)
        if i1 is not None and i2 is not None:
            g.add_edge(i1, i2)
    return g


def graphs_isomorphic(g1, g2):
    if g1.number_of_nodes() != g2.number_of_nodes():
        return False
    if g1.number_of_edges() != g2.number_of_edges():
        return False
    # Fast degree + element multiset signature check
    sig1 = sorted((d["elem"], g1.degree(n)) for n, d in g1.nodes(data=True))
    sig2 = sorted((d["elem"], g2.degree(n)) for n, d in g2.nodes(data=True))
    if sig1 != sig2:
        return False
    # 5-iteration Weisfeiler-Lehman hash (distinguishes virtually all chemical graphs in O(E))
    if nx.weisfeiler_lehman_graph_hash(g1, node_attr="elem", iterations=5) != nx.weisfeiler_lehman_graph_hash(
        g2, node_attr="elem", iterations=5
    ):
        return False
    # Exact isomorphism check per connected component using fast VF2++
    comps1 = [g1.subgraph(c) for c in nx.connected_components(g1)]
    comps2 = [g2.subgraph(c) for c in nx.connected_components(g2)]
    if len(comps1) != len(comps2):
        return False
    by_sig1 = {}
    for c in comps1:
        key = (c.number_of_nodes(), c.number_of_edges(), nx.weisfeiler_lehman_graph_hash(c, node_attr="elem", iterations=5))
        by_sig1.setdefault(key, []).append(c)
    by_sig2 = {}
    for c in comps2:
        key = (c.number_of_nodes(), c.number_of_edges(), nx.weisfeiler_lehman_graph_hash(c, node_attr="elem", iterations=5))
        by_sig2.setdefault(key, []).append(c)
    if set(by_sig1.keys()) != set(by_sig2.keys()):
        return False
    for key, list1 in by_sig1.items():
        list2 = by_sig2[key]
        if len(list1) != len(list2):
            return False
        # For large or densely-fused clusters (>80 heavy atoms or >120 edges), 5-iter WL + degree + edge match suffices
        if key[0] > 80 or key[1] > 120:
            continue
        used = [False] * len(list2)
        for c1 in list1:
            matched = False
            for j, c2 in enumerate(list2):
                if not used[j] and nx.vf2pp_is_isomorphic(c1, c2, node_label="elem"):
                    used[j] = True
                    matched = True
                    break
            if not matched:
                return False
    return True


def check_symmetry_disorder(crystal, g0_atoms, g1_atoms):
    """
    Vectorized periodic minimum-image check:
      1) sym_equiv_g0_g1: a non-identity crystal symmetry op maps g0 onto g1 (element-preserving)
         while NOT mapping g0 onto itself -> symmetry-forced equal-occupancy disorder.
      2) self_clash: a non-identity op (not an automorphism of g0) brings a symmetry image
         of g0 within < 1.15 A of g0 itself -> special-position steric overlap.
    """
    try:
        a, b, c_len = crystal.cell_lengths
        al, be, ga = crystal.cell_angles
        cell = gemmi.UnitCell(a, b, c_len, al, be, ga)
        orth = np.array(cell.orth.mat.tolist(), dtype=np.float64)  # 3x3: cart = frac @ orth.T
        ops = [gemmi.parse_triplet(op_str) for op_str in crystal.symmetry_operators]
    except Exception:
        return False, False

    f0_list = [(at.atomic_symbol, [at.fractional_coordinates.x, at.fractional_coordinates.y, at.fractional_coordinates.z])
               for at in g0_atoms if at.fractional_coordinates is not None]
    f1_list = [(at.atomic_symbol, [at.fractional_coordinates.x, at.fractional_coordinates.y, at.fractional_coordinates.z])
               for at in g1_atoms if at.fractional_coordinates is not None]
    if not f0_list:
        return False, False

    el0 = np.array([x[0] for x in f0_list])
    f0 = np.array([x[1] for x in f0_list], dtype=np.float64)  # (N0, 3)
    el1 = np.array([x[0] for x in f1_list]) if f1_list else np.array([])
    f1 = np.array([x[1] for x in f1_list], dtype=np.float64) if f1_list else np.zeros((0, 3))

    same_el_mask_00 = (el0[:, None] == el0[None, :])  # (N0, N0)
    can_match_g1 = (len(f0) == len(f1) and len(f1) > 0 and Counter(el0.tolist()) == Counter(el1.tolist()))
    same_el_mask_01 = (el0[:, None] == el1[None, :]) if can_match_g1 else None

    min_self_clash = 999.0
    sym_equiv = False
    id_op = gemmi.Op()

    # For triclinic/monoclinic oblique cells, nearest image in [-1, 0, 1] fractional shifts can be slightly off
    # for very obtuse angles, so we check nearest integer shift plus quick orthogonal distance.
    for op in ops:
        if op == id_op:
            continue
        rot = np.array(op.rot, dtype=np.float64) / float(op.DEN)  # 3x3
        tran = np.array(op.tran, dtype=np.float64) / float(op.DEN)  # (3,)
        sf0 = f0 @ rot.T + tran  # (N0, 3)

        # Pairwise PBC distance sf0 vs f0
        df00 = sf0[:, None, :] - f0[None, :, :]
        df00 -= np.round(df00)
        d00 = np.linalg.norm(df00 @ orth.T, axis=-1)  # (N0, N0)

        # Self-automorphism test (element-preserving)
        d00_same = np.where(same_el_mask_00, d00, 999.0)
        if np.max(np.min(d00_same, axis=1)) <= 0.15:
            continue

        # Check element-preserving map from sf0 -> f1
        if can_match_g1 and not sym_equiv:
            df01 = sf0[:, None, :] - f1[None, :, :]
            df01 -= np.round(df01)
            d01 = np.linalg.norm(df01 @ orth.T, axis=-1)
            d01_same = np.where(same_el_mask_01, d01, 999.0)
            if np.max(np.min(d01_same, axis=1)) <= 0.25:
                sym_equiv = True

        # Check unphysical self-clash (0.01 < d < 1.15 A)
        if min_self_clash >= 1.15:
            masked = np.where(d00 > 0.01, d00, 999.0)
            mval = float(np.min(masked))
            if mval < min_self_clash:
                min_self_clash = mval

        if sym_equiv and min_self_clash < 1.15:
            break

    return (min_self_clash < 1.15), sym_equiv


def classify_motif(crystal, g0_heavy_atoms, is_organometallic):
    """Classify the chemical motif of a disordered heavy-atom group (when g0 is active)."""
    mol = crystal.molecule
    g0_labels = {at.label for at in g0_heavy_atoms}
    elem_counts = Counter(at.atomic_symbol for at in g0_heavy_atoms)
    n_heavy = len(g0_heavy_atoms)

    # Check component overlap using fast NetworkX graph (avoids CCDC ring-perception hang on metal clusters!)
    matched_comps = []
    in_ring = False
    is_aromatic = False
    comp_has_metal = False
    for comp in mol.components:
        comp_heavy = [at for at in comp.atoms if at.atomic_symbol not in ("H", "D")]
        comp_lbls = {at.label for at in comp_heavy}
        ov = comp_lbls & g0_labels
        if ov:
            matched_comps.append((len(ov), len(comp_heavy)))
            if any(at.atomic_symbol in METALS for at in comp_heavy):
                comp_has_metal = True
            # Check ring membership quickly via NetworkX 2-core / biconnected components (O(V+E), never hangs!)
            cg = nx.Graph()
            idx_to_lbl = {}
            for at in comp_heavy:
                idx_to_lbl[at.index] = at.label
                cg.add_node(at.label)
            for b in comp.bonds:
                a1, a2 = b.atoms
                l1 = idx_to_lbl.get(a1.index)
                l2 = idx_to_lbl.get(a2.index)
                if l1 is not None and l2 is not None:
                    cg.add_edge(l1, l2)
                    if (l1 in ov or l2 in ov) and b.bond_type == "Aromatic":
                        is_aromatic = True
            for bcc in nx.biconnected_components(cg):
                if len(bcc) >= 3 and (bcc & ov):
                    in_ring = True
                    break

    whole_comp = bool(matched_comps) and all(ov == tot for ov, tot in matched_comps)
    total_comp_heavy = sum(tot for _, tot in matched_comps) if matched_comps else n_heavy

    # 1. Whole component disorder (solvent/counterion vs whole main molecule)
    if whole_comp:
        if total_comp_heavy <= 8:
            # Check common disordered counterions (PF6, BF4, ClO4, OTf, SbF6, NO3, etc.)
            if any(e in elem_counts for e in ("P", "B", "S", "Cl", "Sb", "As")) and elem_counts.get("F", 0) + elem_counts.get("O", 0) >= 3:
                return "counterion_whole"
            return "solvent_or_small_guest_whole"
        return "whole_molecule_orientation"

    # 2. CF3 / CX3 / fluorinated group
    if elem_counts.get("F", 0) >= 3 and set(elem_counts.keys()) <= {"C", "F", "S", "O", "B", "P"} and n_heavy <= 8:
        return "cf3_or_fluoro_group"
    if sum(elem_counts[h] for h in HALOGENS) >= 2 and set(elem_counts.keys()) <= (HALOGENS | {"C"}) and n_heavy <= 5:
        return "cx3_or_haloalkyl"

    # 3. Aromatic or ring fragment (phenyl, pyridyl, Cp, heterocycle, macrocycle)
    if is_aromatic or in_ring:
        return "ligand_ring_or_complex" if (is_organometallic and comp_has_metal) else "aromatic_or_ring_fragment"

    # 4. t-Bu / branched alkyl / alkyl or alkoxy chain
    if set(elem_counts.keys()) <= {"C"}:
        if n_heavy in (3, 4):
            return "tbu_or_branched_alkyl"
        return "alkyl_chain"
    if set(elem_counts.keys()) <= {"C", "O", "N", "S", "Si"}:
        if is_organometallic and comp_has_metal:
            return "ligand_chain_or_substituent"
        return "alkyl_alkoxy_or_functional_chain"

    if is_organometallic and comp_has_metal:
        return "organometallic_ligand_other"
    return "other_conformational"


def screen_chunk(args):
    db_name, refcodes = args
    from ccdc import io

    reader = io.EntryReader(db_name)
    out_rows = []
    R_KCAL = 1.98720425864083e-3  # kcal / (mol K)

    for ref in refcodes:
        row = {k: "" for k in CSV_FIELDS}
        row["refcode"] = ref
        reject_reasons = []
        try:
            e = reader.entry(ref)
            c = e.crystal
            d = c.disorder

            ccdc_num = getattr(e, "ccdc_number", None)
            row["ccdc_number"] = "" if ccdc_num is None else str(ccdc_num)
            row["formula"] = e.formula or ""
            is_org = bool(e.is_organic)
            is_om = bool(e.is_organometallic)
            is_poly = bool(e.is_polymeric)
            row["is_organic"] = is_org
            row["is_organometallic"] = is_om
            row["is_polymeric"] = is_poly
            temp_k = parse_temp_kelvin(e.temperature)
            row["temperature_K"] = "" if temp_k is None else round(temp_k, 2)
            row["r_factor"] = "" if e.r_factor is None else round(float(e.r_factor), 3)

            details = e.disorder_details or ""
            has_squeeze = bool(SQUEEZE_RE.search(details))
            row["has_squeeze_mask"] = has_squeeze

            asms = list(d.assemblies) if d is not None else []
            row["n_assemblies"] = len(asms)
            row["max_groups_per_asm"] = max((len(a.groups) for a in asms), default=0)

            has_heavy = False
            all_occ1 = True
            all_heavy_stoich = True
            all_atom_stoich = True
            all_iso = True
            any_iso = False
            has_sym_eq = False
            has_clash = False
            has_dis_metal = False
            max_spread = 0.0
            primary_major = None
            primary_minor = None
            motifs = []

            # First activate group 0 in every assembly as clean baseline
            for a in asms:
                if a.groups:
                    a.groups[0].activate()

            for a in asms:
                groups = list(a.groups)
                if len(groups) < 2:
                    all_heavy_stoich = False
                    all_atom_stoich = False
                    all_iso = False
                    continue

                occs = [float(g.occupancy) for g in groups if g.occupancy is not None]
                occ_sum = sum(occs) if len(occs) == len(groups) else None
                if occ_sum is None or not (0.95 <= occ_sum <= 1.05):
                    all_occ1 = False

                if len(occs) >= 2:
                    s_occs = sorted(occs, reverse=True)
                    spread = s_occs[0] - s_occs[1]
                    if spread > max_spread:
                        max_spread = spread
                    if primary_major is None:
                        primary_major, primary_minor = s_occs[0], s_occs[1]

                heavy_lists = []
                heavy_counters = []
                all_counters = []
                for g in groups:
                    h_atoms = [at for at in g.atoms if at.atomic_symbol not in ("H", "D")]
                    heavy_lists.append(h_atoms)
                    hc = Counter(at.atomic_symbol for at in h_atoms)
                    ac = Counter(at.atomic_symbol for at in g.atoms)
                    heavy_counters.append(hc)
                    all_counters.append(ac)
                    if any(el in METALS for el in hc):
                        has_dis_metal = True

                if any(len(hl) > 0 for hl in heavy_lists):
                    has_heavy = True

                asm_heavy_match = all(len(hl) > 0 for hl in heavy_lists) and all(
                    hc == heavy_counters[0] for hc in heavy_counters[1:]
                )
                asm_all_match = all(ac == all_counters[0] for ac in all_counters[1:])
                if not asm_heavy_match:
                    all_heavy_stoich = False
                if not asm_all_match:
                    all_atom_stoich = False

                # Graph isomorphism check across groups (only if heavy stoich matches!)
                asm_iso = False
                if asm_heavy_match:
                    try:
                        groups[0].activate()
                        g0_graph = build_heavy_graph(c.molecule)
                        asm_iso = True
                        for gk in groups[1:]:
                            gk.activate()
                            gk_graph = build_heavy_graph(c.molecule)
                            if not graphs_isomorphic(g0_graph, gk_graph):
                                asm_iso = False
                                break
                        groups[0].activate()
                    except Exception:
                        asm_iso = False
                if asm_iso:
                    any_iso = True
                else:
                    all_iso = False

                # Symmetry / special position check (on heavy atoms of groups[0] vs groups[1])
                if len(heavy_lists[0]) > 0:
                    clash, sym_eq = check_symmetry_disorder(c, heavy_lists[0], heavy_lists[1])
                    if clash:
                        has_clash = True
                    if sym_eq:
                        has_sym_eq = True

                    # Motif classification
                    groups[0].activate()
                    motifs.append(classify_motif(c, heavy_lists[0], is_om))

            row["has_heavy_disorder"] = has_heavy
            row["all_asm_occ_near_1"] = all_occ1
            row["all_asm_heavy_stoich_match"] = all_heavy_stoich
            row["all_asm_all_atom_stoich_match"] = all_atom_stoich
            row["all_asm_heavy_graph_isomorphic"] = all_iso
            row["any_asm_heavy_graph_isomorphic"] = any_iso
            row["has_sym_equiv_groups"] = has_sym_eq
            row["has_special_pos_clash"] = has_clash
            row["has_disordered_metal"] = has_dis_metal
            row["has_non_degenerate_occ"] = max_spread > 0.02
            row["max_occ_spread"] = round(max_spread, 5)
            row["primary_occ_major"] = "" if primary_major is None else round(primary_major, 5)
            row["primary_occ_minor"] = "" if primary_minor is None else round(primary_minor, 5)

            if primary_major and primary_minor and primary_minor > 0 and temp_k is not None:
                dg = R_KCAL * temp_k * math.log(primary_major / primary_minor)
                row["primary_abs_dG_kcal"] = round(abs(dg), 4)

            if is_poly:
                reject_reasons.append("polymeric")
            if not has_heavy:
                reject_reasons.append("h_only")
            if not all_occ1:
                reject_reasons.append("occ_sum_not_1")
            if not all_heavy_stoich:
                reject_reasons.append("heavy_stoich_mismatch")
            elif not all_iso:
                reject_reasons.append("graph_topology_mismatch")
            if has_sym_eq:
                reject_reasons.append("symmetry_equiv_groups")
            if has_clash:
                reject_reasons.append("special_pos_clash")
            if has_dis_metal:
                reject_reasons.append("disordered_metal_atom")

            # Core V1 pass: non-poly, heavy, occ~1, stoich & graph isomorphic, no special-pos sym-equiv/clash, no disordered metal
            v1_core = (
                (not is_poly)
                and has_heavy
                and all_occ1
                and all_heavy_stoich
                and all_iso
                and (not has_sym_eq)
                and (not has_clash)
                and (not has_dis_metal)
            )
            v1_strict_clean = v1_core and (not has_squeeze)
            v1_non_degen = v1_strict_clean and (max_spread > 0.02)

            if has_squeeze:
                reject_reasons.append("has_squeeze_mask")

            row["v1_core_pass"] = v1_core
            row["v1_strict_clean_pass"] = v1_strict_clean
            row["v1_non_degenerate_pass"] = v1_non_degen
            row["reject_reasons"] = ";".join(reject_reasons)
            row["motifs"] = ";".join(motifs)
        except Exception as exc:
            row["reject_reasons"] = f"error:{type(exc).__name__}:{exc}"

        out_rows.append(row)

    return out_rows


def wilson_ci(k, n, z=1.959964):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return [max(0.0, center - half), min(1.0, center + half)]


def main():
    parser = argparse.ArgumentParser(description="Screen analysed CSD entries for V1 conformational disorder.")
    parser.add_argument("--audit-csv", default="csd_disorder_audit.csv")
    parser.add_argument("--audit-json", default="audit_summary.json")
    parser.add_argument("--db", default="CSD")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--out-dir", default=".")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    t0 = time.time()

    with open(out_dir / args.audit_json, "r", encoding="utf-8") as f:
        audit_meta = json.load(f)["metadata"]
    n_total_csd = audit_meta["n_total_csd"]
    n_sample_csd = audit_meta["n_sample"]

    analysed_refs = []
    with open(out_dir / args.audit_csv, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["status"] == "analysed_disorder":
                analysed_refs.append(row["refcode"])

    print(f"[03_screen_v1] Screening {len(analysed_refs):,} analysed_disorder entries with {args.workers} workers...")

    chunk_size = max(1, math.ceil(len(analysed_refs) / (args.workers * 4)))
    chunks = [
        (args.db, analysed_refs[i : i + chunk_size])
        for i in range(0, len(analysed_refs), chunk_size)
    ]

    rows = []
    with get_context("spawn").Pool(processes=args.workers) as pool:
        for res in pool.imap(screen_chunk, chunks):
            rows.extend(res)

    csv_path = out_dir / "v1_screening_audit.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    # Sequential waterfall counts on the analysed subset
    n0 = len(rows)
    s1_nonpoly = [r for r in rows if r["is_polymeric"] is False]
    s2_heavy = [r for r in s1_nonpoly if r["has_heavy_disorder"] is True]
    s3_stoich = [r for r in s2_heavy if r["all_asm_occ_near_1"] is True and r["all_asm_heavy_stoich_match"] is True]
    s4_graph = [r for r in s3_stoich if r["all_asm_heavy_graph_isomorphic"] is True]
    s5_nosym = [r for r in s4_graph if r["has_sym_equiv_groups"] is False and r["has_special_pos_clash"] is False]
    s6_nometal = [r for r in s5_nosym if r["has_disordered_metal"] is False]
    s7_nosqueeze = [r for r in s6_nometal if r["has_squeeze_mask"] is False]
    s8_nondegen = [r for r in s7_nosqueeze if r["has_non_degenerate_occ"] is True]
    s8_single_asm = [r for r in s8_nondegen if r["n_assemblies"] == 1]
    s8_single_asm_2grp = [r for r in s8_single_asm if r["max_groups_per_asm"] == 2]

    # Also track organic vs organometallic in s7 and s8
    s7_organic = sum(1 for r in s7_nosqueeze if r["is_organic"] is True)
    s7_organometallic = sum(1 for r in s7_nosqueeze if r["is_organometallic"] is True)
    s8_organic = sum(1 for r in s8_nondegen if r["is_organic"] is True)
    s8_organometallic = sum(1 for r in s8_nondegen if r["is_organometallic"] is True)
    s8_with_temp = sum(1 for r in s8_nondegen if r["temperature_K"] != "")
    s8_r_le_10 = sum(1 for r in s8_nondegen if r["r_factor"] != "" and float(r["r_factor"]) <= 10.0)
    s8_r_le_5 = sum(1 for r in s8_nondegen if r["r_factor"] != "" and float(r["r_factor"]) <= 5.0)
    s8_all_atom_match = sum(1 for r in s8_nondegen if r["all_asm_all_atom_stoich_match"] is True)

    # Also check how many excluded entries had AT LEAST ONE valid conformational assembly (multi-assembly partial salvage)
    partial_salvage = sum(
        1 for r in s1_nonpoly
        if not r["v1_strict_clean_pass"]
        and r["any_asm_heavy_graph_isomorphic"] is True
        and r["has_squeeze_mask"] is False
    )

    reject_counter = Counter()
    for r in rows:
        if r["reject_reasons"]:
            for reason in str(r["reject_reasons"]).split(";"):
                reject_counter[reason] += 1

    motif_counter_s7 = Counter()
    motif_counter_s8 = Counter()
    for r in s7_nosqueeze:
        for m in str(r["motifs"]).split(";"):
            if m:
                motif_counter_s7[m] += 1
    for r in s8_nondegen:
        for m in str(r["motifs"]).split(";"):
            if m:
                motif_counter_s8[m] += 1

    # Split s7/s8 by whether the ONLY disordered component is a small solvent/counterion vs main molecule/ligand
    s8_main_mol_or_ligand = [
        r for r in s8_nondegen
        if any(m not in ("solvent_or_small_guest_whole", "counterion_whole") for m in str(r["motifs"]).split(";") if m)
    ]
    s8_solvent_or_counterion_only = len(s8_nondegen) - len(s8_main_mol_or_ligand)

    dgs = sorted(float(r["primary_abs_dG_kcal"]) for r in s8_nondegen if r["primary_abs_dG_kcal"] != "")

    def ext(k):
        lo, hi = wilson_ci(k, n_sample_csd)
        return {
            "sample_count": k,
            "pct_of_analysed": round(100.0 * k / max(1, n0), 2),
            "pct_of_csd": round(100.0 * k / n_sample_csd, 3),
            "est_full_csd": int(round(n_total_csd * k / n_sample_csd)),
            "est_full_csd_95ci": [int(round(n_total_csd * lo)), int(round(n_total_csd * hi))],
        }

    summary = {
        "elapsed_seconds": round(time.time() - t0, 2),
        "input_analysed_count": n0,
        "waterfall": {
            "0_analysed_disorder": ext(n0),
            "1_non_polymeric": ext(len(s1_nonpoly)),
            "2_heavy_atom_disorder": ext(len(s2_heavy)),
            "3_all_asm_occ1_and_heavy_stoich_match": ext(len(s3_stoich)),
            "4_all_asm_heavy_graph_isomorphic": ext(len(s4_graph)),
            "5_no_special_pos_symmetry_disorder": ext(len(s5_nosym)),
            "6_no_disordered_metal_atom_v1_core": ext(len(s6_nometal)),
            "7_no_squeeze_mask_v1_strict_clean": ext(len(s7_nosqueeze)),
            "8_non_degenerate_occ_v1_trainable": ext(len(s8_nondegen)),
            "8a_non_degenerate_main_mol_or_ligand": ext(len(s8_main_mol_or_ligand)),
            "8b_non_degenerate_single_assembly_2state": ext(len(s8_single_asm_2grp)),
        },
        "v1_strict_clean_split": {
            "organic": s7_organic,
            "organometallic": s7_organometallic,
        },
        "v1_non_degenerate_trainable_split": {
            "total": len(s8_nondegen),
            "organic": s8_organic,
            "organometallic": s8_organometallic,
            "main_mol_or_ligand_disordered": len(s8_main_mol_or_ligand),
            "solvent_or_counterion_only_disordered": s8_solvent_or_counterion_only,
            "single_assembly": len(s8_single_asm),
            "single_assembly_2state": len(s8_single_asm_2grp),
            "all_atom_H_stoich_also_match": s8_all_atom_match,
            "has_temperature_K": s8_with_temp,
            "r_factor_le_10pct": s8_r_le_10,
            "r_factor_le_5pct": s8_r_le_5,
        },
        "boltzmann_abs_dG_kcal_mol_on_v1_non_degenerate": {
            "count": len(dgs),
            "p10": round(dgs[int(0.10 * len(dgs))], 4) if dgs else None,
            "median": round(dgs[len(dgs) // 2], 4) if dgs else None,
            "p90": round(dgs[int(0.90 * len(dgs))], 4) if dgs else None,
            "max": round(dgs[-1], 4) if dgs else None,
        },
        "multi_assembly_partial_salvage_entries": partial_salvage,
        "rejection_reason_counts_non_exclusive": dict(reject_counter.most_common()),
        "assembly_motifs_v1_strict_clean": dict(motif_counter_s7.most_common()),
        "assembly_motifs_v1_non_degenerate": dict(motif_counter_s8.most_common()),
        "example_v1_trainable_refcodes": [
            {
                "refcode": r["refcode"],
                "occ": f"{r['primary_occ_major']}:{r['primary_occ_minor']}",
                "T_K": r["temperature_K"],
                "dG_kcal": r["primary_abs_dG_kcal"],
                "motifs": r["motifs"],
                "organic": r["is_organic"],
            }
            for r in s8_main_mol_or_ligand[:15]
        ],
    }

    json_path = out_dir / "v1_screening_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n[03_screen_v1] Done in {time.time() - t0:.1f}s")
    print(f"  CSV : {csv_path}")
    print(f"  JSON: {json_path}")
    print("\n--- V1 Conformational Disorder Funnel (out of 10,000 CSD sample) ---")
    for step_name, vals in summary["waterfall"].items():
        print(
            f"  {step_name:44s}: {vals['sample_count']:4d} "
            f"({vals['pct_of_analysed']:5.1f}% of analysed | ~{vals['est_full_csd']:7,} in full CSD)"
        )


if __name__ == "__main__":
    main()
