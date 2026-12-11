#!/usr/bin/env python3
"""
Stage 2: Full-CSD V1 Conformational Disorder Screening & Conformer-Pair Export
(05_export_v1_conformers.py)

Reads `csd_full_index/csd_analysed_index.parquet` and processes all non-polymeric,
non-SQUEEZE/MASK analysed disorder crystals across 32 parallel workers (64 resumable shards).

For each valid V1 conformational disorder assembly `(refcode, assembly_id)`:
  - Pins all other assemblies in the crystal to their major-occupancy conformer.
  - Verifies:
      1. K >= 2 groups with occ_sum in [0.95, 1.05]
      2. Heavy-atom disorder (no H-only, no disordered metal atom)
      3. Exact heavy-atom stoichiometry invariance across all K groups
      4. No symmetry-equivalent special-position disorder or symmetry self-clash
      5. Exact shared heavy-atom bonding-graph topology across all K conformers via
         3-tier symmetric-union graph alignment (anchor_pinned -> local_flip_r2 ->
         local_flip_r4 -> component_iso), verifying 100% element & edge preservation
      6. Geometric sanity: zero NaN/Inf, max heavy displacement >= 0.05 A,
         all shared heavy-heavy covalent bond lengths in [0.60, 4.20] A across all K states
  - Exports:
      - Sharded CSR-packed `.npz` archives (`dataset_v1/shards/v1_shard_XXX.npz`) containing:
          * Aligned shared heavy-atom graph + multi-conformer fractional & Cartesian coords [K, Nh, 3]
          * All-atom (incl. H) conformer coordinates & atomic numbers for every state k
          * Asymmetric-unit (incl. H) fractional coordinates + exact spacegroup symops + cell matrix
            for lossless P1 periodic crystal reconstruction
      - Master assembly index (`dataset_v1/v1_assemblies_raw.parquet`)
      - Full screening statistics (`dataset_v1/v1_export_summary.json`)
"""

import argparse
import json
import math
import signal
import time
from collections import Counter, deque
from multiprocessing import get_context
from pathlib import Path

import gemmi
import networkx as nx
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


class _AlignTimeout(Exception):
    pass


def _alarm_handler(signum, frame):
    raise _AlignTimeout("graph alignment timed out")

R_KCAL = 1.98720425864083e-3  # kcal / (mol * K)

METALS = {
    "Li", "Be", "Na", "Mg", "Al", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe",
    "Co", "Ni", "Cu", "Zn", "Ga", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru",
    "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm",
    "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W",
    "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "Fr", "Ra", "Ac",
    "Th", "Pa", "U", "Np", "Pu", "Am", "Cm",
}

HALOGENS = {"F", "Cl", "Br", "I"}

BOND_TYPE_MAP = {
    "Single": 1,
    "Double": 2,
    "Triple": 3,
    "Aromatic": 4,
    "Delocalised": 5,
    "Pi": 6,
    "Quadruple": 7,
}

ASSEMBLY_INDEX_SCHEMA = pa.schema(
    [
        ("sample_id", pa.string()),
        ("shard_id", pa.int16()),
        ("idx_in_shard", pa.int32()),
        ("csd_index", pa.int32()),
        ("refcode", pa.string()),
        ("refcode_family", pa.string()),
        ("assembly_id", pa.int16()),
        ("entry_n_assemblies", pa.int16()),
        ("entry_all_assemblies_v1", pa.bool_()),
        ("ccdc_number", pa.string()),
        ("formula", pa.string()),
        ("doi", pa.string()),
        ("is_organic", pa.bool_()),
        ("is_organometallic", pa.bool_()),
        ("temperature_K", pa.float32()),
        ("r_factor", pa.float32()),
        ("spacegroup", pa.string()),
        ("spacegroup_number", pa.int16()),
        ("z_value", pa.float32()),
        ("z_prime", pa.float32()),
        ("cell_volume", pa.float32()),
        ("n_conformers", pa.int16()),
        ("occ_major", pa.float32()),
        ("occ_minor", pa.float32()),
        ("occ_sum", pa.float32()),
        ("occ_spread", pa.float32()),
        ("is_non_degenerate_occ", pa.bool_()),
        ("delta_G_kcal", pa.float32()),
        ("n_heavy_total", pa.int32()),
        ("n_heavy_disordered", pa.int16()),
        ("n_heavy_moved", pa.int16()),
        ("n_all_atoms_major", pa.int32()),
        ("all_atom_same_count", pa.bool_()),
        ("n_asu_atoms_major", pa.int32()),
        ("n_symops", pa.int16()),
        ("dis_rmsd_heavy_A", pa.float32()),
        ("dis_max_disp_heavy_A", pa.float32()),
        ("min_heavy_bond_A", pa.float32()),
        ("max_heavy_bond_A", pa.float32()),
        ("alignment_mode", pa.string()),
        ("motif", pa.string()),
        ("is_solvent_or_counterion_only", pa.bool_()),
        ("disordered_heavy_formula", pa.string()),
        ("canonical_graph_hash", pa.string()),
    ]
)


def bfs_hops(G, sources, max_hops=4):
    dist = {s: 0 for s in sources}
    q = deque(sources)
    while q:
        u = q.popleft()
        if dist[u] >= max_hops:
            continue
        for v in G.neighbors(u):
            if v not in dist:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


def parse_cell_and_ops(crystal):
    a, b, c_len = crystal.cell_lengths
    al, be, ga = crystal.cell_angles
    cell = gemmi.UnitCell(a, b, c_len, al, be, ga)
    orth = np.array(cell.orth.mat.tolist(), dtype=np.float64)
    ops = [gemmi.parse_triplet(op_str) for op_str in crystal.symmetry_operators]
    rots = []
    trans = []
    for op in ops:
        rf = np.array(op.rot, dtype=np.float64) / float(op.DEN)
        ri = np.round(rf).astype(np.int8)
        tf = (np.array(op.tran, dtype=np.float64) / float(op.DEN)).astype(np.float32)
        rots.append(ri)
        trans.append(tf)
    rot_arr = np.stack(rots, axis=0) if rots else np.zeros((0, 3, 3), dtype=np.int8)
    tran_arr = np.stack(trans, axis=0) if trans else np.zeros((0, 3), dtype=np.float32)
    return (
        np.array([a, b, c_len], dtype=np.float32),
        np.array([al, be, ga], dtype=np.float32),
        orth,
        ops,
        rot_arr,
        tran_arr,
    )


def check_symmetry_disorder(orth, ops, g0_atoms, g1_atoms):
    f0_list = [
        (at.atomic_symbol, [at.fractional_coordinates.x, at.fractional_coordinates.y, at.fractional_coordinates.z])
        for at in g0_atoms
        if at.fractional_coordinates is not None
    ]
    f1_list = [
        (at.atomic_symbol, [at.fractional_coordinates.x, at.fractional_coordinates.y, at.fractional_coordinates.z])
        for at in g1_atoms
        if at.fractional_coordinates is not None
    ]
    if not f0_list:
        return False, False

    el0 = np.array([x[0] for x in f0_list])
    f0 = np.array([x[1] for x in f0_list], dtype=np.float64)
    el1 = np.array([x[0] for x in f1_list]) if f1_list else np.array([])
    f1 = np.array([x[1] for x in f1_list], dtype=np.float64) if f1_list else np.zeros((0, 3))

    same_el_00 = el0[:, None] == el0[None, :]
    can_match_g1 = len(f0) == len(f1) and len(f1) > 0 and Counter(el0.tolist()) == Counter(el1.tolist())
    same_el_01 = (el0[:, None] == el1[None, :]) if can_match_g1 else None

    min_self_clash = 999.0
    sym_equiv = False
    id_op = gemmi.Op()

    for op in ops:
        if op == id_op:
            continue
        rot = np.array(op.rot, dtype=np.float64) / float(op.DEN)
        tran = np.array(op.tran, dtype=np.float64) / float(op.DEN)
        sf0 = f0 @ rot.T + tran

        df00 = sf0[:, None, :] - f0[None, :, :]
        df00 -= np.round(df00)
        d00 = np.linalg.norm(df00 @ orth.T, axis=-1)

        d00_same = np.where(same_el_00, d00, 999.0)
        if np.max(np.min(d00_same, axis=1)) <= 0.15:
            continue

        if can_match_g1 and not sym_equiv:
            df01 = sf0[:, None, :] - f1[None, :, :]
            df01 -= np.round(df01)
            d01 = np.linalg.norm(df01 @ orth.T, axis=-1)
            d01_same = np.where(same_el_01, d01, 999.0)
            if np.max(np.min(d01_same, axis=1)) <= 0.25:
                sym_equiv = True

        if min_self_clash >= 1.15:
            masked = np.where(d00 > 0.01, d00, 999.0)
            mval = float(np.min(masked))
            if mval < min_self_clash:
                min_self_clash = mval

        if sym_equiv and min_self_clash < 1.15:
            break

    return (min_self_clash < 1.15), sym_equiv


def build_heavy_graph(mol, dis_label_set):
    G = nx.Graph()
    heavy = [a for a in mol.atoms if a.atomic_symbol not in ("H", "D")]
    idx2n = {}
    for i, a in enumerate(heavy):
        z = int(getattr(a, "atomic_number", 0) or 0)
        if z <= 0 or a.coordinates is None or a.fractional_coordinates is None:
            return None
        fc = a.fractional_coordinates
        cc = a.coordinates
        f_arr = np.array([fc.x, fc.y, fc.z], dtype=np.float64)
        c_arr = np.array([cc.x, cc.y, cc.z], dtype=np.float64)
        if not (np.all(np.isfinite(f_arr)) and np.all(np.isfinite(c_arr))):
            return None
        idx2n[a.index] = i
        G.add_node(
            i,
            z=z,
            elem=a.atomic_symbol,
            label=a.label,
            is_dis=(a.label in dis_label_set),
            frac=f_arr,
            cart=c_arr,
        )
    for b in mol.bonds:
        u = idx2n.get(b.atoms[0].index)
        v = idx2n.get(b.atoms[1].index)
        if u is not None and v is not None and u != v:
            bt = BOND_TYPE_MAP.get(str(b.bond_type), 1)
            G.add_edge(u, v, btype=bt)
    return G


def extract_all_atoms(mol, dis_all_label_set):
    zs, fracs, carts, is_dis = [], [], [], []
    for a in mol.atoms:
        z = int(getattr(a, "atomic_number", 0) or 0)
        if z <= 0 or a.coordinates is None or a.fractional_coordinates is None:
            continue
        fc, cc = a.fractional_coordinates, a.coordinates
        if not (math.isfinite(fc.x) and math.isfinite(fc.y) and math.isfinite(fc.z)
                and math.isfinite(cc.x) and math.isfinite(cc.y) and math.isfinite(cc.z)):
            continue
        zs.append(z)
        fracs.append((fc.x, fc.y, fc.z))
        carts.append((cc.x, cc.y, cc.z))
        is_dis.append(a.label in dis_all_label_set)
    if not zs:
        return (
            np.zeros((0,), dtype=np.uint8),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0,), dtype=np.bool_),
        )
    return (
        np.array(zs, dtype=np.uint8),
        np.array(fracs, dtype=np.float32),
        np.array(carts, dtype=np.float32),
        np.array(is_dis, dtype=np.bool_),
    )


def extract_asu_atoms(asu_mol, dis_all_label_set):
    zs, fracs, is_dis = [], [], []
    for a in asu_mol.atoms:
        z = int(getattr(a, "atomic_number", 0) or 0)
        if z <= 0 or a.fractional_coordinates is None:
            continue
        fc = a.fractional_coordinates
        if not (math.isfinite(fc.x) and math.isfinite(fc.y) and math.isfinite(fc.z)):
            continue
        zs.append(z)
        fracs.append((fc.x, fc.y, fc.z))
        is_dis.append(a.label in dis_all_label_set)
    if not zs:
        return (
            np.zeros((0,), dtype=np.uint8),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0,), dtype=np.bool_),
        )
    return (
        np.array(zs, dtype=np.uint8),
        np.array(fracs, dtype=np.float32),
        np.array(is_dis, dtype=np.bool_),
    )


def match_ordered_component(G0, Gk, c0, ck, orth):
    """Match an ordered-only connected component by unique labels or periodic coordinate proximity."""
    lbls0 = [G0.nodes[n]["label"] for n in c0]
    lblsk = [Gk.nodes[n]["label"] for n in ck]
    if len(set(lbls0)) == len(lbls0) and set(lbls0) == set(lblsk):
        lbl_to_k = {Gk.nodes[n]["label"]: n for n in ck}
        return {n: lbl_to_k[G0.nodes[n]["label"]] for n in c0}

    # Coordinate-proximity fallback for duplicate-label components
    c0_list = list(c0)
    ck_list = list(ck)
    f0 = np.array([G0.nodes[n]["frac"] for n in c0_list])
    fk = np.array([Gk.nodes[n]["frac"] for n in ck_list])
    df = f0[:, None, :] - fk[None, :, :]
    df -= np.round(df)
    dists = np.linalg.norm(df @ orth.T, axis=-1)
    mp = {}
    used = set()
    for i, n0 in enumerate(c0_list):
        el0 = G0.nodes[n0]["elem"]
        best_j = -1
        best_d = 0.08
        for j, nk in enumerate(ck_list):
            if j not in used and Gk.nodes[nk]["elem"] == el0 and dists[i, j] < best_d:
                best_d = dists[i, j]
                best_j = j
        if best_j < 0:
            return None
        used.add(best_j)
        mp[n0] = ck_list[best_j]
    return mp


def align_two_graphs(G0, Gk, orth, max_iso=64):
    """
    3-tier symmetric-union graph alignment verifying exact shared heavy-atom topology:
      1) anchor_pinned: all ordered atoms pinned by unique label
      2) local_flip_r2 / local_flip_r4: symmetric union of ordered atoms within <=2 or <=4 hops
         of disordered atoms relaxed (handles 180-deg aromatic/thiophene/phenyl flips cleanly)
      3) component_iso: full disordered component relaxed (guarded to <=56 free nodes)
    """
    if G0.number_of_nodes() != Gk.number_of_nodes() or G0.number_of_edges() != Gk.number_of_edges():
        return None, "size_mismatch"

    sig0 = sorted((d["elem"], G0.degree(n)) for n, d in G0.nodes(data=True))
    sigk = sorted((d["elem"], Gk.degree(n)) for n, d in Gk.nodes(data=True))
    if sig0 != sigk:
        return None, "degree_elem_mismatch"

    if nx.weisfeiler_lehman_graph_hash(G0, node_attr="elem", iterations=4) != nx.weisfeiler_lehman_graph_hash(
        Gk, node_attr="elem", iterations=4
    ):
        return None, "wl_hash_mismatch"

    g0_comps = list(nx.connected_components(G0))
    gk_comps = list(nx.connected_components(Gk))
    if len(g0_comps) != len(gk_comps):
        return None, "comp_count_mismatch"

    mapping = {}
    gk_ord_comps = []
    gk_dis_comps = []
    for ck in gk_comps:
        if any(Gk.nodes[n]["is_dis"] for n in ck):
            gk_dis_comps.append(ck)
        else:
            gk_ord_comps.append(ck)

    g0_ord_comps = []
    g0_dis_comps = []
    for c0 in g0_comps:
        if any(G0.nodes[n]["is_dis"] for n in c0):
            g0_dis_comps.append(c0)
        else:
            g0_ord_comps.append(c0)

    if len(g0_ord_comps) != len(gk_ord_comps) or len(g0_dis_comps) != len(gk_dis_comps):
        return None, "dis_comp_split_mismatch"

    # Match ordered-only components
    used_ord_k = [False] * len(gk_ord_comps)
    # Fast index by frozenset of labels when unique
    ord_by_lbls = {}
    for j, ck in enumerate(gk_ord_comps):
        key = frozenset(Gk.nodes[n]["label"] for n in ck)
        ord_by_lbls.setdefault(key, []).append(j)

    for c0 in g0_ord_comps:
        key = frozenset(G0.nodes[n]["label"] for n in c0)
        matched_ord = False
        candidates = ord_by_lbls.get(key, []) + [j for j in range(len(gk_ord_comps)) if len(gk_ord_comps[j]) == len(c0)]
        seen_c = set()
        for j in candidates:
            if j in seen_c or used_ord_k[j]:
                continue
            seen_c.add(j)
            sub_mp = match_ordered_component(G0, Gk, c0, gk_ord_comps[j], orth)
            if sub_mp is not None:
                used_ord_k[j] = True
                mapping.update(sub_mp)
                matched_ord = True
                break
        if not matched_ord:
            return None, "ord_comp_mismatch"

    # Match disordered components with 3-tier symmetric-union alignment
    used_dis_k = [False] * len(gk_dis_comps)
    mode_used = "anchor_pinned"

    for c0 in g0_dis_comps:
        sg0 = G0.subgraph(c0)
        c0_dis = [n for n in c0 if G0.nodes[n]["is_dis"]]
        c0_ord = [n for n in c0 if not G0.nodes[n]["is_dis"]]
        c0_ord_unique = len({G0.nodes[n]["label"] for n in c0_ord}) == len(c0_ord)
        hop0 = bfs_hops(sg0, c0_dis, max_hops=4)

        matched = False
        tiers = [("anchor_pinned", 0), ("local_flip_r2", 2), ("local_flip_r4", 4), ("component_iso", 999)]
        for mode, radius in tiers:
            if not c0_ord_unique and mode != "component_iso":
                continue
            best_map, best_rmsd, best_j = None, 1e9, -1
            for j, ck in enumerate(gk_dis_comps):
                if used_dis_k[j] or len(ck) != len(c0):
                    continue
                sgk = Gk.subgraph(ck)
                if sgk.number_of_edges() != sg0.number_of_edges():
                    continue
                ck_dis = [n for n in ck if Gk.nodes[n]["is_dis"]]
                ck_ord = [n for n in ck if not Gk.nodes[n]["is_dis"]]
                if mode != "component_iso" and len({Gk.nodes[n]["label"] for n in ck_ord}) != len(ck_ord):
                    continue

                if mode == "component_iso":
                    if len(c0) > 64 or sg0.number_of_edges() > 100:
                        continue
                    t0 = {n: f"F:{G0.nodes[n]['elem']}" for n in c0}
                    tk = {n: f"F:{Gk.nodes[n]['elem']}" for n in ck}
                else:
                    hopk = bfs_hops(sgk, ck_dis, max_hops=radius) if radius > 0 else {}
                    if radius == 0:
                        free_ord_lbls = set()
                    else:
                        free_ord_lbls = (
                            {G0.nodes[n]["label"] for n in c0_ord if hop0.get(n, 999) <= radius}
                            | {Gk.nodes[n]["label"] for n in ck_ord if hopk.get(n, 999) <= radius}
                        )
                    t0 = {
                        n: (
                            f"F:{G0.nodes[n]['elem']}"
                            if (G0.nodes[n]["is_dis"] or G0.nodes[n]["label"] in free_ord_lbls)
                            else f"O:{G0.nodes[n]['label']}"
                        )
                        for n in c0
                    }
                    tk = {
                        n: (
                            f"F:{Gk.nodes[n]['elem']}"
                            if (Gk.nodes[n]["is_dis"] or Gk.nodes[n]["label"] in free_ord_lbls)
                            else f"O:{Gk.nodes[n]['label']}"
                        )
                        for n in ck
                    }

                if sorted(t0.values()) != sorted(tk.values()):
                    continue

                free_c0 = [n for n in c0 if t0[n].startswith("F:")]
                if len(free_c0) > 64:
                    continue

                # Copy tiny attributes onto local dicts via set_node_attributes on subgraph view
                nx.set_node_attributes(sg0, t0, "_mtag")
                nx.set_node_attributes(sgk, tk, "_mtag")

                if not nx.vf2pp_is_isomorphic(sg0, sgk, node_label="_mtag"):
                    continue

                # Enumerate up to max_iso automorphisms to select minimum periodic RMSD bijection
                nm = nx.algorithms.isomorphism.categorical_node_match("_mtag", "")
                gm = nx.algorithms.isomorphism.GraphMatcher(sg0, sgk, node_match=nm)
                for cnt, iso in enumerate(gm.isomorphisms_iter()):
                    df = np.array([G0.nodes[n]["frac"] - Gk.nodes[iso[n]]["frac"] for n in free_c0])
                    df -= np.round(df)
                    d = np.linalg.norm(df @ orth.T, axis=-1)
                    rmsd = float(np.sqrt(np.mean(d * d)))
                    if rmsd < best_rmsd:
                        best_rmsd = rmsd
                        best_map = iso
                        best_j = j
                    if cnt >= max_iso - 1:
                        break
                if best_map is not None:
                    break

            if best_map is not None:
                used_dis_k[best_j] = True
                mapping.update(best_map)
                if mode != "anchor_pinned":
                    mode_used = mode
                matched = True
                break

        if not matched:
            return None, "no_iso_found"

    # Strict verification of 100% element and edge preservation across entire graph
    if len(mapping) != G0.number_of_nodes():
        return None, "incomplete_mapping"
    for n in G0.nodes:
        if G0.nodes[n]["z"] != Gk.nodes[mapping[n]]["z"]:
            return None, "elem_mismatch"
    for u, v in G0.edges():
        if not Gk.has_edge(mapping[u], mapping[v]):
            return None, "edge_mismatch"
    return mapping, mode_used


def classify_motif(G0, dis_nodes, is_organometallic, alignment_mode):
    elem_counts = Counter(G0.nodes[n]["elem"] for n in dis_nodes)
    n_dis = len(dis_nodes)
    dis_set = set(dis_nodes)

    matched_comps = []
    in_ring = False
    has_arom_bond = False
    attached_to_ring = False
    comp_has_metal = False

    for comp in nx.connected_components(G0):
        ov = comp & dis_set
        if not ov:
            continue
        matched_comps.append((len(ov), len(comp)))
        if any(G0.nodes[n]["elem"] in METALS for n in comp):
            comp_has_metal = True
        sg = G0.subgraph(comp)
        # Check ring membership via O(V+E) biconnected components
        ring_nodes = set()
        for bcc in nx.biconnected_components(sg):
            if len(bcc) >= 3:
                ring_nodes.update(bcc)
        if ov & ring_nodes:
            in_ring = True
        for n in ov:
            for nb in sg.neighbors(n):
                if nb in ring_nodes:
                    attached_to_ring = True
                if sg[n][nb].get("btype") == 4:
                    has_arom_bond = True

    whole_comp = bool(matched_comps) and all(ov == tot for ov, tot in matched_comps)
    total_comp_heavy = sum(tot for _, tot in matched_comps) if matched_comps else n_dis

    if whole_comp:
        if total_comp_heavy <= 8:
            if any(e in elem_counts for e in ("P", "B", "S", "Cl", "Sb", "As")) and (
                elem_counts.get("F", 0) + elem_counts.get("O", 0) >= 3
            ):
                return "counterion_whole"
            return "solvent_or_small_guest_whole"
        return "whole_molecule_orientation"

    if alignment_mode.startswith("local_flip") and (in_ring or attached_to_ring):
        return "ligand_ring_or_complex" if (is_organometallic and comp_has_metal) else "aromatic_or_ring_fragment"

    if elem_counts.get("F", 0) >= 3 and set(elem_counts.keys()) <= {"C", "F", "S", "O", "B", "P"} and n_dis <= 8:
        return "cf3_or_fluoro_group"
    if sum(elem_counts[h] for h in HALOGENS) >= 2 and set(elem_counts.keys()) <= (HALOGENS | {"C"}) and n_dis <= 5:
        return "cx3_or_haloalkyl"

    if has_arom_bond or in_ring:
        return "ligand_ring_or_complex" if (is_organometallic and comp_has_metal) else "aromatic_or_ring_fragment"

    if set(elem_counts.keys()) <= {"C"}:
        if n_dis in (3, 4):
            return "tbu_or_branched_alkyl"
        return "alkyl_chain"
    if set(elem_counts.keys()) <= {"C", "O", "N", "S", "Si"}:
        if is_organometallic and comp_has_metal:
            return "ligand_chain_or_substituent"
        return "alkyl_alkoxy_or_functional_chain"

    if is_organometallic and comp_has_metal:
        return "organometallic_ligand_other"
    return "other_conformational"


def format_formula(counter):
    order = ["C", "H"] + sorted(k for k in counter if k not in ("C", "H"))
    parts = []
    for el in order:
        cnt = counter.get(el, 0)
        if cnt > 0:
            parts.append(f"{el}{cnt}" if cnt > 1 else el)
    return "".join(parts)


def process_shard(args):
    shard_id, entry_records, db_name, shards_dir = args
    shards_dir = Path(shards_dir)
    npz_path = shards_dir / f"v1_shard_{shard_id:03d}.npz"
    pq_path = shards_dir / f"v1_index_shard_{shard_id:03d}.parquet"
    stat_path = shards_dir / f"v1_stats_shard_{shard_id:03d}.json"

    if npz_path.exists() and pq_path.exists() and stat_path.exists():
        with open(stat_path, "r", encoding="utf-8") as f:
            return shard_id, json.load(f), True

    t0 = time.time()
    from ccdc import io

    reader = io.EntryReader(db_name)

    stats = Counter()
    rejects = Counter()
    index_cols = {field.name: [] for field in ASSEMBLY_INDEX_SCHEMA}

    # CSR buffers for NPZ shard
    buf_sample_id = []
    buf_refcode = []
    buf_asm_id = []
    buf_n_conf = []
    buf_temp = []
    buf_cell_len = []
    buf_cell_ang = []
    buf_cell_mat = []
    buf_sg_num = []
    buf_z_prime = []
    buf_all_same = []

    buf_occs = []
    conf_ptr = [0]

    buf_sym_rot = []
    buf_sym_tran = []
    symop_ptr = [0]

    buf_hz = []
    buf_hdis = []
    buf_hcomp = []
    heavy_node_ptr = [0]

    buf_hei_u = []
    buf_hei_v = []
    buf_hbt = []
    heavy_edge_ptr = [0]

    buf_hfrac = []
    buf_hcart = []
    heavy_coord_ptr = [0]

    buf_az = []
    buf_adis = []
    buf_afrac = []
    buf_acart = []
    all_conf_ptr = [0]

    buf_asuz = []
    buf_asudis = []
    buf_asufrac = []
    asu_conf_ptr = [0]

    for rec in entry_records:
        csd_idx = int(rec["csd_index"])
        refcode = rec["refcode"]
        stats["entries_processed"] += 1
        try:
            entry = reader[csd_idx]
            if entry.identifier != refcode:
                entry = reader.entry(refcode)
            crystal = entry.crystal
            disorder = crystal.disorder
            if disorder is None or disorder.is_suppressed:
                rejects["not_analysed"] += 1
                continue

            asms = list(disorder.assemblies)
            if not asms:
                rejects["no_assemblies"] += 1
                continue

            cell_len, cell_ang, orth, ops, rot_arr, tran_arr = parse_cell_and_ops(crystal)
            if not (np.all(np.isfinite(cell_len)) and np.all(np.isfinite(cell_ang)) and np.all(np.isfinite(orth))):
                rejects["invalid_cell"] += 1
                continue

            # Sort groups descending by occupancy for every assembly & activate major conformer baseline
            sorted_groups_per_asm = []
            for a in asms:
                gs = [g for g in a.groups if g.occupancy is not None and float(g.occupancy) > 0.0]
                gs.sort(key=lambda g: float(g.occupancy), reverse=True)
                sorted_groups_per_asm.append(gs)
                if gs:
                    gs[0].activate()

            entry_exported_indices = []
            entry_n_asm = len(asms)
            entry_failed_any_asm = False

            for asm_i, gs in enumerate(sorted_groups_per_asm):
                stats["assemblies_seen"] += 1
                if len(gs) < 2:
                    rejects["lt_2_groups"] += 1
                    entry_failed_any_asm = True
                    continue

                occs = [float(g.occupancy) for g in gs]
                occ_sum = sum(occs)
                if not (0.95 <= occ_sum <= 1.05):
                    rejects["occ_sum_not_1"] += 1
                    entry_failed_any_asm = True
                    continue

                heavy_lists = []
                heavy_counters = []
                has_metal = False
                for g in gs:
                    hl = [at for at in g.atoms if at.atomic_symbol not in ("H", "D")]
                    heavy_lists.append(hl)
                    hc = Counter(at.atomic_symbol for at in hl)
                    heavy_counters.append(hc)
                    if any(el in METALS for el in hc):
                        has_metal = True

                if any(len(hl) == 0 for hl in heavy_lists):
                    rejects["h_only_or_empty_group"] += 1
                    entry_failed_any_asm = True
                    continue

                if not all(hc == heavy_counters[0] for hc in heavy_counters[1:]):
                    rejects["heavy_stoich_mismatch"] += 1
                    entry_failed_any_asm = True
                    continue

                if has_metal:
                    rejects["disordered_metal_atom"] += 1
                    entry_failed_any_asm = True
                    continue

                # Symmetry / special position check (on g0 vs g1, and g0 vs all gk if K>2)
                self_clash, sym_eq = check_symmetry_disorder(orth, ops, heavy_lists[0], heavy_lists[1])
                if not sym_eq and len(heavy_lists) > 2:
                    for k_extra in range(2, len(heavy_lists)):
                        c_ex, s_ex = check_symmetry_disorder(orth, ops, heavy_lists[0], heavy_lists[k_extra])
                        if c_ex:
                            self_clash = True
                        if s_ex:
                            sym_eq = True
                if sym_eq:
                    rejects["symmetry_equiv_groups"] += 1
                    entry_failed_any_asm = True
                    continue
                if self_clash:
                    rejects["special_pos_clash"] += 1
                    entry_failed_any_asm = True
                    continue

                # Build baseline conformer 0 graph + all-atom + ASU
                gs[0].activate()
                g0_h_lbls = {at.label for at in heavy_lists[0]}
                g0_all_lbls = {at.label for at in gs[0].atoms}
                G0 = build_heavy_graph(crystal.molecule, g0_h_lbls)
                if G0 is None or G0.number_of_nodes() == 0:
                    rejects["invalid_heavy_coords"] += 1
                    entry_failed_any_asm = True
                    continue

                nh = G0.number_of_nodes()
                dis_nodes = [n for n in range(nh) if G0.nodes[n]["is_dis"]]
                if not dis_nodes:
                    rejects["dis_not_in_molecule"] += 1
                    entry_failed_any_asm = True
                    continue

                all_z_0, all_f_0, all_c_0, all_d_0 = extract_all_atoms(crystal.molecule, g0_all_lbls)
                asu_z_0, asu_f_0, asu_d_0 = extract_asu_atoms(crystal.asymmetric_unit_molecule, g0_all_lbls)

                aligned_hfracs = [np.array([G0.nodes[n]["frac"] for n in range(nh)], dtype=np.float32)]
                aligned_hcarts = [np.array([G0.nodes[n]["cart"] for n in range(nh)], dtype=np.float32)]
                conf_all_data = [(all_z_0, all_f_0, all_c_0, all_d_0)]
                conf_asu_data = [(asu_z_0, asu_f_0, asu_d_0)]

                align_ok = True
                worst_mode = "anchor_pinned"
                mode_rank = {"anchor_pinned": 0, "local_flip_r2": 1, "local_flip_r4": 2, "component_iso": 3}

                for gk_idx in range(1, len(gs)):
                    gs[gk_idx].activate()
                    gk_h_lbls = {at.label for at in heavy_lists[gk_idx]}
                    gk_all_lbls = {at.label for at in gs[gk_idx].atoms}
                    Gk = build_heavy_graph(crystal.molecule, gk_h_lbls)
                    if Gk is None:
                        align_ok = False
                        rejects["invalid_heavy_coords_minor"] += 1
                        break
                    signal.signal(signal.SIGALRM, _alarm_handler)
                    signal.alarm(5)
                    try:
                        mp, mode = align_two_graphs(G0, Gk, orth, max_iso=64)
                    except _AlignTimeout:
                        mp, mode = None, "timeout"
                    finally:
                        signal.alarm(0)
                    if mp is None:
                        align_ok = False
                        rejects[f"align_{mode}"] += 1
                        break
                    if mode_rank.get(mode, 0) > mode_rank.get(worst_mode, 0):
                        worst_mode = mode

                    fk = np.array([Gk.nodes[mp[n]]["frac"] for n in range(nh)], dtype=np.float32)
                    ck = np.array([Gk.nodes[mp[n]]["cart"] for n in range(nh)], dtype=np.float32)
                    aligned_hfracs.append(fk)
                    aligned_hcarts.append(ck)

                    az_k, af_k, ac_k, ad_k = extract_all_atoms(crystal.molecule, gk_all_lbls)
                    asuz_k, asuf_k, asud_k = extract_asu_atoms(crystal.asymmetric_unit_molecule, gk_all_lbls)
                    conf_all_data.append((az_k, af_k, ac_k, ad_k))
                    conf_asu_data.append((asuz_k, asuf_k, asud_k))

                # Always restore major conformer for this assembly!
                gs[0].activate()

                if not align_ok:
                    entry_failed_any_asm = True
                    continue

                # Stack [K, Nh, 3]
                hfrac_stack = np.stack(aligned_hfracs, axis=0)
                hcart_stack = np.stack(aligned_hcarts, axis=0)

                # Geometric displacement sanity check between conformer 0 and conformer 1
                df_01 = (hfrac_stack[0] - hfrac_stack[1]).astype(np.float64)
                df_01 -= np.round(df_01)
                d_01 = np.linalg.norm(df_01 @ orth.T, axis=-1)
                dis_d = d_01[dis_nodes]
                dis_rmsd = float(np.sqrt(np.mean(dis_d * dis_d)))
                dis_max_disp = float(np.max(dis_d))
                n_moved = int(np.sum(d_01 > 0.05))
                if dis_max_disp < 0.05:
                    rejects["zero_displacement_duplicate"] += 1
                    entry_failed_any_asm = True
                    continue

                # Build undirected edge list (u < v) and verify covalent bond-length sanity across all K states
                edges_u, edges_v, edge_bts = [], [], []
                for u, v, ed in G0.edges(data=True):
                    if u > v:
                        u, v = v, u
                    edges_u.append(u)
                    edges_v.append(v)
                    edge_bts.append(ed.get("btype", 1))

                min_bl = 999.0
                max_bl = 0.0
                if edges_u:
                    eu_arr = np.array(edges_u, dtype=np.int32)
                    ev_arr = np.array(edges_v, dtype=np.int32)
                    # Check Cartesian bond lengths in all K conformers
                    bvecs = hcart_stack[:, eu_arr, :] - hcart_stack[:, ev_arr, :]  # (K, Eh, 3)
                    blens = np.linalg.norm(bvecs, axis=-1)
                    min_bl = float(np.min(blens))
                    max_bl = float(np.max(blens))
                    if min_bl < 0.85 or max_bl > 4.20:
                        rejects["unphysical_bond_length"] += 1
                        entry_failed_any_asm = True
                        continue
                else:
                    eu_arr = np.zeros((0,), dtype=np.int32)
                    ev_arr = np.zeros((0,), dtype=np.int32)

                # Component IDs & canonical heavy-atom WL hash
                comp_ids = np.zeros((nh,), dtype=np.uint16)
                for cid, comp in enumerate(sorted(nx.connected_components(G0), key=lambda c: (-len(c), min(c)))):
                    for n in comp:
                        comp_ids[n] = cid
                canon_hash = nx.weisfeiler_lehman_graph_hash(G0, node_attr="elem", iterations=5)

                # Motif classification
                motif = classify_motif(G0, dis_nodes, bool(rec["is_organometallic"]), worst_mode)
                is_solv_only = motif in ("solvent_or_small_guest_whole", "counterion_whole")

                # Thermodynamic ΔG = R * T * ln(p_major / p_minor)
                temp_k = rec["temperature_K"]
                temp_f = float(temp_k) if (temp_k is not None and not math.isnan(float(temp_k))) else float("nan")
                occ_major = occs[0]
                occ_minor = occs[1]
                occ_spread = occ_major - occ_minor
                dg_kcal = (
                    float(R_KCAL * temp_f * math.log(occ_major / occ_minor))
                    if (not math.isnan(temp_f) and occ_minor > 0.0)
                    else None
                )

                all_same_cnt = len({len(x[0]) for x in conf_all_data}) == 1
                sample_id = f"{refcode}_asm{asm_i}"
                idx_in_shard = len(buf_sample_id)

                # Append to NPZ CSR buffers
                buf_sample_id.append(sample_id)
                buf_refcode.append(refcode)
                buf_asm_id.append(asm_i)
                buf_n_conf.append(len(gs))
                buf_temp.append(temp_f)
                buf_cell_len.append(cell_len)
                buf_cell_ang.append(cell_ang)
                buf_cell_mat.append(orth.astype(np.float32))
                buf_sg_num.append(int(rec["spacegroup_number"] or 0))
                zp = rec["z_prime"]
                buf_z_prime.append(float(zp) if (zp is not None and not math.isnan(float(zp))) else float("nan"))
                buf_all_same.append(all_same_cnt)

                buf_occs.extend(occs)
                conf_ptr.append(len(buf_occs))

                buf_sym_rot.append(rot_arr)
                buf_sym_tran.append(tran_arr)
                symop_ptr.append(symop_ptr[-1] + len(rot_arr))

                buf_hz.append(np.array([G0.nodes[n]["z"] for n in range(nh)], dtype=np.uint8))
                buf_hdis.append(np.array([G0.nodes[n]["is_dis"] for n in range(nh)], dtype=np.bool_))
                buf_hcomp.append(comp_ids)
                heavy_node_ptr.append(heavy_node_ptr[-1] + nh)

                buf_hei_u.append(eu_arr)
                buf_hei_v.append(ev_arr)
                buf_hbt.append(np.array(edge_bts, dtype=np.uint8))
                heavy_edge_ptr.append(heavy_edge_ptr[-1] + len(eu_arr))

                buf_hfrac.append(hfrac_stack.reshape(-1, 3))
                buf_hcart.append(hcart_stack.reshape(-1, 3))
                heavy_coord_ptr.append(heavy_coord_ptr[-1] + len(gs) * nh)

                for az_k, af_k, ac_k, ad_k in conf_all_data:
                    buf_az.append(az_k)
                    buf_adis.append(ad_k)
                    buf_afrac.append(af_k)
                    buf_acart.append(ac_k)
                    all_conf_ptr.append(all_conf_ptr[-1] + len(az_k))

                for asuz_k, asuf_k, asud_k in conf_asu_data:
                    buf_asuz.append(asuz_k)
                    buf_asudis.append(asud_k)
                    buf_asufrac.append(asuf_k)
                    asu_conf_ptr.append(asu_conf_ptr[-1] + len(asuz_k))

                # Append to Parquet index columns
                row_pos = len(index_cols["sample_id"])
                entry_exported_indices.append(row_pos)

                index_cols["sample_id"].append(sample_id)
                index_cols["shard_id"].append(shard_id)
                index_cols["idx_in_shard"].append(idx_in_shard)
                index_cols["csd_index"].append(csd_idx)
                index_cols["refcode"].append(refcode)
                index_cols["refcode_family"].append(rec["refcode_family"])
                index_cols["assembly_id"].append(asm_i)
                index_cols["entry_n_assemblies"].append(entry_n_asm)
                index_cols["entry_all_assemblies_v1"].append(True)  # updated below after loop
                index_cols["ccdc_number"].append(rec["ccdc_number"])
                index_cols["formula"].append(rec["formula"])
                index_cols["doi"].append(rec["doi"])
                index_cols["is_organic"].append(bool(rec["is_organic"]))
                index_cols["is_organometallic"].append(bool(rec["is_organometallic"]))
                index_cols["temperature_K"].append(None if math.isnan(temp_f) else temp_f)
                rfac = rec["r_factor"]
                index_cols["r_factor"].append(None if (rfac is None or math.isnan(float(rfac))) else float(rfac))
                index_cols["spacegroup"].append(rec["spacegroup"])
                index_cols["spacegroup_number"].append(int(rec["spacegroup_number"] or 0))
                zv = rec["z_value"]
                index_cols["z_value"].append(None if (zv is None or math.isnan(float(zv))) else float(zv))
                index_cols["z_prime"].append(None if (zp is None or math.isnan(float(zp))) else float(zp))
                cv = rec["cell_volume"]
                index_cols["cell_volume"].append(None if (cv is None or math.isnan(float(cv))) else float(cv))
                index_cols["n_conformers"].append(len(gs))
                index_cols["occ_major"].append(occ_major)
                index_cols["occ_minor"].append(occ_minor)
                index_cols["occ_sum"].append(occ_sum)
                index_cols["occ_spread"].append(occ_spread)
                index_cols["is_non_degenerate_occ"].append(occ_spread > 0.02)
                index_cols["delta_G_kcal"].append(dg_kcal)
                index_cols["n_heavy_total"].append(nh)
                index_cols["n_heavy_disordered"].append(len(dis_nodes))
                index_cols["n_heavy_moved"].append(n_moved)
                index_cols["n_all_atoms_major"].append(len(all_z_0))
                index_cols["all_atom_same_count"].append(all_same_cnt)
                index_cols["n_asu_atoms_major"].append(len(asu_z_0))
                index_cols["n_symops"].append(len(rot_arr))
                index_cols["dis_rmsd_heavy_A"].append(dis_rmsd)
                index_cols["dis_max_disp_heavy_A"].append(dis_max_disp)
                index_cols["min_heavy_bond_A"].append(None if min_bl > 900 else min_bl)
                index_cols["max_heavy_bond_A"].append(None if max_bl <= 0 else max_bl)
                index_cols["alignment_mode"].append(worst_mode)
                index_cols["motif"].append(motif)
                index_cols["is_solvent_or_counterion_only"].append(is_solv_only)
                index_cols["disordered_heavy_formula"].append(format_formula(heavy_counters[0]))
                index_cols["canonical_graph_hash"].append(canon_hash)

                stats["assemblies_exported"] += 1

            if entry_exported_indices:
                stats["entries_with_any_v1"] += 1
                if not entry_failed_any_asm:
                    stats["entries_all_assemblies_v1"] += 1
                else:
                    for pos in entry_exported_indices:
                        index_cols["entry_all_assemblies_v1"][pos] = False
        except Exception as exc:
            rejects[f"exception_{type(exc).__name__}"] += 1

    reader.close()

    # Pack NPZ arrays cleanly
    def cat_or_empty(lst, shape_tail, dtype):
        if not lst:
            return np.zeros((0,) + shape_tail, dtype=dtype)
        return np.concatenate(lst, axis=0)

    n_samples = len(buf_sample_id)
    eu_flat = cat_or_empty(buf_hei_u, (), np.int32)
    ev_flat = cat_or_empty(buf_hei_v, (), np.int32)
    hei_flat = np.stack([eu_flat, ev_flat], axis=0) if len(eu_flat) > 0 else np.zeros((2, 0), dtype=np.int32)

    npz_tmp = shards_dir / f".tmp_v1_shard_{shard_id:03d}.npz"
    pq_tmp = shards_dir / f".tmp_v1_index_shard_{shard_id:03d}.parquet"
    stat_tmp = shards_dir / f".tmp_v1_stats_shard_{shard_id:03d}.json"

    np.savez_compressed(
        npz_tmp,
        sample_id=np.array(buf_sample_id, dtype=str),
        refcode=np.array(buf_refcode, dtype=str),
        assembly_id=np.array(buf_asm_id, dtype=np.int16),
        n_conformers=np.array(buf_n_conf, dtype=np.int16),
        temperature_K=np.array(buf_temp, dtype=np.float32),
        cell_lengths=np.stack(buf_cell_len, axis=0) if n_samples else np.zeros((0, 3), dtype=np.float32),
        cell_angles=np.stack(buf_cell_ang, axis=0) if n_samples else np.zeros((0, 3), dtype=np.float32),
        cell_matrix=np.stack(buf_cell_mat, axis=0) if n_samples else np.zeros((0, 3, 3), dtype=np.float32),
        spacegroup_number=np.array(buf_sg_num, dtype=np.int16),
        z_prime=np.array(buf_z_prime, dtype=np.float32),
        all_atom_same_count=np.array(buf_all_same, dtype=np.bool_),
        conf_ptr=np.array(conf_ptr, dtype=np.int64),
        occupancies=np.array(buf_occs, dtype=np.float32),
        symop_ptr=np.array(symop_ptr, dtype=np.int64),
        symop_rot=cat_or_empty(buf_sym_rot, (3, 3), np.int8),
        symop_tran=cat_or_empty(buf_sym_tran, (3,), np.float32),
        heavy_node_ptr=np.array(heavy_node_ptr, dtype=np.int64),
        heavy_z=cat_or_empty(buf_hz, (), np.uint8),
        heavy_is_disordered=cat_or_empty(buf_hdis, (), np.bool_),
        heavy_component_id=cat_or_empty(buf_hcomp, (), np.uint16),
        heavy_edge_ptr=np.array(heavy_edge_ptr, dtype=np.int64),
        heavy_edge_index=hei_flat,
        heavy_bond_type=cat_or_empty(buf_hbt, (), np.uint8),
        heavy_coord_ptr=np.array(heavy_coord_ptr, dtype=np.int64),
        heavy_frac_coords=cat_or_empty(buf_hfrac, (3,), np.float32),
        heavy_cart_coords=cat_or_empty(buf_hcart, (3,), np.float32),
        all_conf_ptr=np.array(all_conf_ptr, dtype=np.int64),
        all_z=cat_or_empty(buf_az, (), np.uint8),
        all_is_disordered=cat_or_empty(buf_adis, (), np.bool_),
        all_frac_coords=cat_or_empty(buf_afrac, (3,), np.float32),
        all_cart_coords=cat_or_empty(buf_acart, (3,), np.float32),
        asu_conf_ptr=np.array(asu_conf_ptr, dtype=np.int64),
        asu_z=cat_or_empty(buf_asuz, (), np.uint8),
        asu_is_disordered=cat_or_empty(buf_asudis, (), np.bool_),
        asu_frac_coords=cat_or_empty(buf_asufrac, (3,), np.float32),
    )
    pq.write_table(pa.Table.from_pydict(index_cols, schema=ASSEMBLY_INDEX_SCHEMA), pq_tmp, compression="zstd")

    shard_info = {
        "shard_id": shard_id,
        "elapsed_seconds": round(time.time() - t0, 2),
        "npz_bytes": npz_tmp.stat().st_size,
        "stats": dict(stats),
        "rejects": dict(rejects),
    }
    with open(stat_tmp, "w", encoding="utf-8") as f:
        json.dump(shard_info, f, indent=2)

    npz_tmp.rename(npz_path)
    pq_tmp.rename(pq_path)
    stat_tmp.rename(stat_path)
    return shard_id, shard_info, False


def main():
    parser = argparse.ArgumentParser(description="Export full CSD-Disorder V1 conformer pairs.")
    parser.add_argument("--analysed-index", default="/data/disorderGNN/csd_full_index/csd_analysed_index.parquet")
    parser.add_argument("--db", default="CSD")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--shards", type=int, default=64)
    parser.add_argument("--out-dir", default="/data/disorderGNN/dataset_v1")
    parser.add_argument("--max-entries", type=int, default=None, help="Optional cap for smoke testing")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    df = pq.read_table(args.analysed_index).to_pandas()
    n_analysed_total = len(df)
    n_polymeric = int(df["is_polymeric"].sum())
    n_squeeze_nonpoly = int(((~df["is_polymeric"]) & df["has_squeeze_mask"]).sum())

    # Pre-filter: non-polymeric & no SQUEEZE/MASK
    cand = df[(~df["is_polymeric"]) & (~df["has_squeeze_mask"])].sort_values("csd_index").reset_index(drop=True)
    if args.max_entries is not None:
        cand = cand.iloc[: args.max_entries].copy()

    n_cand = len(cand)
    print(
        f"[05_export_v1] Total analysed={n_analysed_total:,} | "
        f"excluded polymeric={n_polymeric:,}, squeeze/mask(nonpoly)={n_squeeze_nonpoly:,} | "
        f"candidates to export={n_cand:,}"
    )

    records = cand.to_dict(orient="records")
    n_shards = min(args.shards, max(1, n_cand))
    shard_size = math.ceil(n_cand / n_shards)
    tasks = []
    for s in range(n_shards):
        st = s * shard_size
        ed = min(n_cand, (s + 1) * shard_size)
        if st < ed:
            tasks.append((s, records[st:ed], args.db, str(shards_dir)))

    print(f"[05_export_v1] Launching {len(tasks)} shards on {args.workers} workers...")

    total_stats = Counter()
    total_rejects = Counter()
    total_npz_bytes = 0
    done_shards = 0

    with get_context("spawn").Pool(processes=args.workers) as pool:
        for shard_id, info, cached in pool.imap_unordered(process_shard, tasks):
            for k, v in info["stats"].items():
                total_stats[k] += v
            for k, v in info["rejects"].items():
                total_rejects[k] += v
            total_npz_bytes += info.get("npz_bytes", 0)
            done_shards += 1
            if done_shards % 8 == 0 or done_shards == len(tasks):
                tag = "cached" if cached else f"{info['elapsed_seconds']:.1f}s"
                print(
                    f"  shards: {done_shards:2d}/{len(tasks)} ({time.time() - t0:6.1f}s) | "
                    f"entries_v1={total_stats['entries_with_any_v1']:,} | "
                    f"assemblies_exported={total_stats['assemblies_exported']:,} | "
                    f"npz={total_npz_bytes / 1e6:.1f} MB | last=shard_{shard_id:03d} ({tag})",
                    flush=True,
                )

    print("[05_export_v1] Merging assembly index shards...")
    pq_tables = [pq.read_table(shards_dir / f"v1_index_shard_{t[0]:03d}.parquet") for t in tasks]
    merged_table = pa.concat_tables(pq_tables)
    raw_index_path = out_dir / "v1_assemblies_raw.parquet"
    pq.write_table(merged_table, raw_index_path, compression="zstd")

    mdf = merged_table.to_pandas()
    summary = {
        "elapsed_seconds": round(time.time() - t0, 2),
        "input_analysed_total": n_analysed_total,
        "excluded_polymeric": n_polymeric,
        "excluded_squeeze_mask_nonpoly": n_squeeze_nonpoly,
        "candidates_screened": n_cand,
        "total_npz_mb": round(total_npz_bytes / 1e6, 2),
        "stats": dict(total_stats),
        "assembly_reject_reasons": dict(total_rejects.most_common()),
        "exported_breakdown": {
            "total_assemblies": int(len(mdf)),
            "unique_crystals_refcodes": int(mdf["refcode"].nunique()),
            "unique_refcode_families": int(mdf["refcode_family"].nunique()),
            "unique_canonical_graph_hashes": int(mdf["canonical_graph_hash"].nunique()),
            "entries_all_assemblies_v1_rows": int(mdf["entry_all_assemblies_v1"].sum()),
            "single_assembly_2state_rows": int(((mdf["entry_n_assemblies"] == 1) & (mdf["n_conformers"] == 2)).sum()),
            "non_degenerate_rows": int(mdf["is_non_degenerate_occ"].sum()),
            "non_degenerate_single_asm_2state": int(
                (mdf["is_non_degenerate_occ"] & (mdf["entry_n_assemblies"] == 1) & (mdf["n_conformers"] == 2)).sum()
            ),
            "organic_rows": int(mdf["is_organic"].sum()),
            "organometallic_rows": int(mdf["is_organometallic"].sum()),
            "main_mol_or_ligand_rows": int((~mdf["is_solvent_or_counterion_only"]).sum()),
            "solvent_or_counterion_only_rows": int(mdf["is_solvent_or_counterion_only"].sum()),
            "has_temperature_rows": int(mdf["temperature_K"].notna().sum()),
            "all_atom_same_count_rows": int(mdf["all_atom_same_count"].sum()),
            "alignment_modes": mdf["alignment_mode"].value_counts().to_dict(),
            "motifs": mdf["motif"].value_counts().to_dict(),
            "n_conformers_dist": {str(k): int(v) for k, v in mdf["n_conformers"].value_counts().sort_index().items()},
        },
    }

    sum_path = out_dir / "v1_export_summary.json"
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n[05_export_v1] DONE in {time.time() - t0:.1f}s")
    print(f"  Raw index : {raw_index_path} ({len(mdf):,} assemblies across {mdf['refcode'].nunique():,} crystals)")
    print(f"  Shards    : {len(tasks)} NPZ shards ({total_npz_bytes / 1e6:.1f} MB total)")
    print(f"  Summary   : {sum_path}")


if __name__ == "__main__":
    main()
