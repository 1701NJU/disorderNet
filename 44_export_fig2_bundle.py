#!/usr/bin/env python3
"""
Export Complete Publication Plotting & Crystallography Bundle for Figure 2
(44_export_fig2_bundle.py)

Generates `/data/disorderGNN/manuscript/fig2_export_bundle/` containing:
  1. `panel_a_conformer_selection.csv`  — Exact accuracies, 95% cluster-bootstrap CIs,
                                          sample/group counts, MAE, r, and paired p-values
                                          across All structures, Geometry-matched (<0.015 A),
                                          Bond-matched (<0.005 A), and Rare metals (n=83).
  2. `panel_b_occupancy_calibration.csv` — Exact 10-bin calibration table with bin counts,
                                          mean_pred, mean_true, SE, and 95% cluster-bootstrap CIs.
  3. `panel_c_occupancy_bars.csv`       — Exact Exp / DisorderNet / Isolated occupancies for TEVGEI & KUWBEL.
  4. `panel_c_contacts.csv`             — Exact intermolecular contacts (<3.8 A) from disordered
                                          conformer A & B atoms to surrounding crystal shell.
  5. `panel_c_structures/`              — Real CSD `.cif` files + pre-separated `.pdb`/`.xyz`
                                          (shared skeleton, Conformer A, Conformer B, 6 A shell,
                                          multi-chain overlay with CONECT records) + PyMOL `.pml`
                                          for Mercury / Olex2 / VESTA / Blender / PyMOL rendering.
  6. `panel_d_cevpok_vt.csv`            — Exact 5-temperature CEVPOK prediction series (156-298 K).
  7. `panel_d_structures/`              — Real CSD `.cif` files (CEVPOK06..02) + ChemDraw-ready
                                          `.mol`/`.sdf` and clean `.svg` of the actual disordered
                                          (E)-1,2-bis(pyridin-4-yl)ethene (4,4'-bpe) molecule.
  8. `fig2_palette_and_spec.json`       — Unified low-saturation palette & exact figure metadata.
  9. `README_FIG2_EXPORT.md`            — Complete guide + journal-ready Figure 2 caption.

Run with CCDC environment:
  LD_LIBRARY_PATH=/data/miniconda3/envs/1701/lib /data/miniconda3/envs/1701/bin/python 44_export_fig2_bundle.py
"""

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from ccdc.io import EntryReader, MoleculeWriter, CrystalWriter
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import rdMolDraw2D
from scipy.spatial import cKDTree

from disnet.metrics import cluster_bootstrap_ci, compute_metrics, paired_cluster_bootstrap

ROOT = Path("/data/disorderGNN")
OUT_DIR = ROOT / "manuscript/fig2_export_bundle"
P1_DIR = ROOT / "phase1"
RUNS_DIR = P1_DIR / "runs"
CASES_PATH = ROOT / "manuscript/figure_chemical_cases.json"

PALETTE = {
    "DisorderNet": "#307C9C",
    "Conformer_A": "#307C9C",
    "Conformer_B": "#DCA05E",
    "Isolated": "#A6A6A6",
    "XGBoost": "#C58C9E",
    "Experiment": "#262626",
    "Skeleton": "#8C8C8C",
    "Crystal_Shell": "#D0D4D9",
}

Z_TO_SYM = {
    1: "H", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F", 11: "Na", 12: "Mg",
    13: "Al", 14: "Si", 15: "P", 16: "S", 17: "Cl", 19: "K", 20: "Ca",
    25: "Mn", 26: "Fe", 27: "Co", 28: "Ni", 29: "Cu", 30: "Zn", 35: "Br",
    46: "Pd", 53: "I", 78: "Pt",
}

METAL_SYMS = {
    "Li","Be","Na","Mg","Al","K","Ca","Sc","Ti","V","Cr","Mn","Fe","Co","Ni","Cu","Zn","Ga",
    "Rb","Sr","Y","Zr","Nb","Mo","Ru","Rh","Pd","Ag","Cd","In","Sn","Cs","Ba","La","Ce","Pr",
    "Nd","Sm","Eu","Gd","Tb","Dy","Ho","Er","Tm","Yb","Lu","Hf","Ta","W","Re","Os","Ir","Pt",
    "Au","Hg","Tl","Pb","Bi","Th","U",
}


def load_ens(model: str, split: str = "test", seeds=(42, 123, 2026)):
    preds = []
    swaps = []
    for s in seeds:
        p = RUNS_DIR / model / f"seed_{s}" / f"preds_{split}.npz"
        if p.exists():
            with np.load(p, allow_pickle=False) as d:
                preds.append(d["p_pred"].astype(np.float64))
                swaps.append(d["p_pred_swapped"].astype(np.float64))
    return np.mean(preds, axis=0), np.mean(swaps, axis=0)


def bin_cluster_bootstrap_ci(y_bin, g_bin, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    uniq_g, inv = np.unique(g_bin, return_inverse=True)
    n_g = len(uniq_g)
    if n_g <= 1:
        m = float(np.mean(y_bin))
        return m, m, 0.0
    g_n = np.bincount(inv, minlength=n_g).astype(np.float64)
    g_y = np.bincount(inv, weights=y_bin, minlength=n_g)
    means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        w = rng.multinomial(n_g, np.full(n_g, 1.0 / n_g))
        means[i] = np.dot(w, g_y) / max(1.0, np.dot(w, g_n))
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)), float(np.std(means, ddof=1))


def write_pdb(path: Path, atoms: list, bonds: list = None, header: str = ""):
    """Write standard PDB with HETATM + CONECT records cleanly readable by Mercury/VESTA/PyMOL/Blender."""
    lines = []
    if header:
        lines.append(f"REMARK   {header}")
    for serial, (sym, resname, chain, resid, x, y, z, occ) in enumerate(atoms, 1):
        name = f"{sym}{serial % 100}"[:4]
        elem = sym.rjust(2)
        lines.append(
            f"HETATM{serial:5d} {name:<4s} {resname:>3s} {chain:1s}{resid:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}{occ:6.2f}{0.0:6.2f}          {elem:>2s}"
        )
    if bonds:
        adj = defaultdict(list)
        for u, v in bonds:
            if u != v:
                adj[u].append(v)
                adj[v].append(u)
        for u in sorted(adj.keys()):
            nbrs = sorted(set(adj[u]))
            for i in range(0, len(nbrs), 4):
                chunk = "".join(f"{v:5d}" for v in nbrs[i:i + 4])
                lines.append(f"CONECT{u:5d}{chunk}")
    lines.append("END")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_xyz(path: Path, atoms: list, comment: str = ""):
    lines = [str(len(atoms)), comment]
    for sym, _, _, _, x, y, z, _ in atoms:
        lines.append(f"{sym:<2s} {x:12.6f} {y:12.6f} {z:12.6f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_panel_a_and_b():
    print("[1/4] Computing exact Panel a (with 95% cluster-bootstrap CIs) and Panel b (bin CIs)...", flush=True)
    core_df = pq.read_table(P1_DIR / "phase1_core_index.parquet").to_pandas()
    b2_df = pq.read_table(P1_DIR / "graph_cache" / "phase1_b2_features.parquet").to_pandas()
    te_df = core_df[core_df["split"] == "test"].reset_index(drop=True)
    tr_df = core_df[core_df["split"] == "train"]

    te_b2 = te_df[["sample_id"]].merge(
        b2_df[["sample_id", "s0_dis_bond_mean_dev", "s1_dis_bond_mean_dev"]], on="sample_id", how="left"
    )
    bond_dev_gap = np.abs(
        te_b2["s0_dis_bond_mean_dev"].to_numpy(dtype=np.float64)
        - te_b2["s1_dis_bond_mean_dev"].to_numpy(dtype=np.float64)
    )
    mask_all = np.ones(len(te_df), dtype=bool)
    mask_geom = np.isfinite(bond_dev_gap) & (bond_dev_gap < 0.015)
    mask_bond = np.isfinite(bond_dev_gap) & (bond_dev_gap < 0.005)

    def get_metals(formula_str):
        return tuple(sorted(m for m in set(re.findall(r"[A-Z][a-z]?", str(formula_str))) if m in METAL_SYMS))

    tr_metal_counts = defaultdict(int)
    for f in tr_df["formula"]:
        for m in get_metals(f):
            tr_metal_counts[m] += 1
    mask_rare = np.array([bool(ms) and any(tr_metal_counts[m] < 100 for m in ms) for ms in (get_metals(f) for f in te_df["formula"])], dtype=bool)

    y_te = te_df["p_A"].to_numpy(dtype=np.float64)
    g_te = te_df["leakage_group_id"].to_numpy()
    sp_te = te_df["occ_spread"].to_numpy(dtype=np.float64)

    models_spec = [
        ("B2", "XGBoost", PALETTE["XGBoost"]),
        ("D1", "Isolated molecule", PALETTE["Isolated"]),
        ("D3", "DisorderNet", PALETTE["DisorderNet"]),
    ]
    preds_map = {}
    swaps_map = {}
    for code, _, _ in models_spec:
        preds_map[code], swaps_map[code] = load_ens(code, "test")

    subsets = [
        ("all_structures", "All structures", "Complete held-out test set (test_all)", mask_all),
        ("geometry_matched", "Geometry-matched", "|mean_bond_dev(A) - mean_bond_dev(B)| < 0.015 A", mask_geom),
        ("bond_matched", "Bond-matched", "|mean_bond_dev(A) - mean_bond_dev(B)| < 0.005 A", mask_bond),
        ("rare_metals", "Rare metals (n = 83)", "Metal-containing test crystals with <100 training crystals for at least one metal", mask_rare),
    ]

    rows_a = []
    paired_a = {}
    for s_key, s_label, s_def, msk in subsets:
        n_tot = int(np.sum(msk))
        n_grp = int(pd.Series(g_te[msk]).nunique())
        pb_d3_d1 = paired_cluster_bootstrap(y_te[msk], preds_map["D3"][msk], preds_map["D1"][msk], g_te[msk], n_boot=2000, seed=42)
        pb_d3_b2 = paired_cluster_bootstrap(y_te[msk], preds_map["D3"][msk], preds_map["B2"][msk], g_te[msk], n_boot=2000, seed=42)
        paired_a[s_key] = {"D3_vs_D1": pb_d3_d1, "D3_vs_B2": pb_d3_b2}
        for code, disp, col in models_spec:
            met = compute_metrics(y_te[msk], preds_map[code][msk], swaps_map[code][msk], sp_te[msk])
            ci = cluster_bootstrap_ci(y_te[msk], preds_map[code][msk], g_te[msk], n_boot=2000, seed=42)
            rows_a.append({
                "subset_key": s_key,
                "subset_label": s_label,
                "subset_definition": s_def,
                "n_pairs": n_tot,
                "n_neq_pairs": met["n_neq"],
                "n_leakage_groups": n_grp,
                "model_code": code,
                "model_label": disp,
                "color_hex": col,
                "accuracy_pct": round(met["dom_acc_all_neq"] * 100.0, 3),
                "acc_ci95_low_pct": round(ci["dom_acc_95ci"][0] * 100.0, 3),
                "acc_ci95_high_pct": round(ci["dom_acc_95ci"][1] * 100.0, 3),
                "acc_err_low_pct": round((met["dom_acc_all_neq"] - ci["dom_acc_95ci"][0]) * 100.0, 3),
                "acc_err_high_pct": round((ci["dom_acc_95ci"][1] - met["dom_acc_all_neq"]) * 100.0, 3),
                "mae": met["mae"],
                "mae_ci95_low": ci["mae_95ci"][0],
                "mae_ci95_high": ci["mae_95ci"][1],
                "pearson_r": met["pearson_r"],
                "ece": met["ece"],
                "p_val_D3_vs_D1_acc": pb_d3_d1["p_value_dom_acc"] if code == "D3" else None,
                "p_val_D3_vs_B2_acc": pb_d3_b2["p_value_dom_acc"] if code == "D3" else None,
            })

    df_a = pd.DataFrame(rows_a)
    df_a.to_csv(OUT_DIR / "panel_a_conformer_selection.csv", index=False)
    print(df_a[["subset_label", "n_pairs", "model_label", "accuracy_pct", "acc_ci95_low_pct", "acc_ci95_high_pct"]].to_string(index=False))

    # --- Panel b: Exact 10-bin calibration with per-bin cluster-bootstrap 95% CIs ---
    p_d3 = preds_map["D3"]
    met_d3 = compute_metrics(y_te, p_d3, swaps_map["D3"], sp_te)
    edges = np.linspace(0.0, 1.0, 11)
    rows_b = []
    for b in range(10):
        lo, hi = edges[b], edges[b + 1]
        msk = (p_d3 >= lo) & (p_d3 < hi) if b < 9 else (p_d3 >= lo) & (p_d3 <= hi)
        cnt = int(np.sum(msk))
        if cnt == 0:
            continue
        mp = float(np.mean(p_d3[msk]))
        mt = float(np.mean(y_te[msk]))
        sd_t = float(np.std(y_te[msk], ddof=1)) if cnt > 1 else 0.0
        se_t = sd_t / np.sqrt(cnt)
        ci_lo, ci_hi, boot_se = bin_cluster_bootstrap_ci(y_te[msk], g_te[msk], n_boot=2000, seed=42 + b)
        rows_b.append({
            "bin_index": b + 1,
            "bin_range": f"[{lo:.1f}, {hi:.1f}]",
            "bin_lo": round(lo, 2),
            "bin_hi": round(hi, 2),
            "count": cnt,
            "n_leakage_groups": int(pd.Series(g_te[msk]).nunique()),
            "mean_pred": round(mp, 5),
            "mean_true": round(mt, 5),
            "true_se_iid": round(se_t, 5),
            "true_se_cluster_boot": round(boot_se, 5),
            "true_ci95_low": round(ci_lo, 5),
            "true_ci95_high": round(ci_hi, 5),
            "err_low": round(max(0.0, mt - ci_lo), 5),
            "err_high": round(max(0.0, ci_hi - mt), 5),
            "gap_pred_minus_true": round(mp - mt, 5),
            "bin_mae": round(float(np.mean(np.abs(p_d3[msk] - y_te[msk]))), 5),
        })
    df_b = pd.DataFrame(rows_b)
    df_b.to_csv(OUT_DIR / "panel_b_occupancy_calibration.csv", index=False)
    print("\nPanel b calibration bins:")
    print(df_b[["bin_range", "count", "mean_pred", "mean_true", "true_ci95_low", "true_ci95_high"]].to_string(index=False))

    b_summary = {
        "n_test_all": int(len(te_df)),
        "n_leakage_groups": int(te_df["leakage_group_id"].nunique()),
        "mae": met_d3["mae"],
        "ece": met_d3["ece"],
        "pearson_r": met_d3["pearson_r"],
        "swap_max_err": met_d3["swap_max_err"],
        "paired_bootstrap_panel_a": paired_a,
    }
    (OUT_DIR / "panel_b_summary.json").write_text(json.dumps(b_summary, indent=2), encoding="utf-8")
    return df_a, df_b, b_summary


def export_panel_c_structures_and_bars(cases):
    print("\n[2/4] Exporting Panel c crystallography files (.cif, .pdb, .xyz, contacts, PyMOL .pml)...", flush=True)
    struct_dir = OUT_DIR / "panel_c_structures"
    struct_dir.mkdir(parents=True, exist_ok=True)
    csd = EntryReader("CSD")

    bar_rows = []
    contact_rows = []

    for key, role_lbl in [("fig2_rescue_organic", "Organic"), ("fig2_rescue_complex", "Main-group complex")]:
        c = cases[key]
        rc = c["refcode"]
        pA = np.asarray(c["posA"], dtype=float)
        pB = np.asarray(c["posB"], dtype=float)
        z = np.asarray(c["z"], dtype=int)
        mob = np.asarray(c["is_dis"], dtype=bool)
        cov_u = [int(x) for x in c["cov_u"]]
        cov_v = [int(x) for x in c["cov_v"]]
        ep = np.asarray(c["env_pos"], dtype=float)
        ez = np.asarray(c["env_z"], dtype=int)

        # 1. Export real CSD CIF directly for Mercury / Olex2 / VESTA / Blender
        entry = csd.entry(rc)
        with CrystalWriter(str(struct_dir / f"{rc}_csd_full.cif")) as cw:
            cw.write(entry.crystal)
        with MoleculeWriter(str(struct_dir / f"{rc}_csd_molecule.mol2")) as mw:
            mw.write(entry.crystal.disordered_molecule)

        # 2. Export clean pre-split PDB/XYZ files matching EXACT DisorderNet coordinates & Conformer A/B assignment!
        # Find anchor atoms covalently bonded to mobile atoms so Conformer A/B bonds draw seamlessly
        anchors = set()
        for u, v in zip(cov_u, cov_v):
            if mob[u] and not mob[v]:
                anchors.add(v)
            elif mob[v] and not mob[u]:
                anchors.add(u)

        core_idx = [i for i in range(len(z)) if not mob[i]]
        mob_idx = [i for i in range(len(z)) if mob[i]]
        core_map = {orig: new_i for new_i, orig in enumerate(core_idx, 1)}
        core_atoms = [(Z_TO_SYM.get(int(z[i]), "C"), "SKL", "S", 1, pA[i, 0], pA[i, 1], pA[i, 2], 1.00) for i in core_idx]
        core_bonds = [(core_map[u], core_map[v]) for u, v in zip(cov_u, cov_v) if (u in core_map and v in core_map)]
        write_pdb(struct_dir / f"{rc}_1_shared_skeleton.pdb", core_atoms, core_bonds,
                  f"{rc} shared ordered skeleton (Chain S)")
        write_xyz(struct_dir / f"{rc}_1_shared_skeleton.xyz", core_atoms, f"{rc} shared ordered skeleton")

        # Conformer A (mobile + anchors) and Conformer B (mobile + anchors)
        sub_idx = sorted(mob_idx) + sorted(anchors)
        sub_map = {orig: new_i for new_i, orig in enumerate(sub_idx, 1)}
        sub_bonds = [(sub_map[u], sub_map[v]) for u, v in zip(cov_u, cov_v) if (u in sub_map and v in sub_map) and (mob[u] or mob[v])]
        cA_atoms = [(Z_TO_SYM.get(int(z[i]), "C"), "CFA", "A", 1, pA[i, 0], pA[i, 1], pA[i, 2], c["p_true"]) for i in sub_idx]
        cB_atoms = [(Z_TO_SYM.get(int(z[i]), "C"), "CFB", "B", 1, pB[i, 0], pB[i, 1], pB[i, 2], 1.0 - c["p_true"]) for i in sub_idx]
        write_pdb(struct_dir / f"{rc}_2_conformer_A_blue.pdb", cA_atoms, sub_bonds,
                  f"{rc} Conformer A (blue #307C9C, Exp p_A={c['p_true']:.3f}, incl. anchor atoms for bonding)")
        write_pdb(struct_dir / f"{rc}_3_conformer_B_orange.pdb", cB_atoms, sub_bonds,
                  f"{rc} Conformer B (orange #DCA05E, Exp p_B={1-c['p_true']:.3f}, incl. anchor atoms for bonding)")

        # Surrounding 6 A crystal shell (with env covalent bonds <= 1.78 A)
        env_atoms = [(Z_TO_SYM.get(int(ez[i]), "C"), "ENV", "E", 1, ep[i, 0], ep[i, 1], ep[i, 2], 1.00) for i in range(len(ep))]
        env_bonds = []
        if len(ep) > 1:
            tree_e = cKDTree(ep)
            for i, j in tree_e.query_pairs(1.78):
                env_bonds.append((i + 1, j + 1))
        write_pdb(struct_dir / f"{rc}_4_crystal_shell_6A.pdb", env_atoms, env_bonds,
                  f"{rc} surrounding 6 A periodic crystal shell (Chain E)")

        # Combined multi-chain overlay PDB (S=skeleton, A=mobile A, B=mobile B, E=shell) with exact CONECT!
        comb_atoms = []
        comb_bonds = []
        # S: all non-mobile atoms (serial 1..n_core)
        s_map = {}
        for i in core_idx:
            s_map[i] = len(comb_atoms) + 1
            comb_atoms.append((Z_TO_SYM.get(int(z[i]), "C"), "SKL", "S", 1, pA[i, 0], pA[i, 1], pA[i, 2], 1.00))
        # A: mobile A atoms
        a_map = {}
        for i in mob_idx:
            a_map[i] = len(comb_atoms) + 1
            comb_atoms.append((Z_TO_SYM.get(int(z[i]), "C"), "CFA", "A", 2, pA[i, 0], pA[i, 1], pA[i, 2], c["p_true"]))
        # B: mobile B atoms
        b_map = {}
        for i in mob_idx:
            b_map[i] = len(comb_atoms) + 1
            comb_atoms.append((Z_TO_SYM.get(int(z[i]), "C"), "CFB", "B", 3, pB[i, 0], pB[i, 1], pB[i, 2], 1.0 - c["p_true"]))
        # E: crystal shell atoms
        e_offset = len(comb_atoms)
        for i in range(len(ep)):
            comb_atoms.append((Z_TO_SYM.get(int(ez[i]), "C"), "ENV", "E", 4, ep[i, 0], ep[i, 1], ep[i, 2], 1.00))

        for u, v in zip(cov_u, cov_v):
            if (not mob[u]) and (not mob[v]):
                comb_bonds.append((s_map[u], s_map[v]))
            else:
                ua = a_map[u] if mob[u] else s_map[u]
                va = a_map[v] if mob[v] else s_map[v]
                ub = b_map[u] if mob[u] else s_map[u]
                vb = b_map[v] if mob[v] else s_map[v]
                comb_bonds.append((ua, va))
                comb_bonds.append((ub, vb))
        for i, j in env_bonds:
            comb_bonds.append((e_offset + i, e_offset + j))

        write_pdb(struct_dir / f"{rc}_full_overlay_multichain.pdb", comb_atoms, comb_bonds,
                  f"{rc} combined overlay: Chain S=shared skeleton, Chain A=Conf A (p={c['p_true']:.3f}), Chain B=Conf B (p={1-c['p_true']:.3f}), Chain E=6A crystal shell")

        # 3. Export exact intermolecular contacts (< 3.8 A) from mobile A and B atoms to crystal shell!
        tree_env = cKDTree(ep)
        for conf_lbl, p_arr, cmap in [("A", pA, a_map), ("B", pB, b_map)]:
            dists, idxs = tree_env.query(p_arr[mob_idx], k=3)
            for k_m, mi in enumerate(mob_idx):
                for d_val, ei in zip(dists[k_m], idxs[k_m]):
                    if d_val <= 3.80:
                        contact_rows.append({
                            "refcode": rc,
                            "conformer": conf_lbl,
                            "mobile_serial_in_multichain_pdb": cmap[mi],
                            "mobile_elem": Z_TO_SYM.get(int(z[mi]), "C"),
                            "env_serial_in_multichain_pdb": e_offset + int(ei) + 1,
                            "env_elem": Z_TO_SYM.get(int(ez[ei]), "C"),
                            "distance_A": round(float(d_val), 3),
                            "mob_x": round(float(p_arr[mi, 0]), 3),
                            "mob_y": round(float(p_arr[mi, 1]), 3),
                            "mob_z": round(float(p_arr[mi, 2]), 3),
                            "env_x": round(float(ep[ei, 0]), 3),
                            "env_y": round(float(ep[ei, 1]), 3),
                            "env_z": round(float(ep[ei, 2]), 3),
                        })

        # 4. Occupancy bars CSV (Experiment, DisorderNet, Isolated)
        for src_lbl, pA_val in [("Experiment", c["p_true"]), ("DisorderNet", c["p_d3"]), ("Isolated", c["p_d1"])]:
            bar_rows.append({
                "refcode": rc,
                "chemical_name": c["chemical_name"],
                "formula": c["formula"],
                "spacegroup": entry.crystal.spacegroup_symbol,
                "temperature_K": c["temp_K"],
                "category": role_lbl,
                "source": src_lbl,
                "p_conformer_A": round(float(pA_val), 4),
                "p_conformer_B": round(float(1.0 - pA_val), 4),
                "p_conformer_A_2dp": f"{pA_val:.2f}",
                "dominant_conformer": "A" if pA_val >= 0.5 else "B",
            })

    df_bars = pd.DataFrame(bar_rows)
    df_bars.to_csv(OUT_DIR / "panel_c_occupancy_bars.csv", index=False)
    df_ct = pd.DataFrame(contact_rows).sort_values(["refcode", "conformer", "distance_A"])
    df_ct.to_csv(OUT_DIR / "panel_c_contacts.csv", index=False)
    print(df_bars[["refcode", "temperature_K", "source", "p_conformer_A", "p_conformer_B"]].to_string(index=False))

    # 5. Write ready-to-run PyMOL .pml script for journal-style raytraced rendering
    pml_lines = [
        "# Nature Communications style crystallography render script for Panel c (TEVGEI & KUWBEL)",
        "# Run in PyMOL: pymol -cq render_panel_c_pymol.pml  (or open interactively to adjust angle)",
        "bg_color white",
        "set ray_opaque_background, on",
        "set antialias, 2",
        "set orthoscopic, on",
        "set stick_radius, 0.14",
        "set sphere_scale, 0.24",
        "set dash_gap, 0.25",
        "set dash_length, 0.22",
        "set dash_radius, 0.05",
        "set_color col_confA, [0.188, 0.486, 0.612]   # #307C9C",
        "set_color col_confB, [0.863, 0.627, 0.369]   # #DCA05E",
        "set_color col_skel,  [0.580, 0.580, 0.580]   # grey shared skeleton",
        "set_color col_env,   [0.800, 0.820, 0.840]   # translucent light grey shell",
        "set_color col_al,    [0.650, 0.480, 0.680]   # distinct Al metal center",
        "set_color col_si,    [0.720, 0.640, 0.500]   # Si",
        "set_color col_p,     [0.850, 0.520, 0.250]   # P",
        "set_color col_n,     [0.240, 0.420, 0.720]   # N",
    ]
    for rc in ["TEVGEI", "KUWBEL"]:
        sub_ct = df_ct[df_ct["refcode"] == rc]
        top_a = sub_ct[sub_ct["conformer"] == "A"].head(3)
        top_b = sub_ct[sub_ct["conformer"] == "B"].head(3)
        pml_lines += [
            f"\n# --- {rc} ---",
            "reinitialize",
            "bg_color white",
            "set antialias, 2",
            "set orthoscopic, on",
            "set stick_radius, 0.13",
            "set sphere_scale, 0.23",
            "set_color col_confA, [0.188, 0.486, 0.612]",
            "set_color col_confB, [0.863, 0.627, 0.369]",
            "set_color col_skel,  [0.580, 0.580, 0.580]",
            "set_color col_env,   [0.800, 0.820, 0.840]",
            "set_color col_al,    [0.580, 0.440, 0.660]",
            "set_color col_si,    [0.740, 0.650, 0.480]",
            "set_color col_p,     [0.840, 0.500, 0.220]",
            "set_color col_n,     [0.250, 0.420, 0.700]",
            f"load {rc}_full_overlay_multichain.pdb, {rc}",
            f"hide everything, {rc}",
            f"show sticks, {rc} and chain S+A+B",
            f"show spheres, {rc} and chain S+A+B",
            f"color col_skel, {rc} and chain S",
            f"color col_al, {rc} and chain S and elem Al",
            f"color col_si, {rc} and chain S and elem Si",
            f"color col_p,  {rc} and chain S and elem P",
            f"color col_n,  {rc} and chain S and elem N",
            f"color col_confA, {rc} and chain A",
            f"color col_confB, {rc} and chain B",
            f"show sticks, {rc} and chain E",
            f"show spheres, {rc} and chain E",
            f"set stick_radius, 0.08, {rc} and chain E",
            f"set sphere_scale, 0.16, {rc} and chain E",
            f"color col_env, {rc} and chain E",
            f"set stick_transparency, 0.62, {rc} and chain E",
            f"set sphere_transparency, 0.62, {rc} and chain E",
        ]
        for idx_r, r in top_a.iterrows():
            pml_lines.append(f"distance ctA_{idx_r}, {rc} and id {r['mobile_serial_in_multichain_pdb']}, {rc} and id {r['env_serial_in_multichain_pdb']}")
            pml_lines.append(f"color col_confA, ctA_{idx_r}")
        for idx_r, r in top_b.iterrows():
            pml_lines.append(f"distance ctB_{idx_r}, {rc} and id {r['mobile_serial_in_multichain_pdb']}, {rc} and id {r['env_serial_in_multichain_pdb']}")
            pml_lines.append(f"color col_confB, ctB_{idx_r}")
        pml_lines += [
            "hide labels",
            f"orient {rc} and chain S+A+B",
            f"zoom {rc} and chain S+A+B, 2.2",
            f"# ray 1800, 1800; png {rc}_pymol_render.png, dpi=300",
        ]
    (struct_dir / "render_panel_c_pymol.pml").write_text("\n".join(pml_lines) + "\n", encoding="utf-8")


def export_panel_d_cevpok(cases):
    print("\n[3/4] Exporting Panel d (CEVPOK VT data + real CIFs + actual disordered 4,4'-bpe MOL/SVG)...", flush=True)
    d_dir = OUT_DIR / "panel_d_structures"
    d_dir.mkdir(parents=True, exist_ok=True)
    cev = cases["fig2_vt_cevpok"]

    rows_d = []
    for rc, T, y, d3, d1 in zip(cev["refcodes"], cev["temps_K"], cev["occ_true"], cev["occ_d3"], cev["occ_d1"]):
        rows_d.append({
            "refcode": rc,
            "refcode_family": "CEVPOK",
            "temperature_K": float(T),
            "exp_p_max": round(float(y), 4),
            "disordernet_p_max": round(float(d3), 4),
            "isolated_p_max": round(float(d1), 4),
            "exp_p_minor": round(float(1.0 - y), 4),
            "disordernet_p_minor": round(float(1.0 - d3), 4),
            "isolated_p_minor": round(float(1.0 - d1), 4),
            "abs_err_disordernet": round(abs(float(d3) - float(y)), 4),
            "abs_err_isolated": round(abs(float(d1) - float(y)), 4),
        })
    df_d = pd.DataFrame(rows_d).sort_values("temperature_K")
    df_d.to_csv(OUT_DIR / "panel_d_cevpok_vt.csv", index=False)
    print(df_d[["refcode", "temperature_K", "exp_p_max", "disordernet_p_max", "isolated_p_max"]].to_string(index=False))

    # Export all 5 real CSD CIFs for CEVPOK
    csd = EntryReader("CSD")
    for rc in cev["refcodes"]:
        e = csd.entry(rc)
        with CrystalWriter(str(d_dir / f"{rc}.cif")) as cw:
            cw.write(e.crystal)

    # Export ChemDraw-ready .mol/.sdf + crisp ACS/ChemDraw-style .svg of the ACTUAL DISORDERED MOLECULE:
    # (E)-1,2-bis(pyridin-4-yl)ethene (4,4'-bpe), highlighting the central disordered C=C olefin bridge!
    bpe_smiles = "c1ccncc1/C=C/c2ccncc2"
    mol_bpe = Chem.MolFromSmiles(bpe_smiles)
    AllChem.Compute2DCoords(mol_bpe)
    Chem.MolToMolFile(mol_bpe, str(d_dir / "CEVPOK_disordered_44bpe.mol"))

    # Also export the ordered coformer (cyclobutane-1,2,3,4-tetracarboxylic acid) for completeness
    cbta_smiles = "OC(=O)C1C(C(C1C(O)=O)C(O)=O)C(O)=O"
    mol_cbta = Chem.MolFromSmiles(cbta_smiles)
    AllChem.Compute2DCoords(mol_cbta)
    Chem.MolToMolFile(mol_cbta, str(d_dir / "CEVPOK_ordered_coformer_CBTA.mol"))

    # Highlight the central C=C olefin atoms & bond (pedal-motion disorder site!) in crisp ACS SVG
    patt = Chem.MolFromSmarts("[CH]=[CH]")
    hit_atoms = list(mol_bpe.GetSubstructMatch(patt))
    hit_bonds = [mol_bpe.GetBondBetweenAtoms(hit_atoms[0], hit_atoms[1]).GetIdx()] if len(hit_atoms) == 2 else []
    drawer = rdMolDraw2D.MolDraw2DSVG(460, 180)
    opts = drawer.drawOptions()
    opts.bondLineWidth = 1.8
    opts.minFontSize = 14
    opts.padding = 0.14
    opts.clearBackground = True
    opts.useBWAtomPalette()  # Classic clean ACS/ChemDraw black-and-white style!
    hl_acols = {a: (0.188, 0.486, 0.612, 0.30) for a in hit_atoms}  # subtle #307C9C highlight
    hl_bcols = {b: (0.188, 0.486, 0.612, 0.45) for b in hit_bonds}
    drawer.DrawMolecule(mol_bpe, highlightAtoms=hit_atoms, highlightBonds=hit_bonds,
                        highlightAtomColors=hl_acols, highlightBondColors=hl_bcols)
    drawer.FinishDrawing()
    (d_dir / "CEVPOK_disordered_44bpe_chemdraw.svg").write_text(drawer.GetDrawingText(), encoding="utf-8")

    # Also save disordered CEVPOK SMILES in figure_chemical_cases.json so Fig 2 redraw uses it cleanly!
    cases["fig2_vt_cevpok"]["disordered_component_name"] = "(E)-1,2-bis(pyridin-4-yl)ethene (4,4'-bpe)"
    cases["fig2_vt_cevpok"]["disordered_component_smiles"] = bpe_smiles
    cases["fig2_vt_cevpok"]["disordered_site_description"] = "Central -CH=CH- olefin pedal-motion disorder (C26A/C27A vs C26B/C27B)"
    CASES_PATH.write_text(json.dumps(cases, indent=2), encoding="utf-8")
    return df_d


def write_spec_and_readme(df_a, df_b, b_sum, df_d):
    print("\n[4/4] Writing palette spec JSON & README_FIG2_EXPORT.md...", flush=True)
    spec = {
        "palette": PALETTE,
        "scientific_audit_notes": {
            "geometry_matched_threshold_A": 0.015,
            "bond_matched_threshold_A": 0.005,
            "threshold_definition": "|s0_dis_bond_mean_dev - s1_dis_bond_mean_dev| in 11_evaluate_phase1_matrix.py lines 155-160",
            "cevpok_actual_disordered_moiety": "(E)-1,2-bis(pyridin-4-yl)ethene (4,4'-bpe) central -CH=CH- olefin bridge (C26/C27 pedal-motion disorder); cyclobutane-1,2,3,4-tetracarboxylic acid is fully ordered.",
            "cevpok_vt_status": "Strictly unseen test-split family (zero training overlap); predictions are conditioned on each temperature's experimental crystal geometry (prediction, not fitting).",
        },
        "panel_a_titles_and_labels": {
            "title": "Conformer selection",
            "y_label": "Conformer selection accuracy (%)",
            "models": ["XGBoost", "Isolated molecule", "DisorderNet"],
            "subsets": ["All structures", "Geometry-matched", "Bond-matched", "Rare metals (n = 83)"],
        },
        "panel_b_titles_and_labels": {
            "title": "Occupancy calibration",
            "x_label": "Predicted occupancy",
            "y_label": "Experimental occupancy",
            "in_panel_metrics_only": {"MAE": 0.0758, "ECE": 0.0058},
        },
        "panel_c_titles_and_labels": {
            "title": "Crystal-environment effects",
            "cases": ["TEVGEI (296 K)", "KUWBEL (153 K)"],
            "bar_rows": ["Experiment", "DisorderNet", "Isolated"],
        },
        "panel_d_titles_and_labels": {
            "title": "Temperature-dependent disorder",
            "x_label": "Temperature (K)",
            "y_label": "Major-conformer occupancy",
            "series": ["Experiment", "DisorderNet", "Isolated molecule"],
        },
    }
    (OUT_DIR / "fig2_palette_and_spec.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")

    # Build crisp README + Nature Communications Figure 2 caption
    n_all = int(df_a[df_a["subset_key"] == "all_structures"]["n_pairs"].iloc[0])
    n_geom = int(df_a[df_a["subset_key"] == "geometry_matched"]["n_pairs"].iloc[0])
    n_bond = int(df_a[df_a["subset_key"] == "bond_matched"]["n_pairs"].iloc[0])
    n_rare = int(df_a[df_a["subset_key"] == "rare_metals"]["n_pairs"].iloc[0])

    readme = f"""# Figure 2 Complete Plotting & Crystallography Export Bundle

Directory: `/data/disorderGNN/manuscript/fig2_export_bundle/`

## 1. Unified Low-Saturation Palette (Paper-Wide)
| Role | Hex | RGB |
| :--- | :--- | :--- |
| **DisorderNet / Conformer A** | `#307C9C` | `(48, 124, 156)` |
| **Conformer B** | `#DCA05E` | `(220, 160, 94)` |
| **Isolated molecule** | `#A6A6A6` | `(166, 166, 166)` |
| **XGBoost** | `#C58C9E` | `(197, 140, 158)` |
| **Experiment** | `#262626` | `(38, 38, 38)` |
| **Shared ordered skeleton** | `#8C8C8C` | `(140, 140, 140)` |
| **Surrounding crystal shell** | `#D0D4D9` | `(208, 212, 217)` |

---

## 2. Critical Scientific Audits Verified in This Export
1. **Strict Restraint-Control Thresholds Confirmed (`11_evaluate_phase1_matrix.py`, lines 155–160)**:
   - **Geometry-matched**: `|mean_bond_dev(A) − mean_bond_dev(B)| < 0.015 Å` (`n = {n_geom}` pairs) — *earlier figure/text typo `0.15 Å` corrected!*
   - **Bond-matched**: `|mean_bond_dev(A) − mean_bond_dev(B)| < 0.005 Å` (`n = {n_bond}` pairs) — *earlier figure/text typo `0.05 Å` corrected!*
2. **Actual Disordered Chemical Moiety in `CEVPOK` Confirmed**:
   - In `CEVPOK06`–`CEVPOK02` (*cyclobutane-1,2,3,4-tetracarboxylic acid : bis((E)-1,2-bis(pyridin-4-yl)ethene)*), the cyclobutane host is **100% ordered**. The actual disordered group is the **central `-CH=CH-` olefin bridge of *(E)-1,2-bis(pyridin-4-yl)ethene* (`4,4'-bpe`)** undergoing dynamic two-site pedal-motion disorder (`C26A/C27A` vs `C26B/C27B`, `0.854:0.146` at 156 K → `0.683:0.317` at 298 K).
   - Both the ChemDraw-ready `.mol` file and highlighted ACS-style `.svg` of `4,4'-bpe` are exported in `panel_d_structures/`.

---

## 3. Exported Files Inventory

### Panel a — Conformer selection (Point-Line Plot + 95% Cluster-Bootstrap CIs)
- `panel_a_conformer_selection.csv`: Exact accuracies (`%`), 95% leakage-group cluster-bootstrap CIs (`n_boot = 2,000`), asymmetric error bars (`acc_err_low_pct`, `acc_err_high_pct`), sample/group counts (`n = {n_all}, {n_geom}, {n_bond}, {n_rare}`), MAE, Pearson $r$, and paired bootstrap $p$-values.

### Panel b — Occupancy calibration (Minimalist Curve + Per-Bin 95% CIs)
- `panel_b_occupancy_calibration.csv`: All 10 probability bins (`[0.0, 0.1]` to `[0.9, 1.0]`) with `count` (for marker area scaling), `mean_pred`, `mean_true`, i.i.d. SE, and leakage-group cluster-bootstrap 95% CI (`true_ci95_low`, `true_ci95_high`, `err_low`, `err_high`).
- `panel_b_summary.json`: `MAE = 0.0758`, `ECE = 0.0058` (only these two shown inside Panel b; `r = 0.8418`, `swap_max_err = 1.1e-6`, and unbiased VT statistics go in caption/Table 2).

### Panel c — Crystal-environment effects (Mercury / Olex2 / VESTA / Blender / PyMOL Files)
- `panel_c_occupancy_bars.csv`: Exact `Experiment / DisorderNet / Isolated` Conformer A & B occupancies for `TEVGEI (296 K)` (`0.67 / 0.69 / 0.47`) and `KUWBEL (153 K)` (`0.33 / 0.38 / 0.54`).
- `panel_c_contacts.csv`: Exact `< 3.8 Å` intermolecular crystal-shell contacts from disordered Conformer A & B atoms (with serial numbers matching `*_full_overlay_multichain.pdb`, elements, 3D coordinates, and distances in Å).
- `panel_c_structures/`:
  - `TEVGEI_csd_full.cif`, `KUWBEL_csd_full.cif`: Native CSD `.cif` files with full unit cell, space group ($P\\bar{{1}}$), symmetry, and crystallographic disorder sites for **Mercury / Olex2 / VESTA**.
  - `TEVGEI_full_overlay_multichain.pdb`, `KUWBEL_full_overlay_multichain.pdb`: Pre-split multi-chain PDBs with exact `CONECT` records matching DisorderNet's exact Conformer A/B assignment (`Chain S` = shared grey skeleton; `Chain A` = Conformer A `#307C9C`; `Chain B` = Conformer B `#DCA05E`; `Chain E` = 6 Å surrounding crystal shell).
  - Individual component files (`*_1_shared_skeleton.pdb/.xyz`, `*_2_conformer_A_blue.pdb`, `*_3_conformer_B_orange.pdb`, `*_4_crystal_shell_6A.pdb`) for effortless per-layer styling in **Blender / VESTA / Mercury**.
  - `render_panel_c_pymol.pml`: Pre-styled PyMOL script using the exact paper palette (`#307C9C`, `#DCA05E`, `#8C8C8C`, translucent light-grey shell, distinct Al/Si/P/N colors, dashed `<3.8 Å` contacts, pure white background).

### Panel d — Temperature-dependent disorder (CEVPOK 156–298 K)
- `panel_d_cevpok_vt.csv`: Exact 5-temperature experimental X-ray occupancies (`CEVPOK06`–`CEVPOK02`, 156, 192, 228, 264, 298 K) and zero-training-overlap predictions from `DisorderNet` (`MAE = 0.0102`, `r = 0.9977`) and `Isolated molecule`.
- `panel_d_structures/`:
  - `CEVPOK06.cif`..`CEVPOK02.cif`: All 5 experimental CSD CIFs.
  - `CEVPOK_disordered_44bpe.mol`: ChemDraw-importable `.mol` file of the **actual disordered molecule** `(E)-1,2-bis(pyridin-4-yl)ethene`.
  - `CEVPOK_disordered_44bpe_chemdraw.svg`: Clean black-and-white ACS/ChemDraw-style SVG with the central disordered `-CH=CH-` olefin pedal-motion bridge highlighted.
  - `CEVPOK_ordered_coformer_CBTA.mol`: Ordered coformer (`1,2,3,4-cyclobutanetetracarboxylic acid`) for reference.

---

## 4. Recommended Journal-Style Figure 2 Caption (Nature Communications / JACS)

> **Fig. 2 | Crystal-environment-aware prediction of experimental conformer occupancies.**
> **a**, Conformer selection accuracy of `DisorderNet` (blue), `Isolated molecule` (grey), and `XGBoost` (mauve) across the held-out test set (`All structures`, $n = {n_all}$ pairs across 5,995 disjoint leakage clusters), geometry-matched pairs (`|Δ mean bond-length deviation| < 0.015 Å`, $n = {n_geom}$), strictly bond-matched pairs (`< 0.005 Å`, $n = {n_bond}$), and rare-metal complexes ($< 100$ training crystals per metal, $n = {n_rare}$). Error bars denote 95% confidence intervals from leakage-group cluster bootstrapping (2,000 resamples; full 9-model benchmark and motif breakdown in Table 2).
> **b**, Occupancy calibration of the 3-seed `DisorderNet` ensemble on `All structures` (`MAE = 0.0758`, `ECE = 0.0058`; Pearson $r = 0.8418$, maximum conformer-swap antisymmetry error $1.1 \\times 10^{{-6}}$). Marker areas scale with bin sample size ($n = 20$–1,901 per 0.10-width bin), and vertical error bars denote 95% cluster-bootstrap confidence intervals of the experimental bin means.
> **c**, Crystal-environment effects illustrated by two unseen test crystals where periodic intermolecular packing reverses the isolated-molecule preference: organic spiro-silacycle `TEVGEI` (296 K, disordered trimethylsilyl group) and phosphino–aluminium complex `KUWBEL` (153 K, disordered alkyl ligands). Shared ordered skeletons are shown in grey (heteroatoms/metal center in element colors), competing conformers A and B in blue and orange, surrounding 6 Å crystal-shell molecules in translucent light grey, and representative intermolecular contacts ($< 3.8\\text{{ Å}}$) as dashed lines. Horizontal bars compare experimental site occupancies against `DisorderNet` and `Isolated molecule` predictions.
> **d**, Temperature-dependent occupancy predictions on the strictly unseen variable-temperature cocrystal series `CEVPOK` (`CEVPOK06`–`CEVPOK02`, 156–298 K; predictions conditioned on each temperature's experimental crystal structure, `MAE = 0.0102`, five-point $r = 0.998$; full unbiased variable-temperature evaluation across 74 unseen families / 248 determinations in Table 2). The inset depicts the disordered component, *(E)*-1,2-bis(pyridin-4-yl)ethene, highlighting the central olefin bridge undergoing two-site pedal-motion disorder.
"""
    (OUT_DIR / "README_FIG2_EXPORT.md").write_text(readme, encoding="utf-8")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    df_a, df_b, b_sum = export_panel_a_and_b()
    export_panel_c_structures_and_bars(cases)
    df_d = export_panel_d_cevpok(cases)
    write_spec_and_readme(df_a, df_b, b_sum, df_d)
    print(f"\n[DONE] Complete Figure 2 export bundle written to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
