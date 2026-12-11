#!/usr/bin/env python3
"""
Generate Supplementary Figures 6–10 (Publication-grade Arial, Nature Communications palette, 300 DPI PNG + vector PDF):
  - Supplementary Fig. 6: Construction of conformational selection benchmarks (tiers, real MMFF94 overlay, RMSD distributions)
  - Supplementary Fig. 7: Conformational selection across chemical environments (4 axes x Top-1/AUROC/EnvAcc + controls)
  - Supplementary Fig. 8: Conformational selectivity in pharmaceutical and supramolecular crystals (all 6 hosts, 58 environments + RDKit 2D structures)
  - Supplementary Fig. 9: Contact sensitivity and collective packing (uncontrolled vs equal-atom vs equal-contact, polar/random/arom, additivity)
  - Supplementary Fig. 10: Crystal packing variability and fixed-template prediction (4-axis Chamfer, min vs median, CS-4a/4b)

Outputs saved in /data/disorderGNN/manuscript/si_figures/
"""

import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd
from PIL import Image
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import rdMolDraw2D

ROOT = Path("/data/disorderGNN")
OUT = ROOT / "manuscript/si_figures"
OUT.mkdir(parents=True, exist_ok=True)
CS = ROOT / "phase3/crystalswitch_bench"

TEAL = "#307C9C"
SKY = "#83ADC3"
AMBER = "#DCA05E"
SAND = "#B9A07D"
SAGE = "#58A68E"
CORAL = "#C96A5B"
SLATE = "#7A8694"
LIGHT_GREY = "#C7CFD6"
DARK = "#222222"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8.0,
    "axes.labelsize": 8.2,
    "axes.titlesize": 8.5,
    "axes.titleweight": "bold",
    "xtick.labelsize": 7.3,
    "ytick.labelsize": 7.3,
    "legend.fontsize": 7.0,
    "axes.linewidth": 0.75,
    "axes.edgecolor": "#333333",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "mathtext.fontset": "dejavusans",
})


def panel_label(ax, letter, x=-0.14, y=1.08):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10.5, fontweight="bold",
            va="top", ha="left", color="#111111")


def save_fig(fig, stem):
    fig.savefig(OUT / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[Saved] {OUT / (stem + '.png')}", flush=True)


def pca_project_multi(arrays):
    pts = np.vstack(arrays)
    c = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    basis = vt[:2]
    return [(a - c) @ basis.T for a in arrays]


# =============================================================================
# SUPPLEMENTARY FIG. 6: Construction of conformational selection benchmarks
# =============================================================================
def make_fig_s6():
    fams = pd.read_parquet(CS / "cs_ordered_families.parquet")
    sw_fams = fams[fams["is_switching"].astype(bool)].reset_index(drop=True)
    mmff_df = pd.read_parquet(CS / "cs3b_expanded_mmff_scored.parquet")
    og = np.load(CS / "cs_ordered_graphs.npz", allow_pickle=False)

    fig = plt.figure(figsize=(7.5, 5.2))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.0, 1.05], hspace=0.45, wspace=0.32)

    # Panel a: Three-tier benchmark overview bars (families + environments)
    ax_a = fig.add_subplot(gs[0, 0])
    tiers = ["CS-2: Known\nconformers", "CS-3a: Cross-env.\nblind templates", "CS-3b: De novo\nRDKit-MMFF94"]
    n_fams = [288, 118, 121]
    n_envs = [1620, 831, 694]
    y = np.arange(3)[::-1]
    ax_a.barh(y + 0.17, n_fams, height=0.30, color=TEAL, label="Unseen families")
    ax_a.barh(y - 0.17, [e / 5.0 for e in n_envs], height=0.30, color=AMBER, label="Crystal envs ($\\div 5$)")
    for yi, nf, ne in zip(y, n_fams, n_envs):
        ax_a.text(nf + 6, yi + 0.17, f"{nf}", va="center", fontsize=6.9, color=TEAL, fontweight="bold")
        ax_a.text(ne / 5.0 + 6, yi - 0.17, f"{ne:,}", va="center", fontsize=6.9, color="#9C6525", fontweight="bold")
    ax_a.set_yticks(y); ax_a.set_yticklabels(tiers, fontsize=7.2)
    ax_a.set_xlim(0, 395)
    ax_a.set_xlabel("Count (families; environments scaled $\\div 5$)")
    ax_a.set_title("Three progressive evaluation tiers", loc="left")
    ax_a.legend(frameon=False, loc="lower right", fontsize=6.7)
    ax_a.grid(axis="x", linestyle=":", alpha=0.35)
    panel_label(ax_a, "a", x=-0.28, y=1.10)

    # Panel b: Real overlay of experimental vs de novo RDKit-MMFF94 conformers (fam_id=151 Piroxicam or clean organic)
    ax_b = fig.add_subplot(gs[0, 1])
    # Pick a clean switching family with valid MMFF templates and low MMFF RMSD
    cand_fams = sw_fams[sw_fams["has_cs3b_mmff"].astype(bool) & (sw_fams["n_heavy"] >= 16) & (sw_fams["n_heavy"] <= 26) & (sw_fams["mmff_rmsd_A"] < 0.45) & (sw_fams["mmff_rmsd_B"] < 0.45)]
    row_ex = cand_fams.iloc[0] if len(cand_fams) else sw_fams[sw_fams["has_cs3b_mmff"].astype(bool)].iloc[0]
    fi = int(row_ex["fam_id"])
    h0, h1 = int(og["fam_hz_ptr"][fi]), int(og["fam_hz_ptr"][fi + 1])
    c0, c1 = int(og["fam_cov_ptr"][fi]), int(og["fam_cov_ptr"][fi + 1])
    core_m = og["fam_core"][h0:h1].astype(bool)
    pA, pB, mA, mB = og["fam_posA"][h0:h1], og["fam_posB"][h0:h1], og["fam_mmffA"][h0:h1], og["fam_mmffB"][h0:h1]
    cu, cv = og["fam_cu"][c0:c1], og["fam_cv"][c0:c1]
    qA, qB, qmA, qmB = pca_project_multi([pA, pB, mA, mB])
    for u, v in zip(cu, cv):
        if core_m[u] and core_m[v]:
            ax_b.plot([qA[u, 0], qA[v, 0]], [qA[u, 1], qA[v, 1]], color="#4A5568", lw=1.6, zorder=2)
        else:
            ax_b.plot([qA[u, 0], qA[v, 0]], [qA[u, 1], qA[v, 1]], color=TEAL, lw=1.5, zorder=3)
            ax_b.plot([qB[u, 0], qB[v, 0]], [qB[u, 1], qB[v, 1]], color=AMBER, lw=1.5, zorder=3)
            ax_b.plot([qmA[u, 0], qmA[v, 0]], [qmA[u, 1], qmA[v, 1]], color=TEAL, lw=1.1, ls="--", alpha=0.8, zorder=4)
            ax_b.plot([qmB[u, 0], qmB[v, 0]], [qmB[u, 1], qmB[v, 1]], color=AMBER, lw=1.1, ls="--", alpha=0.8, zorder=4)
    ax_b.scatter(qA[core_m, 0], qA[core_m, 1], s=18, color="#4A5568", zorder=5)
    ax_b.scatter(qA[~core_m, 0], qA[~core_m, 1], s=24, color=TEAL, edgecolor="white", lw=0.4, zorder=6, label="Exp. A")
    ax_b.scatter(qB[~core_m, 0], qB[~core_m, 1], s=24, color=AMBER, edgecolor="white", lw=0.4, zorder=6, label="Exp. B")
    ax_b.scatter(qmA[~core_m, 0], qmA[~core_m, 1], s=22, facecolors="none", edgecolors=TEAL, lw=0.9, zorder=7, label="MMFF A")
    ax_b.scatter(qmB[~core_m, 0], qmB[~core_m, 1], s=22, facecolors="none", edgecolors=AMBER, lw=0.9, zorder=7, label="MMFF B")
    ax_b.set_aspect("equal", adjustable="datalim")
    ys_b = np.concatenate([qA[:, 1], qB[:, 1]])
    ax_b.set_ylim(ys_b.min() - 1.4, ys_b.max() + 2.2)
    ax_b.set_xticks([]); ax_b.set_yticks([])
    for sp in ax_b.spines.values():
        sp.set_visible(True); sp.set_color("#CCCCCC"); sp.set_linewidth(0.6)
    ax_b.set_title(f"Exp. vs MMFF94 overlay ({row_ex['host_key']})", loc="left", fontsize=7.6)
    ax_b.legend(frameon=False, loc="lower right", ncol=2, fontsize=6.1, handletextpad=0.3, columnspacing=0.6)
    ax_b.text(0.03, 0.94, f"MMFF RMSD: A={row_ex['mmff_rmsd_A']:.2f} Å, B={row_ex['mmff_rmsd_B']:.2f} Å",
              transform=ax_b.transAxes, fontsize=6.4, va="top", color=DARK)
    panel_label(ax_b, "b", x=-0.10, y=1.10)

    # Panel c: RDKit-MMFF94 RMSD distributions across all 121 CS-3b families
    ax_c = fig.add_subplot(gs[1, 0])
    fam_mm = mmff_df.groupby("fam_id")[["mmff_rmsd_A", "mmff_rmsd_B"]].first()
    rA = fam_mm["mmff_rmsd_A"].to_numpy(float)
    rB = fam_mm["mmff_rmsd_B"].to_numpy(float)
    bins = np.linspace(0, 1.35, 24)
    ax_c.hist(rA, bins=bins, alpha=0.62, color=TEAL, label=f"State A (med. {np.median(rA):.3f} Å)")
    ax_c.hist(rB, bins=bins, alpha=0.55, color=AMBER, label=f"State B (med. {np.median(rB):.3f} Å)")
    ax_c.axvline(np.median(rA), color=TEAL, ls="--", lw=1.0)
    ax_c.axvline(np.median(rB), color="#B57933", ls="--", lw=1.0)
    ax_c.set_xlabel("De novo MMFF94 vs experimental conformer RMSD (Å)")
    ax_c.set_ylabel("Number of families ($n = 121$)")
    ax_c.set_title("De novo conformer fidelity (CS-3b)", loc="left")
    ax_c.legend(frameon=False, loc="upper right", fontsize=6.7)
    ax_c.grid(axis="y", linestyle=":", alpha=0.35)
    panel_label(ax_c, "c", x=-0.18, y=1.09)

    # Panel d: Inter-conformer flexible-region RMSD vs core RMSD across all 288 families
    ax_d = fig.add_subplot(gs[1, 1])
    ax_cols = {"counterion_swap": TEAL, "solvate_swap": SAGE, "cocrystal_swap": AMBER, "metal_partner_swap": CORAL}
    ax_lbls = {"counterion_swap": "Counterion (99)", "solvate_swap": "Solvate (41)", "cocrystal_swap": "Cocrystal (86)", "metal_partner_swap": "Metal-partner (62)"}
    for axk, col in ax_cols.items():
        sub = sw_fams[sw_fams["axis"] == axk]
        ax_d.scatter(sub["core_rmsd"], sub["flex_rmsd"], s=16, alpha=0.78, color=col, edgecolor="white", lw=0.3, label=ax_lbls[axk])
    ax_d.axvline(0.35, color="#888888", ls="--", lw=0.8)
    ax_d.set_xlim(0, 0.40)
    ax_d.set_xlabel("Rigid-core alignment RMSD (Å)")
    ax_d.set_ylabel("Flexible-region conformer RMSD (Å)")
    ax_d.set_title("Core alignment vs conformational shift ($n = 288$)", loc="left")
    ax_d.legend(frameon=False, loc="upper right", fontsize=6.4)
    ax_d.grid(linestyle=":", alpha=0.35)
    panel_label(ax_d, "d", x=-0.18, y=1.09)

    save_fig(fig, "FigS6_cs_benchmarks")


# =============================================================================
# SUPPLEMENTARY FIG. 7: Conformational selection across 4 chemical axes + controls
# =============================================================================
def make_fig_s7():
    cs_eval = json.loads((CS / "crystalswitch_eval_report.json").read_text())
    cs3b_rep = json.loads((CS / "cs3b_expanded_and_cases_report.json").read_text())
    ns_df = pd.read_csv(ROOT / "manuscript/fig3_export_bundle/panel_b_nonswitching_controls.csv")

    axes_keys = ["counterion_swap", "solvate_swap", "cocrystal_swap", "metal_partner_swap"]
    axes_lbls = ["Counterion", "Solvate", "Cocrystal", "Metal-partner"]
    methods = [("D3", "DisorderNet", TEAL), ("Steric_VdW_Energy", "vdW steric", AMBER), ("Steric_minDist", "MinDist steric", SAND), ("D1_isolated", "Isolated (D1)", SLATE)]

    fig, axs = plt.subplots(2, 2, figsize=(7.5, 5.6))
    fig.subplots_adjust(hspace=0.40, wspace=0.28)
    x = np.arange(4)
    w = 0.19

    # a: CS-2 Top-1 by axis
    ax = axs[0, 0]
    for mi, (mk, ml, col) in enumerate(methods):
        vals = [100 * cs_eval["tier_A_CS2_by_axis"][ak][mk]["top1"] for ak in axes_keys]
        ax.bar(x + (mi - 1.5) * w, vals, width=w, color=col, label=ml)
    ax.axhline(50.0, color="#888888", ls="--", lw=0.75)
    ax.set_xticks(x); ax.set_xticklabels(axes_lbls, fontsize=7.0)
    ax.set_ylim(40, 108); ax.set_ylabel("Top-1 ranking accuracy (%)")
    ax.set_title("CS-2 known conformers (288 families)", loc="left")
    ax.grid(axis="y", linestyle=":", alpha=0.35)
    panel_label(ax, "a", x=-0.16, y=1.08)

    # b: CS-3b De novo MMFF94 Top-1 by axis
    ax = axs[0, 1]
    for mi, (mk, ml, col) in enumerate(methods[:3]):
        vals = [100 * cs3b_rep["by_axis"][ak][mk]["top1"] for ak in axes_keys]
        ax.bar(x + (mi - 1.0) * 0.24, vals, width=0.24, color=col, label=ml)
    ax.axhline(50.0, color="#888888", ls="--", lw=0.75)
    ax.set_xticks(x); ax.set_xticklabels(axes_lbls, fontsize=7.0)
    ax.set_ylim(40, 105); ax.set_ylabel("Top-1 ranking accuracy (%)")
    ax.set_title("CS-3b de novo MMFF94 (121 families)", loc="left")
    ax.grid(axis="y", linestyle=":", alpha=0.35)
    panel_label(ax, "b", x=-0.16, y=1.08)

    # c: CS-3b Single-environment accuracy & AUROC (DisorderNet vs vdW vs MinDist)
    ax = axs[1, 0]
    for mi, (mk, ml, col) in enumerate(methods[:3]):
        vals = [100 * cs3b_rep["by_axis"][ak][mk]["env_acc"] for ak in axes_keys]
        ax.bar(x + (mi - 1.0) * 0.24, vals, width=0.24, color=col, label=ml)
    ax.axhline(50.0, color="#888888", ls="--", lw=0.75)
    ax.set_xticks(x); ax.set_xticklabels(axes_lbls, fontsize=7.0)
    ax.set_ylim(45, 95); ax.set_ylabel("Single-environment accuracy (%)")
    ax.set_title("CS-3b single-environment accuracy (694 envs)", loc="left")
    ax.grid(axis="y", linestyle=":", alpha=0.35)
    panel_label(ax, "c", x=-0.16, y=1.08)

    # d: Non-switching control FPR vs correct-conformer recognition (including vdW!)
    ax = axs[1, 1]
    ctrl_methods = ["DisorderNet\n(|S|>0)", "DisorderNet\n(|S|>0.3)", "vdW steric\n(overall)", "MinDist\n(overall)"]
    fprs = [10.78, 1.96, 7.84, 27.45]
    env_accs = [87.92, 87.92, 69.35, 67.34]  # check exact MinDist env_acc below
    # Read exact expanded non-switching report for exact env_acc!
    ns_rep = json.loads((CS / "cs_nonswitching_controls_report.json").read_text())["overall_nonswitching_controls"]
    env_accs = [
        100 * ns_rep["D3_consistent_env_acc"],
        100 * ns_rep["D3_consistent_env_acc"],
        100 * ns_rep["Steric_VdW_consistent_env_acc"],
        100 * ns_rep["Steric_minDist_consistent_env_acc"],
    ]
    fprs = [
        100 * ns_rep["D3_false_reversal_rate"],
        100 * ns_rep["D3_strong_false_reversal_rate_0p3"],
        100 * ns_rep["Steric_VdW_false_reversal_rate"],
        100 * ns_rep["Steric_minDist_false_reversal_rate"],
    ]
    xd = np.arange(4)
    ax.bar(xd - 0.18, fprs, width=0.34, color=CORAL, label="False-reversal rate (↓ better)")
    ax.bar(xd + 0.18, env_accs, width=0.34, color=TEAL, label="Correct-conformer env. acc. (↑ better)")
    for xi, fp, ea in zip(xd, fprs, env_accs):
        ax.text(xi - 0.18, fp + 1.5, f"{fp:.1f}%", ha="center", va="bottom", fontsize=6.3, color=CORAL, fontweight="bold")
        ax.text(xi + 0.18, ea + 1.5, f"{ea:.1f}%", ha="center", va="bottom", fontsize=6.3, color=TEAL, fontweight="bold")
    ax.set_xticks(xd); ax.set_xticklabels(ctrl_methods, fontsize=6.6)
    ax.set_ylim(0, 118); ax.set_ylabel("Percentage (%)")
    ax.set_title("Non-switching controls (102 families, 447 envs)", loc="left")
    ax.legend(frameon=False, loc="upper left", fontsize=6.4)
    ax.grid(axis="y", linestyle=":", alpha=0.35)
    panel_label(ax, "d", x=-0.16, y=1.08)

    h7, l7 = axs[0, 0].get_legend_handles_labels()
    fig.legend(h7, l7, loc="upper center", bbox_to_anchor=(0.50, 0.995), ncol=4, frameon=False, fontsize=7.1)
    save_fig(fig, "FigS7_cs_by_axis")
    return {"nonswitch_env_acc": env_accs, "nonswitch_fpr": fprs}


# =============================================================================
# SUPPLEMENTARY FIG. 8: Six pharmaceutical & supramolecular hosts (58 crystals + RDKit 2D structures)
# =============================================================================
def draw_2d_mol_png(smiles: str, highlight_smarts: str = None, size=(420, 200)):
    mol = Chem.MolFromSmiles(smiles)
    AllChem.Compute2DCoords(mol)
    hl_atoms = []
    if highlight_smarts:
        pat = Chem.MolFromSmarts(highlight_smarts)
        if pat is not None:
            m = mol.GetSubstructMatch(pat)
            if m:
                hl_atoms = list(m)
    drawer = rdMolDraw2D.MolDraw2DCairo(size[0], size[1])
    opts = drawer.drawOptions()
    opts.bondLineWidth = 1.6
    opts.padding = 0.08
    opts.setBackgroundColour((1.0, 1.0, 1.0, 1.0))
    hl_cols = {a: (0.19, 0.49, 0.61, 0.35) for a in hl_atoms}
    drawer.DrawMolecule(mol, highlightAtoms=hl_atoms, highlightAtomColors=hl_cols)
    drawer.FinishDrawing()
    return np.asarray(Image.open(io.BytesIO(drawer.GetDrawingText())))


def make_fig_s8():
    cs3b = json.loads((CS / "cs3b_expanded_and_cases_report.json").read_text())
    host_specs = {
        40: ("Norfloxacinium salts (10/10)", "Counterion swap | 9/10 cross-env.",
             "CCN1C=C(C(=O)O)C(=O)c2cc(F)c(N3CC[NH2+]CC3)cc21", "CCn"),
        58: ("Brucinium salts (10/10)", "Counterion swap | 9/10 cross-env.",
             "COc1cc2c(cc1OC)N1C(=O)C[C@H]3[C@@H]4CC=C5[C@@H]6C[C@H](C4)[C@@]2(CCN6C5)[C@@H]13", "COc"),
        104: ("Cholic acid solvates (9/9)", "Solvate swap | 9/9 cross-env.",
              "C[C@H](CCC(=O)O)[C@H]1CC[C@@H]2[C@@]1([C@H](C[C@H]3[C@H]2[C@@H](C[C@H]4[C@@]3(CC[C@H](C4)O)C)O)O)C", "CCC(=O)O"),
        109: ("Sulfaguanidine solvates (9/9)", "Solvate swap | 8/9 cross-env.",
              "Nc1ccc(S(=O)(=O)NC(=N)N)cc1", "NC(=N)N"),
        148: ("Meloxicam cocrystals (10/10)", "Cocrystal swap | 9/10 cross-env.",
              "Cc1cnc(NC(=O)C2=C(O)c3ccccc3S(=O)(=O)N2C)s1", "C(=O)Nc1nccs1"),
        151: ("Piroxicam cocrystals (10/10)", "Cocrystal swap | 10/10 cross-env.",
              "CN1C(=C(O)c2ccccc2S1(=O)=O)C(=O)Nc1ccccn1", "C(=O)Nc1ccccn1"),
    }

    fig = plt.figure(figsize=(7.6, 8.2))
    outer = GridSpec(2, 3, figure=fig, hspace=0.30, wspace=0.25, top=0.93, bottom=0.06, left=0.07, right=0.98)

    for idx, sc in enumerate(cs3b["showcase_case_studies"]):
        fid = sc["fam_id"]
        title, sub_lbl, smi, hl = host_specs[fid]
        inner = outer[idx // 3, idx % 3].subgridspec(2, 1, height_ratios=[0.78, 1.55], hspace=0.06)

        # Top: RDKit 2D chemical structure
        ax_m = fig.add_subplot(inner[0])
        img = draw_2d_mol_png(smi, hl, size=(460, 195))
        ax_m.imshow(img)
        ax_m.set_xticks([]); ax_m.set_yticks([])
        for sp in ax_m.spines.values():
            sp.set_visible(False)
        ax_m.set_title(title, fontsize=7.6, pad=2, loc="left")
        ax_m.text(0.0, -0.02, sub_lbl, transform=ax_m.transAxes, fontsize=6.4, color="#555555", va="top")
        panel_label(ax_m, chr(ord("a") + idx), x=-0.10, y=1.18)

        # Bottom: Horizontal bar/lollipop per crystal refcode (all 58 labeled!)
        ax_s = fig.add_subplot(inner[1])
        envs = sorted(sc["environments"], key=lambda e: e["S_D3_blind"])
        ys = np.arange(len(envs))
        scores = [e["S_D3_blind"] for e in envs]
        rcs = [e["refcode"] for e in envs]
        for yi, e in enumerate(envs):
            is_A = (e["true_state"] == "A")
            col = TEAL if is_A else AMBER
            is_blind = bool(e.get("cs3a_blind", False))
            ax_s.hlines(yi, 0, e["S_D3_blind"], color=col, lw=1.4, alpha=0.75)
            if is_blind:
                ax_s.scatter([e["S_D3_blind"]], [yi], s=26, color=col, edgecolor="white", lw=0.4, zorder=5)
            else:
                ax_s.scatter([e["S_D3_blind"]], [yi], s=28, marker="D", facecolors="white", edgecolors=col, lw=1.1, zorder=5)
        ax_s.axvline(0.0, color=DARK, ls="--", lw=0.75)
        ax_s.set_yticks(ys); ax_s.set_yticklabels(rcs, fontsize=6.2)
        lim = max(1.6, max(abs(s) for s in scores) * 1.18)
        ax_s.set_xlim(-lim, lim)
        ax_s.set_xlabel("DisorderNet selectivity $S_{AB}$", fontsize=7.0)
        ax_s.grid(axis="x", linestyle=":", alpha=0.35)
        ax_s.tick_params(axis="x", labelsize=6.5)

    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=TEAL, ms=5.5, label="Observed Conf. A (cross-env. template)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=AMBER, ms=5.5, label="Observed Conf. B (cross-env. template)"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="white", markeredgecolor=DARK, ms=5.0, lw=1.0, label="Singleton minority state (exp. template, 4/58)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, 0.99), ncol=3, frameon=False, fontsize=6.8)
    save_fig(fig, "FigS8_six_host_showcases")


# =============================================================================
# SUPPLEMENTARY FIG. 9: Contact sensitivity and collective packing
# =============================================================================
def make_fig_s9():
    df_ab = pd.read_parquet(CS / "cs_ablation_controls.parquet")
    df_p4a = pd.read_csv(ROOT / "manuscript/fig4_export_bundle/panel_a_crystal_contact_sensitivity.csv")

    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.5))
    fig.subplots_adjust(hspace=0.40, wspace=0.32)

    # a: Direct-partner share under Uncontrolled vs Equal-atom vs Equal-contact
    ax = axes[0, 0]
    axes_order = ["All", "Solvate", "Counterion", "Cocrystal", "Metal"]
    unctrl = [48.0, 32.2, 51.6, 48.5, 52.1]
    eq_atom = [57.5, 55.2, 56.2, 54.0, 67.2]
    eq_cnt = [54.9, 52.8, 53.5, 52.9, 62.0]
    xa = np.arange(5); w = 0.25
    ax.bar(xa - w, unctrl, width=w, color=LIGHT_GREY, edgecolor="#666666", lw=0.4, label="Uncontrolled whole group")
    ax.bar(xa, eq_atom, width=w, color=SKY, label="Equal-atom count")
    ax.bar(xa + w, eq_cnt, width=w, color=TEAL, label="Equal-contact count (<4.5 Å)")
    ax.axhline(50.0, color=DARK, ls="--", lw=0.75)
    ax.set_xticks(xa); ax.set_xticklabels(axes_order, fontsize=7.0)
    ax.set_ylim(20, 75); ax.set_ylabel("Direct-partner share of sensitivity (%)")
    ax.set_title("Atom-count vs contact-count control", loc="left")
    ax.legend(frameon=False, loc="upper left", fontsize=6.4)
    ax.grid(axis="y", linestyle=":", alpha=0.35)
    panel_label(ax, "a", x=-0.16, y=1.08)

    # b: Polar vs Random vs Aromatic equal-contact sensitivity across axes (with 95% CIs)
    ax = axes[0, 1]
    g_order = ["ALL", "solvate_swap", "counterion_swap", "cocrystal_swap", "metal_partner_swap"]
    g_lbls = ["All\n(895)", "Solvate\n(154)", "Counterion\n(319)", "Cocrystal\n(320)", "Metal\n(102)"]
    for ci, (ck, cl, col) in enumerate([("polar", "Polar", TEAL), ("random", "Random", SLATE), ("aromatic", "Aromatic", SAGE)]):
        sub = df_p4a[df_p4a["contact_key"] == ck].set_index("group_key")
        ys = [sub.loc[g, "mean_abs_dS"] for g in g_order]
        lo = [sub.loc[g, "err_low"] for g in g_order]
        hi = [sub.loc[g, "err_high"] for g in g_order]
        ax.errorbar(np.arange(5) + (ci - 1) * 0.22, ys, yerr=[lo, hi], fmt="o", color=col, ms=4.5, lw=1.1, capsize=2.2, label=cl)
    ax.set_xticks(np.arange(5)); ax.set_xticklabels(g_lbls, fontsize=6.7)
    ax.set_ylabel("Equal-contact sensitivity $|\\Delta S_{AB}|$")
    ax.set_ylim(0, 0.27)
    ax.set_title("Chemical contact hierarchy (95% CI)", loc="left")
    ax.legend(frameon=False, loc="upper left", fontsize=6.6)
    ax.grid(axis="y", linestyle=":", alpha=0.35)
    panel_label(ax, "b", x=-0.16, y=1.08)

    # c: Direct-partner vs Collective host-packing sensitivity across all 1,620 switching envs
    ax = axes[1, 0]
    d_dir = np.abs(df_ab["ds_dir_full"].to_numpy(float))
    d_pak = np.abs(df_ab["ds_pak_full"].to_numpy(float))
    ax.scatter(d_dir, d_pak, s=8, alpha=0.35, color=TEAL, edgecolors="none")
    ax.plot([0, 4.5], [0, 4.5], color=DARK, ls="--", lw=0.8)
    # Highlight ENEKOA (1.37 vs 0.11) and BOKROM (0.11 vs 2.65)
    ax.scatter([1.371], [0.110], s=42, color=CORAL, edgecolor="white", lw=0.6, zorder=6)
    ax.annotate("Norfloxacin\n(ENEKOA)", xy=(1.371, 0.110), xytext=(2.1, 0.45), fontsize=6.6, color=CORAL,
                arrowprops=dict(arrowstyle="->", color=CORAL, lw=0.8))
    ax.scatter([0.106], [2.646], s=42, color=AMBER, edgecolor="white", lw=0.6, zorder=6)
    ax.annotate("Sulfaguanidine\n(BOKROM)", xy=(0.106, 2.646), xytext=(1.1, 3.3), fontsize=6.6, color="#9C6525",
                arrowprops=dict(arrowstyle="->", color="#9C6525", lw=0.8))
    ax.set_xlim(0, 4.3); ax.set_ylim(0, 4.3)
    ax.set_xlabel("Direct-partner removal $|\\Delta S_{\\mathrm{direct}}|$")
    ax.set_ylabel("Host-packing removal $|\\Delta S_{\\mathrm{packing}}|$")
    ax.set_title("Direct vs collective spectrum ($n = 1,620$)", loc="left")
    ax.grid(linestyle=":", alpha=0.3)
    panel_label(ax, "c", x=-0.16, y=1.08)

    # d: Joint additivity scatter (ds_dir + ds_pak vs ds_joint, r = 0.9942)
    ax = axes[1, 1]
    s_sum = df_ab["ds_dir_full"].to_numpy(float) + df_ab["ds_pak_full"].to_numpy(float)
    s_jnt = df_ab["ds_joint"].to_numpy(float)
    r_add = float(np.corrcoef(s_sum, s_jnt)[0, 1])
    ax.scatter(s_sum, s_jnt, s=8, alpha=0.32, color=SAGE, edgecolors="none")
    lim = 4.8
    ax.plot([-lim, lim], [-lim, lim], color=DARK, ls="--", lw=0.85)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xlabel("Sum of separate removals $\\Delta S_{\\mathrm{direct}} + \\Delta S_{\\mathrm{packing}}$")
    ax.set_ylabel("Joint removal $\\Delta S_{\\mathrm{both}}$")
    ax.set_title("Additivity of direct and packing shifts", loc="left")
    ax.text(0.06, 0.86, f"Pearson $r = {r_add:.4f}$\n($n = 1,620$ envs)", transform=ax.transAxes,
            fontsize=7.2, bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#D0D7DE"))
    ax.grid(linestyle=":", alpha=0.3)
    panel_label(ax, "d", x=-0.16, y=1.08)

    save_fig(fig, "FigS9_contact_sensitivity")


# =============================================================================
# SUPPLEMENTARY FIG. 10: Crystal packing variability & fixed-template CS-4
# =============================================================================
def make_fig_s10():
    ch = pd.read_csv(ROOT / "manuscript/fig4_export_bundle/panel_d_288families_chamfer_ecdf.csv")
    cs4 = pd.read_csv(ROOT / "manuscript/fig4_export_bundle/panel_b_cs4_table4_reference.csv")

    fig = plt.figure(figsize=(7.5, 5.4))
    gs = GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.32)

    ax_order = ["counterion_swap", "solvate_swap", "cocrystal_swap", "metal_partner_swap"]
    ax_lbls = ["Counterion\n(99)", "Solvate\n(41)", "Cocrystal\n(86)", "Metal\n(62)"]
    ax_cols = [TEAL, SAGE, AMBER, CORAL]

    # a: Chamfer distributions by exchange axis (reproduces Table S10!)
    ax_a = fig.add_subplot(gs[0, 0])
    data_list = [ch[ch["axis"] == k]["packing_chamfer_median_A"].to_numpy(float) for k in ax_order]
    bp = ax_a.boxplot(data_list, positions=np.arange(4), widths=0.45, patch_artist=True, showfliers=False,
                      medianprops=dict(color=DARK, lw=1.4), whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8))
    for patch, col in zip(bp["boxes"], ax_cols):
        patch.set_facecolor(col); patch.set_alpha(0.55); patch.set_edgecolor(DARK); patch.set_linewidth(0.7)
    rng = np.random.default_rng(42)
    for i, (vals, col) in enumerate(zip(data_list, ax_cols)):
        ax_a.scatter(i + rng.uniform(-0.14, 0.14, len(vals)), vals, s=10, color=col, alpha=0.65, edgecolors="none")
    ax_a.axhline(1.0, color=CORAL, ls="--", lw=0.9, label="1.0 Å tolerance boundary")
    ax_a.set_xticks(np.arange(4)); ax_a.set_xticklabels(ax_lbls, fontsize=7.0)
    ax_a.set_ylabel("Family median Packing Chamfer (Å)")
    ax_a.set_title("Packing rearrangement by partner axis", loc="left")
    ax_a.legend(frameon=False, loc="lower right", fontsize=6.6)
    ax_a.grid(axis="y", linestyle=":", alpha=0.35)
    panel_label(ax_a, "a", x=-0.20, y=1.10)

    # b: Family minimum vs family median Chamfer distance (highlighting 17/288 <= 1.0 A!)
    ax_b = fig.add_subplot(gs[0, 1])
    for k, lbl, col in zip(ax_order, ["Counterion", "Solvate", "Cocrystal", "Metal"], ax_cols):
        sub = ch[ch["axis"] == k]
        ax_b.scatter(sub["packing_chamfer_median_A"], sub["packing_chamfer_min_A"], s=18, color=col, alpha=0.75,
                     edgecolor="white", lw=0.3, label=lbl)
    ax_b.axvline(1.0, color="#666666", ls="--", lw=0.8)
    ax_b.axhline(1.0, color=CORAL, ls="--", lw=0.8)
    ax_b.plot([0, 3.3], [0, 3.3], color="#AAAAAA", ls=":", lw=0.8)
    n_min_le1 = int((ch["packing_chamfer_min_A"] <= 1.0).sum())
    n_med_gt1 = int((ch["packing_chamfer_median_A"] > 1.0).sum())
    ax_b.text(0.97, 0.08, f"Median $>1$ Å: {n_med_gt1}/288 (97.2%)\nMin $\\leq 1$ Å: {n_min_le1}/288 (5.9%)",
              transform=ax_b.transAxes, ha="right", fontsize=6.8,
              bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#D0D7DE"))
    ax_b.set_xlim(0, 3.2); ax_b.set_ylim(0, 3.0)
    ax_b.set_xlabel("Family median Packing Chamfer (Å)")
    ax_b.set_ylabel("Family minimum Packing Chamfer (Å)")
    ax_b.set_title("Median vs minimum rearrangement ($n = 288$)", loc="left")
    ax_b.legend(frameon=False, loc="upper left", fontsize=6.4)
    ax_b.grid(linestyle=":", alpha=0.3)
    panel_label(ax_b, "b", x=-0.20, y=1.10)

    # c: Sealed fixed-host CS-4a (1-template) and CS-4b (2-template) partner recommendation
    ax_c = fig.add_subplot(gs[1, :])
    methods_c = ["DisorderNet", "vdW steric", "MinDist steric", "Classical FF", "2D Fingerprint"]
    cs4a_vals = [44.57, 51.09, 42.39, 53.26, 44.38]
    cs4b_vals = [46.93, 52.80, 53.89, 54.51, 57.60]
    xc = np.arange(len(methods_c)); w = 0.34
    ax_c.bar(xc - w/2, cs4a_vals, width=w, color=SKY, label="CS-4a: 1-template fixed host (46 fams, 133 envs)")
    ax_c.bar(xc + w/2, cs4b_vals, width=w, color=TEAL, label="CS-4b: 2-template fixed host (61 fams, 361 envs)")
    ax_c.axhline(50.0, color=CORAL, ls="--", lw=1.0, label="50% random chance")
    for xi, v1, v2 in zip(xc, cs4a_vals, cs4b_vals):
        ax_c.text(xi - w/2, v1 + 1.0, f"{v1:.1f}%", ha="center", va="bottom", fontsize=6.8, color="#3A647A")
        ax_c.text(xi + w/2, v2 + 1.0, f"{v2:.1f}%", ha="center", va="bottom", fontsize=6.8, color=TEAL, fontweight="bold")
    ax_c.set_xticks(xc); ax_c.set_xticklabels(methods_c, fontsize=7.6)
    ax_c.set_ylim(30, 68); ax_c.set_ylabel("Top-1 ranking accuracy (%)")
    ax_c.set_title("Sealed fixed-host prospective partner recommendation (all 3D methods collapse near chance without packing prediction)", loc="left", fontsize=8.0)
    ax_c.legend(frameon=False, loc="upper left", ncol=3, fontsize=6.8)
    ax_c.grid(axis="y", linestyle=":", alpha=0.35)
    panel_label(ax_c, "c", x=-0.08, y=1.10)

    save_fig(fig, "FigS10_packing_and_cs4")

    # Save exact Table S10 stats directly from panel_d_288families_chamfer_ecdf.csv!
    t10 = []
    for k, lbl in [("counterion_swap", "Counterion exchange"), ("solvate_swap", "Solvate exchange"),
                   ("cocrystal_swap", "Cocrystal exchange"), ("metal_partner_swap", "Metal-partner exchange")]:
        sub = ch[ch["axis"] == k]
        t10.append({
            "group": lbl, "n": int(len(sub)),
            "median": round(float(sub["packing_chamfer_median_A"].median()), 3),
            "q25": round(float(sub["packing_chamfer_median_A"].quantile(0.25)), 3),
            "q75": round(float(sub["packing_chamfer_median_A"].quantile(0.75)), 3),
            "med_gt_1": int((sub["packing_chamfer_median_A"] > 1.0).sum()),
            "min_le_1": int((sub["packing_chamfer_min_A"] <= 1.0).sum()),
        })
    t10.append({
        "group": "All families", "n": int(len(ch)),
        "median": round(float(ch["packing_chamfer_median_A"].median()), 3),
        "q25": round(float(ch["packing_chamfer_median_A"].quantile(0.25)), 3),
        "q75": round(float(ch["packing_chamfer_median_A"].quantile(0.75)), 3),
        "med_gt_1": int((ch["packing_chamfer_median_A"] > 1.0).sum()),
        "min_le_1": int((ch["packing_chamfer_min_A"] <= 1.0).sum()),
    })
    return t10


def main():
    make_fig_s6()
    s7_stats = make_fig_s7()
    make_fig_s8()
    make_fig_s9()
    t10 = make_fig_s10()
    (OUT / "si_figs_6_10_stats.json").write_text(json.dumps({"fig_s7": s7_stats, "table_s10_packing": t10}, indent=2))
    print("[DONE] Supplementary Figs. 6–10 generated cleanly.", flush=True)


if __name__ == "__main__":
    main()
