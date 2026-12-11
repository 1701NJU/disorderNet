#!/usr/bin/env python3
"""
Generate Supplementary Figures 1–5 (Publication-grade Arial, Nature Communications palette, 300 DPI PNG + vector PDF):
  - Supplementary Fig. 1: Curation of the crystallographic disorder dataset
  - Supplementary Fig. 2: Chemical and structural diversity of experimental disorder (6 panels a–f)
  - Supplementary Fig. 3: Atom correspondence between alternative crystal configurations (3 alignment modes)
  - Supplementary Fig. 4: Accuracy and consistency of occupancy prediction (density, residuals, 3 seeds, subsets)
  - Supplementary Fig. 5: Temperature-dependent conformational preferences (all 74 unseen families + 8 diverse curves)

Outputs saved in /data/disorderGNN/manuscript/si_figures/
"""

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path("/data/disorderGNN")
OUT = ROOT / "manuscript/si_figures"
OUT.mkdir(parents=True, exist_ok=True)

# Unified Nature Communications muted academic palette (exact match to Main Figs 2–6)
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
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "legend.fontsize": 7.2,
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
    "svg.fonttype": "none",
    "mathtext.fontset": "dejavusans",
})


def panel_label(ax, letter, x=-0.12, y=1.06):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10.5, fontweight="bold",
            va="top", ha="left", color="#111111")


def save_fig(fig, stem):
    fig.savefig(OUT / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[Saved] {OUT / (stem + '.png')}", flush=True)


# =============================================================================
# SUPPLEMENTARY FIG. 1: Curation of the crystallographic disorder dataset
# =============================================================================
def make_fig_s1(v1: pd.DataFrame, core: pd.DataFrame):
    fig = plt.figure(figsize=(7.2, 5.2))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.25, 1.0], width_ratios=[1.2, 1.0],
                  hspace=0.42, wspace=0.35)

    # Panel a: Horizontal log/linear hybrid curation cascade
    ax_a = fig.add_subplot(gs[0, :])
    stages = [
        ("CSD 2025.3 full database", 1413222, "#5D737E", "100.0%"),
        ("3D crystal structures", 1335141, "#6C8EA4", "94.5% (excl. 78,081 no-3D)"),
        ("Reported disorder (all categories)", 394800, SKY, "27.9% (173,155 analysed / 142,854 suppressed / 78,791 unmodelled)"),
        ("Analysed multi-site disorder", 173155, "#4E93B0", "12.3% of CSD"),
        ("Non-polymeric, non-SQUEEZE", 141809, TEAL, "Excl. 13,796 polymeric & 17,550 SQUEEZE"),
        ("Atom-aligned crystals (191,474 asm.)", 126135, "#256680", "121,640 families; 121,012 graphs"),
        ("Single-assembly binary pairs", 74567, AMBER, "59,635 train / 7,504 val / 7,428 test (60,167 disjoint groups)"),
    ]
    y = np.arange(len(stages))[::-1]
    vals = [s[1] for s in stages]
    cols = [s[2] for s in stages]
    ax_a.barh(y, vals, height=0.62, color=cols, edgecolor="white", linewidth=0.5)
    ax_a.set_xscale("log")
    ax_a.set_xlim(1e4, 1.2e8)
    ax_a.set_yticks(y)
    ax_a.set_yticklabels([s[0] for s in stages], fontsize=7.6)
    ax_a.set_xlabel("Number of CSD entries or curated binary pairs (log scale)")
    ax_a.set_title("CSD 2025.3 disorder curation cascade", loc="left", pad=6)
    for yi, (_, cnt, _, note) in zip(y, stages):
        ax_a.text(cnt * 1.15, yi, f"{cnt:,}  ({note})", va="center", ha="left", fontsize=6.9, color=DARK)
    ax_a.grid(axis="x", linestyle=":", alpha=0.35)
    panel_label(ax_a, "a", x=-0.27, y=1.08)

    # Panel b: Composition bars (191,474 assemblies)
    ax_b = fig.add_subplot(gs[1, 0])
    cats = [
        ("Chemistry", [("Organic", 40.81, TEAL), ("Metal–organic", 59.19, AMBER)]),
        ("Site role", [("Host / ligand", 85.69, TEAL), ("Solvent", 14.31, SAGE)]),
        ("Multiplicity", [("2-state", 97.50, TEAL), ("3-state", 2.32, AMBER), ("≥4", 0.17, CORAL)]),
        ("Alignment", [("Anchor", 95.53, TEAL), ("Flip", 3.69, AMBER), ("Iso.", 0.79, CORAL)]),
    ]
    yb = np.arange(len(cats))[::-1]
    for yi, (cname, segs) in zip(yb, cats):
        left = 0.0
        for sname, pct, col in segs:
            ax_b.barh(yi, pct, left=left, height=0.56, color=col, edgecolor="white", linewidth=0.6)
            if pct >= 12.0:
                ax_b.text(left + pct / 2, yi, f"{sname}\n{pct:.1f}%", va="center", ha="center",
                          fontsize=6.5, color="white", fontweight="bold")
            left += pct
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([c[0] for c in cats], fontsize=7.6)
    ax_b.set_xlim(0, 100)
    ax_b.set_xlabel("Share of 191,474 aligned assemblies (%)")
    ax_b.set_title("Assembly stratification", loc="left", pad=6)
    # Compact footnote for minor fractions
    ax_b.text(0.0, -0.32, "Minor shares: 3-state 2.3%, ≥4-state 0.2%; local flip 3.7%, subgraph iso. 0.8%.",
              transform=ax_b.transAxes, fontsize=6.4, color="#555555")
    panel_label(ax_b, "b", x=-0.24, y=1.10)

    # Panel c: Disjoint group split (train / val / test)
    ax_c = fig.add_subplot(gs[1, 1])
    splits = ["Train\n(48,128 grps)", "Validation\n(6,044 grps)", "Test\n(5,995 grps)"]
    org_c = [27475, 3430, 3464]
    met_c = [32160, 4074, 3964]
    xc = np.arange(3)
    ax_c.bar(xc, org_c, width=0.52, color=TEAL, label="Organic", edgecolor="white")
    ax_c.bar(xc, met_c, bottom=org_c, width=0.52, color=AMBER, label="Metal–organic", edgecolor="white")
    for xi, o, m in zip(xc, org_c, met_c):
        ax_c.text(xi, o + m + 1200, f"{o+m:,}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=DARK)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(splits, fontsize=7.0)
    ax_c.set_ylabel("Binary competition pairs")
    ax_c.set_ylim(0, 69000)
    ax_c.set_title("Leak-free connected-group split", loc="left", pad=6)
    ax_c.legend(frameon=False, loc="upper right")
    ax_c.grid(axis="y", linestyle=":", alpha=0.35)
    panel_label(ax_c, "c", x=-0.22, y=1.10)

    save_fig(fig, "FigS1_curation_funnel")


# =============================================================================
# SUPPLEMENTARY FIG. 2: Chemical and structural diversity (6 panels a–f)
# =============================================================================
def make_fig_s2(v1: pd.DataFrame, core: pd.DataFrame):
    fig, axes = plt.subplots(2, 3, figsize=(7.6, 5.2))
    fig.subplots_adjust(hspace=0.44, wspace=0.44)

    # Use full 191,474 assemblies for broad dataset stats & 74,567 core for binary deltaG
    org_mask = v1["is_organic"].astype(bool).to_numpy()
    met_mask = ~org_mask

    # a: Disordered-atom fraction
    ax = axes[0, 0]
    frac = (v1["n_heavy_disordered"] / v1["n_heavy_total"].clip(lower=1)).clip(0, 1).to_numpy()
    bins_a = np.linspace(0, 1.0, 32)
    ax.hist(frac[org_mask], bins=bins_a, density=True, alpha=0.60, color=TEAL, label="Organic", edgecolor="none")
    ax.hist(frac[met_mask], bins=bins_a, density=True, alpha=0.55, color=AMBER, label="Metal–organic", edgecolor="none")
    med_f = float(np.median(frac))
    ax.axvline(med_f, color=DARK, linestyle="--", linewidth=0.9)
    ax.text(med_f + 0.04, ax.get_ylim()[1] * 0.85, f"Med. {med_f:.2f}", fontsize=6.9, color=DARK)
    ax.set_xlabel("Disordered heavy-atom fraction")
    ax.set_ylabel("Density")
    ax.set_title("Disordered-atom fraction", loc="left")
    ax.legend(frameon=False, loc="upper right", fontsize=6.6)
    panel_label(ax, "a", x=-0.18, y=1.10)

    # b: Major-conformer occupancy (74,567 core binary pairs)
    ax = axes[0, 1]
    occ = core["occ_major"].to_numpy(float)
    occ_org = core["is_organic"].astype(bool).to_numpy()
    bins_b = np.linspace(0.50, 0.98, 28)
    ax.hist(occ[occ_org], bins=bins_b, density=True, alpha=0.60, color=TEAL, label="Organic")
    ax.hist(occ[~occ_org], bins=bins_b, density=True, alpha=0.55, color=AMBER, label="Metal–organic")
    med_o = float(np.median(occ))
    ax.axvline(med_o, color=DARK, linestyle="--", linewidth=0.9)
    ax.text(med_o + 0.02, ax.get_ylim()[1] * 0.86, f"Med. {med_o:.3f}", fontsize=6.9, color=DARK)
    ax.set_xlabel("Major-conformer occupancy ($p_{\\mathrm{max}}$)")
    ax.set_ylabel("Density")
    ax.set_title("Major-conformer occupancy", loc="left")
    panel_label(ax, "b", x=-0.18, y=1.10)

    # c: Apparent free-energy difference |Delta G_app| in kJ/mol
    ax = axes[0, 2]
    R_kJ = 8.3144626e-3
    p_maj = np.clip(core["occ_major"].to_numpy(float), 0.5, 0.99)
    T_K = np.clip(core["temperature_K"].fillna(150.0).to_numpy(float), 20.0, 500.0)
    dg_kJ = R_kJ * T_K * np.log(p_maj / (1.0 - p_maj))
    bins_c = np.linspace(0, 6.0, 32)
    ax.hist(dg_kJ[occ_org], bins=bins_c, density=True, alpha=0.60, color=TEAL)
    ax.hist(dg_kJ[~occ_org], bins=bins_c, density=True, alpha=0.55, color=AMBER)
    med_dg = float(np.median(dg_kJ))
    ax.axvline(med_dg, color=DARK, linestyle="--", linewidth=0.9)
    ax.text(med_dg + 0.25, ax.get_ylim()[1] * 0.85, f"Med. {med_dg:.2f}\nkJ mol$^{{-1}}$", fontsize=6.7, color=DARK)
    ax.set_xlabel("$|\\Delta G_{\\mathrm{app}}|$ (kJ mol$^{-1}$)")
    ax.set_ylabel("Density")
    ax.set_title("Apparent free-energy gap", loc="left")
    panel_label(ax, "c", x=-0.18, y=1.10)

    # d: Conformer displacement RMSD (A)
    ax = axes[1, 0]
    rmsd = v1["dis_rmsd_heavy_A"].dropna().clip(0, 4.0).to_numpy(float)
    r_org = v1.loc[v1["dis_rmsd_heavy_A"].notna(), "is_organic"].astype(bool).to_numpy()
    bins_d = np.linspace(0, 3.5, 32)
    ax.hist(rmsd[r_org], bins=bins_d, density=True, alpha=0.60, color=TEAL)
    ax.hist(rmsd[~r_org], bins=bins_d, density=True, alpha=0.55, color=AMBER)
    med_r = float(np.median(rmsd))
    ax.axvline(med_r, color=DARK, linestyle="--", linewidth=0.9)
    ax.text(med_r + 0.12, ax.get_ylim()[1] * 0.85, f"Med. {med_r:.2f} Å", fontsize=6.9, color=DARK)
    ax.set_xlabel("Heavy-atom conformer RMSD (Å)")
    ax.set_ylabel("Density")
    ax.set_title("Conformer displacement", loc="left")
    panel_label(ax, "d", x=-0.18, y=1.10)

    # e: Measurement temperature (K)
    ax = axes[1, 1]
    temps = v1["temperature_K"].dropna().clip(50, 350).to_numpy(float)
    t_org = v1.loc[v1["temperature_K"].notna(), "is_organic"].astype(bool).to_numpy()
    bins_e = np.linspace(75, 325, 34)
    ax.hist(temps[t_org], bins=bins_e, density=True, alpha=0.60, color=TEAL)
    ax.hist(temps[~t_org], bins=bins_e, density=True, alpha=0.55, color=AMBER)
    med_t = float(np.median(temps))
    ax.axvline(med_t, color=DARK, linestyle="--", linewidth=0.9)
    ax.text(med_t + 8, ax.get_ylim()[1] * 0.84, f"Med. {med_t:.0f} K", fontsize=6.9, color=DARK)
    ax.set_xlabel("Measurement temperature $T$ (K)")
    ax.set_ylabel("Density")
    ax.set_title("Measurement temperature", loc="left")
    panel_label(ax, "e", x=-0.18, y=1.10)

    # f: Chemical motifs (top 10 across 191,474 assemblies, stacked organic/metal-organic)
    ax = axes[1, 2]
    pretty_motif = {
        "aromatic_or_ring_fragment": "Aromatic / ring",
        "alkyl_chain": "Alkyl chain",
        "ligand_ring_or_complex": "Ligand ring",
        "cf3_or_fluoro_group": "CF$_3$ / fluoro",
        "solvent_or_small_guest_whole": "Solvent / guest",
        "tbu_or_branched_alkyl": "t-Bu / branched",
        "alkyl_alkoxy_or_functional_chain": "Func. chain",
        "ligand_chain_or_substituent": "Ligand chain",
        "counterion_whole": "Counterion",
        "other_conformational": "Other conf.",
        "cx3_or_haloalkyl": "CX$_3$ / haloalkyl",
    }
    vc = v1["motif"].value_counts().head(10)
    m_keys = vc.index.tolist()[::-1]
    m_org = [int(((v1["motif"] == k) & v1["is_organic"]).sum()) / 1000.0 for k in m_keys]
    m_met = [int(((v1["motif"] == k) & (~v1["is_organic"])).sum()) / 1000.0 for k in m_keys]
    yf = np.arange(len(m_keys))
    ax.barh(yf, m_org, height=0.68, color=TEAL, label="Organic")
    ax.barh(yf, m_met, left=m_org, height=0.68, color=AMBER, label="Metal–organic")
    ax.set_yticks(yf)
    ax.set_yticklabels([pretty_motif.get(k, k) for k in m_keys], fontsize=6.5)
    ax.set_xlabel("Assemblies ($\\times 10^3$)")
    ax.set_title("Chemical motifs", loc="left")
    panel_label(ax, "f", x=-0.34, y=1.10)

    save_fig(fig, "FigS2_dataset_diversity")

    return {
        "v1_n": int(len(v1)),
        "dis_frac_med": round(med_f, 4),
        "dis_frac_iqr": [round(float(np.percentile(frac, 25)), 4), round(float(np.percentile(frac, 75)), 4)],
        "occ_major_med": round(med_o, 4),
        "occ_major_iqr": [round(float(np.percentile(occ, 25)), 4), round(float(np.percentile(occ, 75)), 4)],
        "dg_kJ_med": round(med_dg, 4),
        "dg_kJ_iqr": [round(float(np.percentile(dg_kJ, 25)), 4), round(float(np.percentile(dg_kJ, 75)), 4)],
        "rmsd_A_med": round(med_r, 4),
        "rmsd_A_iqr": [round(float(np.percentile(rmsd, 25)), 4), round(float(np.percentile(rmsd, 75)), 4)],
        "temp_K_med": round(med_t, 1),
        "temp_K_iqr": [round(float(np.percentile(temps, 25)), 1), round(float(np.percentile(temps, 75)), 1)],
    }


# =============================================================================
# SUPPLEMENTARY FIG. 3: Real 3D Atom Correspondence across all 3 alignment modes
# =============================================================================
def pca_project_2d(posA, posB):
    pts = np.vstack([posA, posB])
    c = pts.mean(axis=0)
    P = pts - c
    _, _, vt = np.linalg.svd(P, full_matrices=False)
    # Project onto top 2 principal axes; keep 3rd for depth sorting
    basis = vt[:3]
    pA = (posA - c) @ basis.T
    pB = (posB - c) @ basis.T
    return pA, pB


def make_fig_s3(core: pd.DataFrame):
    from disnet.data import Phase1GraphStore
    store = Phase1GraphStore(str(ROOT / "phase1/graph_cache/phase1_graphs.npz"))
    te = core[core["split"] == "test"].reset_index(drop=True)
    # Load 3-seed D3 predictions on test
    p3 = np.mean([np.load(ROOT / f"phase1/runs/D3/seed_{s}/preds_test.npz")["p_pred"] for s in (42, 123, 2026)], axis=0)
    te["p_d3"] = p3

    # Select 3 clean real crystals (one per alignment stage)
    chosen = []
    specs = [
        ("Stage 1: Anchor-pinned (95.53%)", "AMOMEX_asm0", "anchor_pinned"),
        ("Stage 2: Local symmetry flip (3.69%)", "QITBAY_asm0", "local_flip_r2"),
        ("Stage 3: Subgraph isomorphism (0.79%)", "GOKQIH_asm0", "component_iso"),
    ]
    for title, sid, mode in specs:
        sub = te[te["sample_id"] == sid]
        if len(sub) == 0:
            sub = te[te["alignment_mode"] == mode].head(1)
        chosen.append((title, sub.iloc[0]))

    elem_sym = {6: "C", 7: "N", 8: "O", 9: "F", 15: "P", 16: "S", 17: "Cl", 35: "Br", 53: "I"}
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.15))
    fig.subplots_adjust(wspace=0.14)
    chosen_meta = []

    for ax, (title, row) in zip(axes, chosen):
        gi = int(row["graph_idx"])
        hn0, hn1 = int(store.hnode_ptr[gi]), int(store.hnode_ptr[gi + 1])
        c0, c1 = int(store.cov_ptr[gi]), int(store.cov_ptr[gi + 1])
        hz = store.heavy_z[hn0:hn1]
        hdis = (store.heavy_is_dis[hn0:hn1] | store.heavy_is_moved[hn0:hn1]).astype(bool)
        pos0 = store.heavy_cart0[hn0:hn1].astype(np.float64)
        pos1 = store.heavy_cart1[hn0:hn1].astype(np.float64)
        if bool(row["eval_swap"]):
            posA, posB = pos1, pos0
        else:
            posA, posB = pos0, pos1
        cu, cv = store.cov_u[c0:c1], store.cov_v[c0:c1]

        pA, pB = pca_project_2d(posA, posB)
        disp = np.linalg.norm(posB - posA, axis=-1)

        # Draw covalent bonds for ordered anchor frame
        for u, v in zip(cu, cv):
            if (not hdis[u]) and (not hdis[v]):
                ax.plot([pA[u, 0], pA[v, 0]], [pA[u, 1], pA[v, 1]], color="#4A5568", lw=1.6, zorder=2)
            else:
                ax.plot([pA[u, 0], pA[v, 0]], [pA[u, 1], pA[v, 1]], color=TEAL, lw=1.7, alpha=0.92, zorder=3)
                ax.plot([pB[u, 0], pB[v, 0]], [pB[u, 1], pB[v, 1]], color=AMBER, lw=1.7, alpha=0.88, ls="-", zorder=3)

        # Draw dashed 1-to-1 atom correspondence vectors between matched A and B atoms!
        for i in range(len(hz)):
            if disp[i] > 0.20:
                ax.annotate(
                    "", xy=(pB[i, 0], pB[i, 1]), xytext=(pA[i, 0], pA[i, 1]),
                    arrowprops=dict(arrowstyle="<->", color="#777777", lw=0.75, ls="--", shrinkA=3, shrinkB=3),
                    zorder=4,
                )

        # Draw atoms
        ord_i = np.where(~hdis)[0]
        dis_i = np.where(hdis)[0]
        if len(ord_i):
            ax.scatter(pA[ord_i, 0], pA[ord_i, 1], s=28, color="#55606E", edgecolor="white", lw=0.5, zorder=5, label="Ordered frame")
        ax.scatter(pA[dis_i, 0], pA[dis_i, 1], s=42, color=TEAL, edgecolor="white", lw=0.6, zorder=6, label="Conformer A")
        ax.scatter(pB[dis_i, 0], pB[dis_i, 1], s=42, color=AMBER, edgecolor="white", lw=0.6, zorder=6, label="Conformer B")
        # Label heteroatoms in disordered set
        for i in dis_i:
            sym = elem_sym.get(int(hz[i]), "")
            if sym and sym != "C":
                ax.text(pA[i, 0], pA[i, 1] + 0.25, sym, fontsize=6.4, ha="center", va="bottom", color=TEAL, fontweight="bold", zorder=7)

        ax.set_aspect("equal", adjustable="datalim")
        ax.set_box_aspect(0.78)
        xs = np.concatenate([pA[:, 0], pB[:, 0]])
        ys = np.concatenate([pA[:, 1], pB[:, 1]])
        pad = max(1.0, 0.25 * max(float(np.ptp(xs)), float(np.ptp(ys))))
        ax.set_xlim(xs.min() - pad, xs.max() + pad)
        ax.set_ylim(ys.min() - pad * 1.1, ys.max() + pad * 1.35)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color("#CCCCCC"); sp.set_linewidth(0.6)

        ax.set_title(title, fontsize=7.4, pad=7, loc="left")
        p_true = float(row["p_A"]); p_pred = float(row["p_d3"])
        info = (
            f"{row['refcode']}  ({row['formula']})\n"
            f"Matched: {int(hdis.sum())}/{len(hz)} heavy | RMSD {row['dis_rmsd_heavy_A']:.2f} Å\n"
            f"Exp $p_A = {p_true:.3f}$ | Pred $\\hat{{p}}_A = {p_pred:.3f}$"
        )
        ax.text(0.5, -0.06, info, transform=ax.transAxes, ha="center", va="top", fontsize=6.6, color=DARK)
        chosen_meta.append({
            "stage": title, "refcode": str(row["refcode"]), "formula": str(row["formula"]),
            "n_dis": int(hdis.sum()), "n_heavy": int(len(hz)), "rmsd_A": round(float(row["dis_rmsd_heavy_A"]), 3),
            "p_A_exp": round(p_true, 4), "p_A_pred": round(p_pred, 4), "temp_K": float(row["temperature_K"]),
        })

    for idx, ax in enumerate(axes):
        panel_label(ax, chr(ord("a") + idx), x=-0.10, y=1.18)

    handles = [
        mpatches.Patch(color="#55606E", label="Ordered rigid frame"),
        mpatches.Patch(color=TEAL, label="Conformer A"),
        mpatches.Patch(color=AMBER, label="Conformer B"),
        plt.Line2D([0], [0], color="#777777", ls="--", lw=0.9, label="1-to-1 atom correspondence"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=4, frameon=False, fontsize=7.2)
    save_fig(fig, "FigS3_atom_correspondence")
    return chosen_meta


# =============================================================================
# SUPPLEMENTARY FIG. 4: Accuracy & consistency of occupancy prediction
# =============================================================================
def make_fig_s4(core: pd.DataFrame):
    M = json.loads((ROOT / "manuscript/unified_master_metrics.json").read_text())
    p1m = M["phase1_conformational_competition"]["models"]
    te = core[core["split"] == "test"].reset_index(drop=True)
    p_true = te["p_A"].to_numpy(float)

    p_d3_seeds = [np.load(ROOT / f"phase1/runs/D3/seed_{s}/preds_test.npz")["p_pred"] for s in (42, 123, 2026)]
    p_d3 = np.mean(p_d3_seeds, axis=0)
    p_d1 = np.mean([np.load(ROOT / f"phase1/runs/D1/seed_{s}/preds_test.npz")["p_pred"] for s in (42, 123, 2026)], axis=0)
    p_b2 = np.mean([np.load(ROOT / f"phase1/runs/B2/seed_{s}/preds_test.npz")["p_pred"] for s in (42, 123, 2026)], axis=0)

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6))
    fig.subplots_adjust(hspace=0.38, wspace=0.32)

    # a: 2D log-density scatter (n = 7,428)
    ax = axes[0, 0]
    hb = ax.hexbin(p_true, p_d3, gridsize=36, cmap="Blues", norm=LogNorm(vmin=1, vmax=250), mincnt=1, linewidths=0.1)
    ax.plot([0.02, 0.98], [0.02, 0.98], color=DARK, ls="--", lw=0.9, label="Identity")
    cb = fig.colorbar(hb, ax=ax, pad=0.02, fraction=0.045)
    cb.set_label("Test pairs / hex", fontsize=6.8)
    cb.ax.tick_params(labelsize=6.5)
    ax.set_xlim(0.0, 1.0); ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Experimental occupancy $p_A$")
    ax.set_ylabel("Predicted occupancy $\\hat{p}_A$")
    ax.set_title("DisorderNet full test set ($n = 7,428$)", loc="left")
    ax.text(0.05, 0.84, "MAE = 0.0758\n$r = 0.8418$\nAcc = 85.99%", transform=ax.transAxes,
            fontsize=7.2, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#D0D7DE", alpha=0.92))
    panel_label(ax, "a", x=-0.18, y=1.08)

    # b: Signed residual distributions (D3 vs D1 vs B2)
    ax = axes[0, 1]
    bins_r = np.linspace(-0.45, 0.45, 55)
    ax.hist(p_b2 - p_true, bins=bins_r, density=True, histtype="step", lw=1.3, color=SAND, label=f"XGBoost B2 (RMSE 0.146)")
    ax.hist(p_d1 - p_true, bins=bins_r, density=True, histtype="step", lw=1.3, color=SLATE, ls="--", label=f"Isolated D1 (RMSE 0.109)")
    ax.hist(p_d3 - p_true, bins=bins_r, density=True, alpha=0.35, color=TEAL, edgecolor=TEAL, lw=1.2, label=f"DisorderNet D3 (RMSE 0.103)")
    ax.axvline(0.0, color=DARK, lw=0.7, ls=":")
    ax.set_xlim(-0.45, 0.45)
    ax.set_ylim(0, 6.2)
    ax.set_xlabel("Signed occupancy residual ($\\hat{p}_A - p_A$)")
    ax.set_ylabel("Density")
    ax.set_title("Residual error distribution", loc="left")
    ax.legend(frameon=False, loc="upper right", fontsize=6.4)
    panel_label(ax, "b", x=-0.18, y=1.08)

    # c: 3-seed stability + ensemble gain across models
    ax = axes[1, 0]
    m_order = ["B2", "B3", "B4", "B5", "D1", "D2", "D3"]
    x = np.arange(len(m_order))
    ens_maes = [p1m[m]["ensemble_test_all"]["mae"] for m in m_order]
    bar_cols = [SAND, LIGHT_GREY, SKY, SKY, SLATE, "#5394AF", TEAL]
    ax.bar(x, ens_maes, width=0.58, color=bar_cols, edgecolor="white", label="3-seed ensemble")
    for xi, m in enumerate(m_order):
        ps = p1m[m].get("per_seed", {})
        s_vals = [ps[str(s)]["test_all"]["mae"] for s in (42, 123, 2026) if str(s) in ps]
        ax.scatter(np.full(len(s_vals), xi) + np.linspace(-0.12, 0.12, len(s_vals)), s_vals,
                   s=16, color=DARK, zorder=5, label="Single seed" if xi == 0 else None)
    ax.set_xticks(x); ax.set_xticklabels(m_order)
    ax.set_ylim(0.06, 0.125)
    ax.set_ylabel("Test occupancy MAE")
    ax.set_title("Single-seed consistency vs 3-seed ensemble", loc="left")
    ax.legend(frameon=False, loc="upper right", fontsize=6.8)
    ax.grid(axis="y", linestyle=":", alpha=0.35)
    panel_label(ax, "c", x=-0.18, y=1.08)

    # d: Stratified performance across chemistry, non-degenerate, and restraint controls
    ax = axes[1, 1]
    d3 = p1m["D3"]
    d1 = p1m["D1"]
    subs = [
        ("All\n(7,428)", d3["ensemble_test_all"]["dom_acc_all_neq"]*100, d1["ensemble_test_all"]["dom_acc_all_neq"]*100),
        ("Non-deg.\n(6,240)", d3["ensemble_test_nondegen"]["dom_acc_all_neq"]*100, d1["ensemble_test_nondegen"]["dom_acc_all_neq"]*100),
        ("Organic\n(3,464)", d3["ensemble_test_organic"]["dom_acc_all_neq"]*100, d1["ensemble_test_organic"]["dom_acc_all_neq"]*100),
        ("Metal\n(3,964)", d3["ensemble_test_organometallic"]["dom_acc_all_neq"]*100, d1["ensemble_test_organometallic"]["dom_acc_all_neq"]*100),
        ("<0.015 Å\n(4,155)", d3["ensemble_test_restraint_matched_015A"]["dom_acc_all_neq"]*100, d1["ensemble_test_restraint_matched_015A"]["dom_acc_all_neq"]*100),
        ("<0.005 Å\n(2,283)", d3["ensemble_test_restraint_matched_005A"]["dom_acc_all_neq"]*100, d1["ensemble_test_restraint_matched_005A"]["dom_acc_all_neq"]*100),
    ]
    xd = np.arange(len(subs))
    w = 0.36
    ax.bar(xd - w/2, [s[1] for s in subs], width=w, color=TEAL, label="DisorderNet (D3)")
    ax.bar(xd + w/2, [s[2] for s in subs], width=w, color=SLATE, alpha=0.75, label="Isolated (D1)")
    for xi, (_, v3, v1) in enumerate(subs):
        ax.text(xi - w/2, v3 + 0.5, f"{v3:.1f}", ha="center", va="bottom", fontsize=6.1, color=TEAL, fontweight="bold")
    ax.set_xticks(xd); ax.set_xticklabels([s[0] for s in subs], fontsize=6.3)
    ax.set_ylim(75, 96.5)
    ax.set_ylabel("Dominant-conformer accuracy (%)")
    ax.set_title("Subsets and restraint controls", loc="left")
    ax.legend(frameon=False, loc="upper right", fontsize=6.6)
    ax.grid(axis="y", linestyle=":", alpha=0.35)
    panel_label(ax, "d", x=-0.18, y=1.08)

    save_fig(fig, "FigS4_occupancy_diagnostics")


# =============================================================================
# SUPPLEMENTARY FIG. 5: Temperature-dependent conformational preferences (all 74 families + 8 curves)
# =============================================================================
def make_fig_s5():
    vt = pd.read_parquet(ROOT / "phase1/phase1_vt_eval_index.parquet")
    mask_te = (vt["split"] == "test").to_numpy()
    vt_te = vt[mask_te].copy().reset_index(drop=True)
    for m in ("D3", "D2", "D1"):
        arr = np.mean([np.load(ROOT / f"phase1/runs/{m}/seed_{s}/preds_vt.npz")["p_pred"] for s in (42, 123, 2026)], axis=0)
        vt_te[f"p_{m}"] = arr[mask_te]

    fig = plt.figure(figsize=(7.4, 6.4))
    gs_top = GridSpec(1, 2, figure=fig, top=0.95, bottom=0.61, left=0.08, right=0.98, wspace=0.32)
    gs_bot = GridSpec(2, 4, figure=fig, top=0.47, bottom=0.07, left=0.08, right=0.98, hspace=0.48, wspace=0.32)

    # a: All 248 unseen determinations (74 families)
    ax_a = fig.add_subplot(gs_top[0, 0])
    p_t = vt_te["p_A"].to_numpy(float)
    p_3 = vt_te["p_D3"].to_numpy(float)
    r_all = pearsonr(p_t, p_3)[0]
    mae_all = float(np.mean(np.abs(p_3 - p_t)))
    sc = ax_a.scatter(p_t, p_3, c=vt_te["temperature_K"].to_numpy(float), cmap="coolwarm",
                      s=18, alpha=0.82, edgecolor="white", lw=0.3, vmin=90, vmax=310)
    ax_a.plot([0.05, 0.95], [0.05, 0.95], color=DARK, ls="--", lw=0.9)
    cb = fig.colorbar(sc, ax=ax_a, pad=0.02, fraction=0.046)
    cb.set_label("$T$ (K)", fontsize=7.0); cb.ax.tick_params(labelsize=6.5)
    ax_a.set_xlim(0.0, 1.0); ax_a.set_ylim(0.0, 1.0)
    ax_a.set_xlabel("Experimental occupancy $p_A$")
    ax_a.set_ylabel("Predicted occupancy $\\hat{p}_A$")
    ax_a.set_title("All 74 unseen VT families (248 determinations)", loc="left")
    ax_a.text(0.05, 0.80, f"MAE = {mae_all:.4f}\n$r = {r_all:.4f}$\nAcc = 88.0%",
              transform=ax_a.transAxes, fontsize=7.0, bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#D0D7DE"))
    panel_label(ax_a, "a", x=-0.16, y=1.09)

    # b: Family-level polarization shift Delta|p - 0.5| (D3 vs D2 vs D1 across 74 families)
    ax_b = fig.add_subplot(gs_top[0, 1])
    d_exp, d_d3, d_d2, d_d1 = [], [], [], []
    for fam, g in vt_te.groupby("refcode_family"):
        g = g.sort_values("temperature_K")
        if len(g) < 2:
            continue
        # High-T minus Low-T polarization |p - 0.5|
        pol_e = np.abs(g["p_A"].to_numpy() - 0.5)
        pol_3 = np.abs(g["p_D3"].to_numpy() - 0.5)
        pol_2 = np.abs(g["p_D2"].to_numpy() - 0.5)
        pol_1 = np.abs(g["p_D1"].to_numpy() - 0.5)
        d_exp.append(pol_e[-1] - pol_e[0])
        d_d3.append(pol_3[-1] - pol_3[0])
        d_d2.append(pol_2[-1] - pol_2[0])
        d_d1.append(pol_1[-1] - pol_1[0])
    d_exp, d_d3, d_d2, d_d1 = map(np.array, (d_exp, d_d3, d_d2, d_d1))
    r3, rho3 = pearsonr(d_exp, d_d3)[0], spearmanr(d_exp, d_d3)[0]
    r2, _ = pearsonr(d_exp, d_d2)[0], spearmanr(d_exp, d_d2)[0]
    r1, _ = pearsonr(d_exp, d_d1)[0], spearmanr(d_exp, d_d1)[0]

    ax_b.scatter(d_exp, d_d2, s=18, color=AMBER, alpha=0.55, marker="^", label=f"D2 (no $T$): $r={r2:.3f}$")
    ax_b.scatter(d_exp, d_d3, s=22, color=TEAL, alpha=0.85, edgecolor="white", lw=0.3, label=f"D3 ($+T$): $r={r3:.3f}, \\rho={rho3:.3f}$")
    ax_b.axhline(0, color="#BBBBBB", lw=0.6, ls=":"); ax_b.axvline(0, color="#BBBBBB", lw=0.6, ls=":")
    ax_b.plot([-0.38, 0.15], [-0.38, 0.15], color=DARK, ls="--", lw=0.85)
    ax_b.set_xlim(-0.40, 0.16); ax_b.set_ylim(-0.35, 0.16)
    ax_b.set_xlabel("Experimental $\\Delta |p - 0.5|$ (high $T$ $-$ low $T$)")
    ax_b.set_ylabel("Predicted $\\Delta |p - 0.5|$")
    ax_b.set_title("Thermal polarization shifts ($n = 74$ families)", loc="left")
    ax_b.legend(frameon=False, loc="upper left", fontsize=6.7)
    ax_b.text(0.97, 0.06, f"Isolated D1: $r={r1:.3f}$", transform=ax_b.transAxes, ha="right", fontsize=6.6, color="#555555")
    panel_label(ax_b, "b", x=-0.16, y=1.09)

    # c: 8 diverse unseen VT trajectories (6 good/moderate + 2 honest hard/failure cases)
    gallery = [
        ("CEVPOK", "CEVPOK (alkene, MAE 0.010)"),
        ("ZEYRII", "ZEYRII (chain, 26 T, 0.028)"),
        ("NICKIX", "NICKIX (Fe-BF$_4$, 0.041)"),
        ("NICDOW", "NICDOW (Fe-PF$_6$, 0.044)"),
        ("KUPREW", "KUPREW (Fe-BF$_4$, 0.040)"),
        ("UXUDUO", "UXUDUO (ClO$_4^-$, 0.097)"),
        ("FEPICC", "FEPICC (Fe-EtOH, 0.180)*"),
        ("ROLBOK", "ROLBOK (Ni-guest, 0.193)*"),
    ]
    ax_c0 = None
    for idx, (fam, title) in enumerate(gallery):
        ax = fig.add_subplot(gs_bot[idx // 4, idx % 4])
        if idx == 0:
            ax_c0 = ax
        g = vt_te[vt_te["refcode_family"] == fam].sort_values("temperature_K")
        ts = g["temperature_K"].to_numpy(float)
        # Orient EVERY point to the experimental major conformer (removes random per-entry eval_swap flips!)
        raw_exp = g["p_A"].to_numpy(float)
        raw_d3 = g["p_D3"].to_numpy(float)
        raw_d2 = g["p_D2"].to_numpy(float)
        is_maj = raw_exp >= 0.5
        y_exp = np.where(is_maj, raw_exp, 1.0 - raw_exp)
        y_d3 = np.where(is_maj, raw_d3, 1.0 - raw_d3)
        y_d2 = np.where(is_maj, raw_d2, 1.0 - raw_d2)
        ax.plot(ts, y_exp, "o-", color=DARK, ms=3.0, lw=1.1, label="Experiment" if idx == 0 else None)
        ax.plot(ts, y_d3, "s--", color=TEAL, ms=2.6, lw=1.0, label="DisorderNet D3 (+T)" if idx == 0 else None)
        ax.plot(ts, y_d2, "^:", color=AMBER, ms=2.4, lw=0.9, alpha=0.9, label="D2 (no T)" if idx == 0 else None)
        ax.set_ylim(0.38, 1.02)
        ax.set_title(title, fontsize=6.5, pad=3, color=CORAL if "*" in title else DARK)
        if idx // 4 == 1:
            ax.set_xlabel("$T$ (K)", fontsize=7.0)
        if idx % 4 == 0:
            ax.set_ylabel("$p_{\\mathrm{major}}$", fontsize=7.0)
        ax.tick_params(labelsize=6.4)
        ax.grid(linestyle=":", alpha=0.3)
        if idx == 0:
            panel_label(ax, "c", x=-0.34, y=1.24)

    handles, labels = ax_c0.get_legend_handles_labels()
    fig.legend(handles, labels, loc="center", bbox_to_anchor=(0.53, 0.515), ncol=3, frameon=False, fontsize=7.2)
    fig.text(0.98, 0.005, "*Challenging high-error trajectories shown for completeness.", ha="right", fontsize=6.6, color=CORAL, style="italic")
    save_fig(fig, "FigS5_variable_temperature")
    return {"vt_r_d3": round(float(r3), 4), "vt_rho_d3": round(float(rho3), 4), "vt_r_d2": round(float(r2), 4), "vt_r_d1": round(float(r1), 4)}


def main():
    v1 = pd.read_parquet(ROOT / "dataset_v1/v1_assemblies_index.parquet")
    core = pd.read_parquet(ROOT / "phase1/phase1_core_index.parquet")
    make_fig_s1(v1, core)
    s2_stats = make_fig_s2(v1, core)
    s3_meta = make_fig_s3(core)
    make_fig_s4(core)
    s5_stats = make_fig_s5()
    summary = {"fig_s2_stats": s2_stats, "fig_s3_cases": s3_meta, "fig_s5_vt": s5_stats}
    (OUT / "si_figs_1_5_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[DONE] Supplementary Figs. 1–5 generated cleanly.", flush=True)


if __name__ == "__main__":
    main()
