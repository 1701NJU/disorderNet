#!/usr/bin/env python3
"""
Standalone Nature Communications / JACS Figure 5 Renderer (210 mm x 145 mm, Arial, SVG/PDF/PNG)
Reads EXCLUSIVELY from `/data/disorderGNN/manuscript/fig5_export_bundle/` CSVs.

Usage:
  python plot_fig5_standalone.py               # Default: clean principal-component bars in c, d, e
  python plot_fig5_standalone.py --mode polar  # Optional: unified experimental-basis polar indicatrices
"""

import argparse
import io as pyio
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from PIL import Image
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import rdMolDraw2D

RDLogger.DisableLog("rdApp.*")

BUNDLE_DIR = Path(__file__).resolve().parent
OUT_MAIN = Path("/data/disorderGNN/manuscript/figures/Fig5_disorder_transfer_e9")
MM = 1.0 / 25.4

COL = {
    "DisorderNet": "#307C9C",
    "Disordered SSL": "#83ADC3",
    "Ordered SSL": "#A6A6A6",
    "From scratch": "#C58C9E",
    "Experiment": "#262626",
    "PTE": "#C05656",
    "NTE": "#307C9C",
}


def set_nature_a4_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 7.4,
        "axes.titlesize": 8.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.6,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 6.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.80,
        "xtick.major.width": 0.72,
        "ytick.major.width": 0.72,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    })


def panel_lbl(ax, ch, x=-0.16, y=1.12):
    ax.text(x, y, ch, transform=ax.transAxes, fontsize=11.2, fontweight="bold",
            va="top", ha="left", color="#111111")


def render_bw_mol(mol_path: Path, size=(420, 185)):
    mol = Chem.MolFromMolFile(str(mol_path))
    AllChem.Compute2DCoords(mol)
    dr = rdMolDraw2D.MolDraw2DCairo(size[0], size[1])
    opts = dr.drawOptions()
    opts.bondLineWidth = 1.9
    opts.minFontSize = 15
    opts.padding = 0.08
    opts.clearBackground = True
    opts.useBWAtomPalette()
    dr.DrawMolecule(mol)
    dr.FinishDrawing()
    return Image.open(pyio.BytesIO(dr.GetDrawingText()))


def draw_principal_bars(ax, df_pv, rc, show_ylabel=True, show_legend=False):
    """Shared-scale principal thermal-expansion component comparison (alpha_min, alpha_mid, alpha_max)."""
    sub = df_pv[df_pv["refcode"] == rc].set_index("source_label")
    comps = ["alpha_min_MK1", "alpha_mid_MK1", "alpha_max_MK1"]
    xlbls = ["$\\alpha_{\\min}$", "$\\alpha_{\\mathrm{mid}}$", "$\\alpha_{\\max}$"]
    x = np.arange(3, dtype=float)
    w = 0.25

    srcs = [
        ("Experiment", COL["Experiment"], -w),
        ("DisorderNet", COL["DisorderNet"], 0.0),
        ("Ordered SSL", COL["Ordered SSL"], +w),
    ]
    for slbl, col, dx in srcs:
        vals = [float(sub.loc[slbl, c]) for c in comps]
        ax.bar(x + dx, vals, width=w, color=col, edgecolor="white", lw=0.45,
               label=slbl if show_legend else None, zorder=3)

    ax.axhline(0.0, color="#666666", lw=0.75, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(xlbls, fontsize=7.2)
    ax.set_ylim(-75, 238)
    ax.set_yticks([-50, 0, 50, 100, 150, 200])
    if show_ylabel:
        ax.set_ylabel("Principal $\\alpha$ (MK$^{-1}$)")
    else:
        ax.set_yticklabels([])
    ax.tick_params(axis="x", length=0, pad=4)

    # Compact tensor-trace volumetric summary in upper-left open space
    tr_exp = float(sub.loc["Experiment", "tensor_trace_sum_eigs_MK1"])
    tr_d = float(sub.loc["DisorderNet", "tensor_trace_sum_eigs_MK1"])
    ax.text(0.04, 0.96, f"tr($\\alpha$): {tr_exp:.0f} vs {tr_d:.0f}", transform=ax.transAxes,
            ha="left", va="top", fontsize=6.4, color="#444444")


def draw_unified_polar(ax, df_pol, df_pv, rc, rmax=225.0, show_legend=False):
    """Unified experimental-basis polar indicatrix on fixed shared radial scale."""
    sub = df_pol[df_pol["refcode"] == rc]
    th_circ = np.linspace(0, 2 * np.pi, 180)
    for r_ref in (100.0, 200.0):
        ax.plot(r_ref * np.cos(th_circ), r_ref * np.sin(th_circ), color="#E6E9EC", lw=0.65, linestyle=":")
    ax.axhline(0, color="#D8DDE2", lw=0.65)
    ax.axvline(0, color="#D8DDE2", lw=0.65)
    # Place radial tick labels along negative vertical axis (-90 deg), clear of all lobes
    ax.text(8.0, -100.0, "100", fontsize=5.6, color="#888888", ha="left", va="center")
    ax.text(8.0, -200.0, "200", fontsize=5.6, color="#888888", ha="left", va="center")

    exp_s = sub[sub["source_label"] == "Experiment"]
    th = np.radians(exp_s["theta_deg"].to_numpy())
    av = exp_s["alpha_dir_MK1"].to_numpy()
    pos = av >= 0
    neg = av < 0
    if np.any(pos):
        xp = np.where(pos, np.abs(av) * np.cos(th), np.nan)
        yp = np.where(pos, np.abs(av) * np.sin(th), np.nan)
        ax.plot(xp, yp, color=COL["Experiment"], lw=1.7, label="Exp (+PTE)" if show_legend else None, zorder=4)
    if np.any(neg):
        xn = np.where(neg, np.abs(av) * np.cos(th), np.nan)
        yn = np.where(neg, np.abs(av) * np.sin(th), np.nan)
        ax.fill(np.nan_to_num(xn), np.nan_to_num(yn), color="#307C9C", alpha=0.22, zorder=2)
        ax.plot(xn, yn, color="#1F5F7A", lw=1.7, linestyle="-", label="Exp (−NTE)" if show_legend else None, zorder=5)

    for slbl, col, ls, lw in [("DisorderNet", COL["DisorderNet"], "--", 1.5),
                              ("Ordered SSL", COL["Ordered SSL"], ":", 1.3)]:
        ms = sub[sub["source_label"] == slbl]
        thm = np.radians(ms["theta_deg"].to_numpy())
        am = np.abs(ms["alpha_dir_MK1"].to_numpy())
        ax.plot(am * np.cos(thm), am * np.sin(thm), color=col, linestyle=ls, lw=lw,
                label=slbl if show_legend else None, zorder=6 if slbl == "DisorderNet" else 3)

    ax.text(rmax * 1.03, 0.0, "$\\mathbf{e}_{\\max}^{\\mathrm{exp}}$", fontsize=6.0, ha="left", va="center", color="#555555")
    ax.text(0.0, rmax * 1.04, "$\\mathbf{e}_{\\min}^{\\mathrm{exp}}$", fontsize=6.0, ha="center", va="bottom", color="#555555")
    spv = df_pv[df_pv["refcode"] == rc].set_index("source_label")
    tr_exp = float(spv.loc["Experiment", "tensor_trace_sum_eigs_MK1"])
    tr_d = float(spv.loc["DisorderNet", "tensor_trace_sum_eigs_MK1"])
    ax.text(-rmax * 1.15, rmax * 0.80, f"tr($\\alpha$): {tr_exp:.0f} vs {tr_d:.0f}",
            fontsize=5.8, color="#555555", ha="left", va="top")
    ax.set_xlim(-rmax * 1.12, rmax * 1.32)
    ax.set_ylim(-rmax * 1.12, rmax * 1.24)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")


def build_fig5(out_stems, mode="bars", panel_b_curves=4):
    set_nature_a4_style()
    df_a = pd.read_csv(BUNDLE_DIR / "panel_a_transfer_learning.csv")
    df_b = pd.read_csv(BUNDLE_DIR / "panel_b_few_shot_learning.csv")
    df_pv = pd.read_csv(BUNDLE_DIR / "panel_cde_principal_values.csv")
    df_pol = pd.read_csv(BUNDLE_DIR / "panel_cde_polar_curves_unified.csv")
    s_dir = BUNDLE_DIR / "panel_cde_structures"

    # Exact 210 mm x 145 mm A4 two-row layout (Top: 70 mm, Bottom: 75 mm)
    fig = plt.figure(figsize=(210 * MM, 145 * MM), facecolor="white")
    gs_top = gridspec.GridSpec(1, 2, figure=fig, left=0.075, right=0.985, top=0.915, bottom=0.565, wspace=0.25)
    gs_bot = gridspec.GridSpec(1, 3, figure=fig, left=0.075, right=0.985, top=0.450, bottom=0.060, wspace=0.15)

    # =========================================================================
    # PANEL a: Transfer learning across GOLD210, Sealed CSD-2025, FRESH69
    # =========================================================================
    ax_a = fig.add_subplot(gs_top[0, 0])
    sp_order = ["gold210", "sealed192", "fresh69"]
    sp_lbls = ["GOLD210\n(n = 210)", "Sealed CSD-2025\n(n = 192)", "FRESH69\n(n = 69)"]
    x_pos = np.arange(len(sp_order), dtype=float)

    a_styles = [
        ("Ordered SSL", COL["Ordered SSL"], "s", -0.20, 5.0, 3),
        ("Disordered SSL", COL["Disordered SSL"], "D", 0.00, 4.9, 4),
        ("DisorderNet", COL["DisorderNet"], "o", +0.20, 5.5, 5),
    ]
    for mlbl, col, mk, dx, ms, zo in a_styles:
        sub = df_a[df_a["model_label"] == mlbl].set_index("split_key").loc[sp_order]
        ys = sub["alphaV_mae"].to_numpy()
        yerr = np.vstack([sub["err_low"].to_numpy(), sub["err_high"].to_numpy()])
        ax_a.errorbar(
            x_pos + dx, ys, yerr=yerr, fmt=mk, color=col, ms=ms,
            elinewidth=1.05, capsize=2.3, capthick=0.85,
            markeredgecolor="white", markeredgewidth=0.5, label=mlbl, zorder=zo,
        )

    # Clean relative gain annotations on Sealed CSD-2025 (-5.1% and -9.8% vs Ordered SSL)
    r_e7_s = df_a[(df_a["split_key"] == "sealed192") & (df_a["model_label"] == "Disordered SSL")].iloc[0]
    r_e9_s = df_a[(df_a["split_key"] == "sealed192") & (df_a["model_label"] == "DisorderNet")].iloc[0]
    ax_a.text(x_pos[1] - 0.01, r_e7_s["ci95_low"] - 1.3, f"{r_e7_s['rel_change_vs_E6_pct']:.1f}%",
              ha="center", va="top", fontsize=6.4, color="#527F96")
    ax_a.text(x_pos[1] + 0.23, r_e9_s["ci95_low"] - 1.3, f"{r_e9_s['rel_change_vs_E6_pct']:.1f}%",
              ha="center", va="top", fontsize=6.5, fontweight="bold", color=COL["DisorderNet"])

    ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels(sp_lbls, fontsize=7.0)
    ax_a.set_xlim(-0.48, 2.48)
    ax_a.set_ylim(20.5, 61.5)
    ax_a.set_yticks([25, 30, 35, 40, 45, 50, 55, 60])
    ax_a.set_ylabel("Volumetric $\\alpha_V$ MAE (MK$^{-1}$)")
    ax_a.set_title("Transfer learning", pad=10)
    # Place legend cleanly in open upper-left space above GOLD210 (max CI = 34.4)
    ax_a.legend(loc="upper left", bbox_to_anchor=(0.01, 0.99), ncol=1,
                frameon=False, handletextpad=0.4, labelspacing=0.35, fontsize=6.7)
    box_a = gs_top[0, 0].get_position(fig)
    fig.text(box_a.x0 - 0.062, box_a.y1 + 0.036, "a", fontsize=11.2, fontweight="bold",
             va="top", ha="left", color="#111111")

    # =========================================================================
    # PANEL b: Label-efficient learning (5% -> 100%, log-spaced, unsmoothed)
    # =========================================================================
    ax_b = fig.add_subplot(gs_top[0, 1])
    fracs = [5, 10, 25, 50, 100]
    has_e9b_fs = len(df_b[df_b["model_label"] == "DisorderNet"]) == 5

    # Horizontal reference line for 100%-label From scratch (33.05 MK^-1)
    scr_100 = float(df_b[(df_b["model_label"] == "From scratch") & (df_b["train_label_pct"] == 100)]["sealed192_alphaV_mae"].iloc[0])
    ax_b.axhline(scr_100, color=COL["From scratch"], linestyle=":", lw=1.0, alpha=0.85, zorder=1)
    # Two-line compact label in open left margin below reference line (clear of DisorderNet curve)
    ax_b.text(4.65, scr_100 - 0.30, f"From scratch\n100%: {scr_100:.2f}", ha="left", va="top",
              fontsize=5.9, linespacing=1.15, color="#8E5C6D")

    b_curves = [
        ("From scratch", COL["From scratch"], "^", "--", 1.5, 4.8, 3),
        ("Ordered SSL", COL["Ordered SSL"], "s", "-.", 1.5, 4.5, 3),
    ]
    if panel_b_curves >= 4 or not has_e9b_fs:
        b_curves.append(("Disordered SSL", COL["Disordered SSL"], "D", "-", 1.6, 4.6, 4))
    if has_e9b_fs:
        b_curves.append(("DisorderNet", COL["DisorderNet"], "o", "-", 2.0, 5.2, 5))

    for mlbl, col, mk, ls, lw, ms, zo in b_curves:
        sub = df_b[df_b["model_label"] == mlbl].sort_values("train_label_pct")
        ax_b.plot(sub["train_label_pct"], sub["sealed192_alphaV_mae"], color=col, marker=mk,
                  linestyle=ls, lw=lw, ms=ms, markeredgecolor="white", markeredgewidth=0.45,
                  label=mlbl, zorder=zo)

    ax_b.set_xscale("log")
    ax_b.set_xticks(fracs)
    ax_b.set_xticklabels([f"{v}%" for v in fracs], fontsize=7.0)
    ax_b.minorticks_off()
    ax_b.set_xlim(4.4, 118)
    ax_b.set_ylim(29.0, 41.5)
    ax_b.set_yticks([30, 32, 34, 36, 38, 40])
    ax_b.set_xlabel("Training labels (%)")
    ax_b.set_ylabel("Sealed CSD-2025 $\\alpha_V$ MAE (MK$^{-1}$)")
    ax_b.set_title("Label-efficient learning", pad=10)
    ax_b.legend(loc="upper right", frameon=False, fontsize=6.6, handlelength=1.8,
                labelspacing=0.32, ncol=1)
    box_b = gs_top[0, 1].get_position(fig)
    fig.text(box_b.x0 - 0.062, box_b.y1 + 0.036, "b", fontsize=11.2, fontweight="bold",
             va="top", ha="left", color="#111111")

    # =========================================================================
    # PANELS c, d, e: Representative Sealed Crystals (Capability + NTE Boundaries)
    # =========================================================================
    cases = [
        ("c", "DAYPUP02", "DAYPUP02 · positive TE", "DAYPUP02_schiff_base.mol"),
        ("d", "GUZXAD", "GUZXAD · NTE underestimated", "GUZXAD_nte_salt.mol"),
        ("e", "JENKEV01", "JENKEV01 · NTE sign missed", "JENKEV01_anthracene_c14f10_cocrystal.mol"),
    ]
    for i, (plbl, rc, sub_title, mol_f) in enumerate(cases):
        gs_sub = gridspec.GridSpecFromSubplotSpec(
            2, 1, subplot_spec=gs_bot[0, i],
            height_ratios=[0.74, 1.26] if mode == "bars" else [0.70, 1.30],
            hspace=0.22 if mode == "bars" else 0.30,
        )
        ax_m = fig.add_subplot(gs_sub[0])
        ax_m.axis("off")
        ax_m.imshow(render_bw_mol(s_dir / mol_f, size=(420, 175)), aspect="equal")
        ax_m.set_title(sub_title, fontsize=7.5, fontweight="bold", color=COL["Experiment"], pad=2)

        # Razor-sharp figure-level panel letters aligned directly with `a` (for `c`) and column edges
        box_col = gs_bot[0, i].get_position(fig)
        x_lbl = (box_a.x0 - 0.062) if i == 0 else (box_col.x0 - 0.012)
        fig.text(x_lbl, box_col.y1 + 0.028, plbl, fontsize=11.2, fontweight="bold",
                 va="top", ha="left", color="#111111")

        ax_v = fig.add_subplot(gs_sub[1])
        if mode == "polar":
            draw_unified_polar(ax_v, df_pol, df_pv, rc, rmax=225.0, show_legend=(i == 1))
            if i == 1:
                ax_v.legend(loc="upper center", bbox_to_anchor=(0.50, 1.24), ncol=4,
                            frameon=False, fontsize=6.0, handlelength=1.2, columnspacing=0.7)
        else:
            draw_principal_bars(ax_v, df_pv, rc, show_ylabel=(i == 0), show_legend=(i == 1))
            if i == 1:
                ax_v.legend(loc="upper center", bbox_to_anchor=(0.50, 1.18), ncol=3,
                            frameon=False, fontsize=6.5, handlelength=1.1, columnspacing=0.9)

    for stem in out_stems:
        suffix = "_polar" if mode == "polar" else ""
        for ext in ("svg", "pdf", "png"):
            p = Path(f"{stem}{suffix}.{ext}")
            p.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.08, facecolor="white")
        print(f"[Saved] {stem}{suffix}.{{svg,pdf,png}}", flush=True)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Standalone Figure 5 A4 Arial renderer (210 x 145 mm).")
    parser.add_argument("--mode", choices=["bars", "polar"], default="bars")
    parser.add_argument("--panel-b-curves", type=int, choices=[3, 4], default=4,
                        help="Number of curves in Panel b: 4 (incl. Disordered SSL + DisorderNet) or 3 (From scratch, Ordered SSL, DisorderNet).")
    args = parser.parse_args()
    targets = [BUNDLE_DIR / "Fig5_preview", OUT_MAIN] if args.mode == "bars" else [BUNDLE_DIR / "Fig5_preview"]
    build_fig5(targets, mode=args.mode, panel_b_curves=args.panel_b_curves)


if __name__ == "__main__":
    main()
