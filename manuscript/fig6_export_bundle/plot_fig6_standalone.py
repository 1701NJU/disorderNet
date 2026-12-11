#!/usr/bin/env python3
"""
Standalone Nature Communications / JACS Figure 6 Renderer (210 mm x 160 mm, Arial, SVG/PDF/PNG)
"Fig. 6 | Screening ordered crystals for hidden conformational diversity."
Reads EXCLUSIVELY from `/data/disorderGNN/manuscript/fig6_export_bundle/`.
"""

import io as pyio
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from PIL import Image
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import rdMolDraw2D
from scipy.ndimage import gaussian_filter

RDLogger.DisableLog("rdApp.*")

BUNDLE_DIR = Path(__file__).resolve().parent
OUT_MAIN = Path("/data/disorderGNN/manuscript/figures/Fig6_disorder_discovery_c05")
MM = 1.0 / 25.4

COL = {
    "DisorderNet": "#307C9C",
    "Occupancy entropy": "#83ADC3",
    "Matched random": "#A6A6A6",
    "Geometric baseline": "#B9A07D",
    "Density": "#D5DCE2",
    "Confounder": "#C58C9E",
    "Dark": "#222222",
}


def set_nature_a4_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 7.2,
        "axes.titlesize": 8.4,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.4,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 6.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.78,
        "xtick.major.width": 0.70,
        "ytick.major.width": 0.70,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    })


def render_bw_mol(mol_path: Path, size=(380, 175)):
    mol = Chem.MolFromMolFile(str(mol_path))
    AllChem.Compute2DCoords(mol)
    dr = rdMolDraw2D.MolDraw2DCairo(size[0], size[1])
    opts = dr.drawOptions()
    opts.bondLineWidth = 1.85
    opts.minFontSize = 15
    opts.padding = 0.08
    opts.clearBackground = True
    opts.useBWAtomPalette()
    dr.DrawMolecule(mol)
    dr.FinishDrawing()
    return Image.open(pyio.BytesIO(dr.GetDrawingText()))


def draw_3d_cage(ax, cage_json: Path):
    d = json.loads(cage_json.read_text(encoding="utf-8"))
    pts = np.asarray(d["pos3d"], dtype=float)
    z = np.asarray(d["z3d"], dtype=int)
    bonds = d["bonds3d"]
    X = pts - pts.mean(axis=0)
    rx, ry = np.deg2rad(19.0), np.deg2rad(38.0)
    Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    P = X @ (Ry @ Rx).T
    zmin, zmax = P[:, 2].min(), P[:, 2].max()
    zspan = max(zmax - zmin, 1e-6)

    for zm, u, v in sorted([(0.5 * (P[u, 2] + P[v, 2]), u, v) for u, v in bonds], key=lambda t: t[0]):
        dep = (zm - zmin) / zspan
        ax.plot([P[u, 0], P[v, 0]], [P[u, 1], P[v, 1]],
                color="#7B8691", lw=0.65 + 0.65 * dep, alpha=0.30 + 0.55 * dep, zorder=2 + dep)
    for i in np.argsort(P[:, 2]):
        dep = (P[i, 2] - zmin) / zspan
        col = "#C58C9E" if z[i] == 5 else "#343D46"
        lbl = "B" if z[i] == 5 else "C"
        sz = 48 + 34 * dep
        ax.scatter(P[i, 0], P[i, 1], s=sz, color=col, edgecolor="white", lw=0.55,
                   alpha=0.86 + 0.14 * dep, zorder=5 + dep)
        ax.text(P[i, 0], P[i, 1], lbl, ha="center", va="center", fontsize=4.3,
                fontweight="bold", color="white", zorder=7 + dep)
    rad = max(np.max(np.abs(P[:, :2])), 1.2) * 1.38
    ax.set_xlim(-rad * 1.35, rad * 1.35)
    ax.set_ylim(-rad * 0.88, rad * 0.88)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")


def build_fig6(out_stems):
    set_nature_a4_style()
    df_a = pd.read_csv(BUNDLE_DIR / "panel_a_enrichment_curve.csv")
    df_b = pd.read_csv(BUNDLE_DIR / "panel_b_independent_verification.csv")
    df_c_all = pd.read_csv(BUNDLE_DIR / "panel_c_flexibility_all_24840.csv")
    df_d = pd.read_csv(BUNDLE_DIR / "panel_d_pt_scope.csv")
    s_dir = BUNDLE_DIR / "panel_e_structures"

    # Exact 210 mm x 160 mm A4 three-row layout with clean inter-row whitespace
    fig = plt.figure(figsize=(210 * MM, 160 * MM), facecolor="white")
    gs_r1 = gridspec.GridSpec(1, 2, figure=fig, left=0.072, right=0.985, top=0.945, bottom=0.690, wspace=0.25)
    gs_r2 = gridspec.GridSpec(1, 2, figure=fig, left=0.072, right=0.985, top=0.595, bottom=0.340, wspace=0.36)
    gs_r3 = gridspec.GridSpec(1, 5, figure=fig, left=0.055, right=0.985, top=0.195, bottom=0.050, wspace=0.14)

    box_a = gs_r1[0, 0].get_position(fig)
    box_b = gs_r1[0, 1].get_position(fig)
    box_c = gs_r2[0, 0].get_position(fig)
    box_d = gs_r2[0, 1].get_position(fig)
    x_left_lbl = box_a.x0 - 0.058
    x_right_lbl = box_b.x0 - 0.058

    # =========================================================================
    # PANEL a: Screening ordered crystals (24,840 crystals, log x-axis)
    # =========================================================================
    ax_a = fig.add_subplot(gs_r1[0, 0])
    a_specs = [
        ("DisorderNet", COL["DisorderNet"], "o", "-", 1.85, 4.6, 5),
        ("Occupancy entropy", COL["Occupancy entropy"], "s", "-", 1.45, 4.0, 4),
        ("Geometric baseline", COL["Geometric baseline"], "^", "--", 1.45, 4.2, 3),
    ]
    for mlbl, col, mk, ls, lw, ms, zo in a_specs:
        sub = df_a[df_a["method_label"] == mlbl].sort_values("top_pct")
        ax_a.plot(sub["top_pct"], sub["enrichment_factor"], color=col, marker=mk,
                  linestyle=ls, lw=lw, ms=ms, markeredgecolor="white", markeredgewidth=0.45,
                  label=mlbl, zorder=zo)
    ax_a.axhline(1.0, color=COL["Matched random"], linestyle=":", lw=1.05, label="Random", zorder=2)

    # ONLY keep 5.64x (at 1%) and 3.10x (at 5%), NO arrows, NO text boxes
    ef_1 = float(df_a[(df_a["method_label"] == "DisorderNet") & (df_a["top_pct"] == 1.0)]["enrichment_factor"].iloc[0])
    ef_5 = float(df_a[(df_a["method_label"] == "DisorderNet") & (df_a["top_pct"] == 5.0)]["enrichment_factor"].iloc[0])
    ax_a.text(1.25, ef_1 + 0.18, f"{ef_1:.2f}×", ha="left", va="bottom",
              fontsize=7.0, fontweight="bold", color=COL["DisorderNet"])
    ax_a.text(5.7, ef_5 + 0.35, f"{ef_5:.2f}×", ha="left", va="bottom",
              fontsize=7.0, fontweight="bold", color=COL["DisorderNet"])

    ax_a.set_xscale("log")
    ax_a.set_xticks([0.5, 1, 2, 5, 10, 20, 50, 100])
    ax_a.set_xticklabels(["0.5", "1", "2", "5", "10", "20", "50", "100"])
    ax_a.minorticks_off()
    ax_a.set_xlim(0.42, 118)
    ax_a.set_ylim(0.4, 9.2)
    ax_a.set_yticks([1, 3, 5, 7, 9])
    ax_a.set_xlabel("Top-ranked crystals (%)")
    ax_a.set_ylabel("Enrichment factor")
    ax_a.set_title("Screening ordered crystals", pad=8)
    ax_a.legend(loc="upper right", frameon=False, handlelength=1.7, labelspacing=0.30)
    fig.text(x_left_lbl, box_a.y1 + 0.026, "a", fontsize=11.0, fontweight="bold", va="top", ha="left", color="#111111")

    # =========================================================================
    # PANEL b: Independent verification (Vertical dot-CI, 4 tiers, grey divider)
    # =========================================================================
    ax_b = fig.add_subplot(gs_r1[0, 1])
    t_order = ["indep_csd_disorder_poly", "scaffold_fp1_disordered", "blind90_external_lit", "exact_neat_disordered"]
    t_lbls = ["Indep. CSD\ndisorder/poly", "Scaffold\nmatch", "Blind\nliterature", "Neat\ndisordered"]
    xb = np.arange(len(t_order), dtype=float)

    b_styles = [
        ("DisorderNet", COL["DisorderNet"], "o", -0.22, 5.1, 5),
        ("Matched random", COL["Matched random"], "s", 0.00, 4.6, 3),
        ("Geometric baseline", COL["Geometric baseline"], "^", +0.22, 4.9, 4),
    ]
    for clbl, col, mk, dx, ms, zo in b_styles:
        sub = df_b[df_b["cohort_label"] == clbl].set_index("tier_key").loc[t_order]
        ys = sub["hit_rate_pct"].to_numpy()
        yerr = np.vstack([sub["err_low_pct"].to_numpy(), sub["err_high_pct"].to_numpy()])
        ax_b.errorbar(
            xb + dx, ys, yerr=yerr, fmt=mk, color=col, ms=ms,
            elinewidth=1.0, capsize=2.1, capthick=0.80,
            markeredgecolor="white", markeredgewidth=0.45, label=clbl, zorder=zo,
        )

    # Light grey vertical divider separating CSD verification vs Stricter tasks
    ax_b.axvline(1.5, color="#D5DCE2", linestyle="--", lw=0.95, zorder=1)
    ax_b.text(0.50, 57.8, "CSD verification", ha="center", va="top", fontsize=6.2, color="#666666", style="italic")
    ax_b.text(2.50, 57.8, "Stricter tasks", ha="center", va="top", fontsize=6.2, color="#666666", style="italic")

    # Subtle enrichment / n.s. annotations clear of headers and error bars
    ax_b.text(-0.22, 49.0, "3.09×", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=COL["DisorderNet"])
    ax_b.text(0.78, 48.0, "3.28×", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=COL["DisorderNet"])
    ax_b.text(2.00, 23.5, "n.s.", ha="center", va="bottom", fontsize=6.1, color="#777777")

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(t_lbls, fontsize=6.7)
    ax_b.set_xlim(-0.52, 3.52)
    ax_b.set_ylim(-2.5, 59.5)
    ax_b.set_yticks([0, 10, 20, 30, 40, 50])
    ax_b.set_ylabel("Verification hit rate (%)")
    ax_b.set_title("Independent verification", pad=8)
    ax_b.legend(loc="upper right", bbox_to_anchor=(1.0, 0.87), frameon=False,
                handletextpad=0.35, labelspacing=0.28, fontsize=6.3)
    fig.text(x_right_lbl, box_b.y1 + 0.026, "b", fontsize=11.0, fontweight="bold", va="top", ha="left", color="#111111")

    # =========================================================================
    # PANEL c: Beyond molecular flexibility (Smooth 24,840 grey density + Top-100)
    # =========================================================================
    ax_c = fig.add_subplot(gs_r2[0, 0])
    x_all = df_c_all["rot_per_heavy"].to_numpy(float)
    y_all = df_c_all["E5_loc_mean"].to_numpy(float)

    # Smooth 2D Gaussian-filtered log-density in light cool grey (#FFFFFF -> #D5DCE2 -> #A2AFBC)
    cmap_grey = LinearSegmentedColormap.from_list("all_crys", ["#FFFFFF", "#E6EBEF", "#CED7DF", "#A4B0BC"])
    H, _, _ = np.histogram2d(x_all, y_all, bins=[110, 95], range=[[0.0, 1.0], [0.0, 1.05]])
    H_s = gaussian_filter(np.log1p(H.T), sigma=1.35)
    H_masked = np.ma.masked_where(H_s < 0.08, H_s)
    ax_c.imshow(H_masked, origin="lower", extent=[0.0, 1.0, 0.0, 1.05],
                aspect="auto", cmap=cmap_grey, interpolation="bilinear", zorder=1)
    ax_c.scatter([], [], s=18, color=COL["Density"], edgecolor="#B5C0CA", lw=0.4, label="All crystals (24,840)")

    # Top-100 cohorts
    d_top = df_c_all[df_c_all["cohort_tag"].str.contains("DisorderNet_Top100")]
    g_top = df_c_all[df_c_all["cohort_tag"].str.contains("Geometry_Top100")]
    ax_c.scatter(d_top["rot_per_heavy"], d_top["E5_loc_mean"], s=11, color=COL["DisorderNet"],
                 alpha=0.82, edgecolor="none", label="DisorderNet Top-100", zorder=4)
    ax_c.scatter(g_top["rot_per_heavy"], g_top["E5_loc_mean"], s=11, color=COL["Geometric baseline"],
                 alpha=0.82, edgecolor="none", label="Geometry Top-100", zorder=4)

    # Highlight representative cases with hollow circle markers + completely non-overlapping labels
    case_annot = [
        ("FEWNUT", COL["DisorderNet"], (0.48, 0.98), "left", "center", False),
        ("XOSLUP", COL["DisorderNet"], (0.048, 1.005), "left", "center", False),
        ("TETBBZ02", COL["DisorderNet"], (0.068, 0.785), "left", "center", True),
        ("SEGRAB", "#666666", (0.048, 0.605), "left", "center", False),
        ("DIVKIC03", COL["Geometric baseline"], (0.78, 0.365), "right", "center", True),
    ]
    for rc, ec, (tx, ty), ha, va, use_leader in case_annot:
        row = df_c_all[df_c_all["refcode"] == rc].iloc[0]
        cx, cy = float(row["rot_per_heavy"]), float(row["E5_loc_mean"])
        ax_c.scatter([cx], [cy], s=44, facecolors="none", edgecolors=ec, lw=1.35, zorder=7)
        tcol = ec if ec != "#666666" else "#444444"
        if use_leader:
            ax_c.annotate(
                rc, xy=(cx, cy), xytext=(tx, ty), ha=ha, va=va,
                fontsize=6.0, fontweight="bold", color=tcol, zorder=8,
                arrowprops=dict(arrowstyle="-", color=tcol, lw=0.65, shrinkA=1.5, shrinkB=4.2),
            )
        else:
            ax_c.text(tx, ty, rc, ha=ha, va=va, fontsize=6.0, fontweight="bold", color=tcol, zorder=8)

    ax_c.set_xlim(-0.04, 1.03)
    ax_c.set_ylim(-0.02, 1.06)
    ax_c.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_c.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_c.set_xlabel("Acyclic single-bond ratio (CCDC rot / heavy)")
    ax_c.set_ylabel("DisorderNet score")
    ax_c.set_title("Beyond molecular flexibility", pad=8)
    ax_c.legend(loc="upper right", bbox_to_anchor=(0.99, 0.86), frameon=False,
                handletextpad=0.35, labelspacing=0.28, fontsize=6.1)
    fig.text(x_left_lbl, box_c.y1 + 0.026, "c", fontsize=11.0, fontweight="bold", va="top", ha="left", color="#111111")

    # =========================================================================
    # PANEL d: Scope of phase-transition screening (Clean dot-CI + Confounder row)
    # =========================================================================
    ax_d = fig.add_subplot(gs_r2[0, 1])
    sub_d = df_d[df_d["plot_in_main"]].reset_index(drop=True)
    y_coords = [3.3, 2.3, 1.3, 0.0]

    ax_d.axvline(0.50, color="#888888", linestyle="--", lw=0.90, zorder=1)
    ax_d.axhline(0.68, color="#D5DCE2", linestyle="-", lw=0.85, zorder=1)
    ax_d.text(0.98, 0.57, "Uncontrolled full set (separate cohort)", ha="right", va="top",
              fontsize=5.6, color="#8E5C6D", style="italic")

    for i, r in sub_d.iterrows():
        yc = y_coords[i]
        val = float(r["auroc"])
        el, eh = float(r["err_low"]), float(r["err_high"])
        is_conf = (r["row_key"] == "pu_full_temp_confounder")
        col = COL["Confounder"] if is_conf else (COL["DisorderNet"] if i == 0 else COL["Occupancy entropy"])
        mk = "D" if is_conf else "o"
        ax_d.errorbar(
            val, yc, xerr=[[el], [eh]], fmt=mk, color=col, ms=5.3 if not is_conf else 4.9,
            elinewidth=1.1, capsize=2.3, capthick=0.85,
            markeredgecolor="white", markeredgewidth=0.5, zorder=4,
        )
        # Consistent half-up 3-decimal rounding (0.5165 -> 0.517)
        val_txt = f"{val + 1e-9:.3f}"
        ax_d.text(val + eh + 0.018, yc, val_txt, ha="left", va="center",
                  fontsize=6.5, fontweight="bold" if i in (0, 3) else "normal",
                  color=col if i in (0, 3) else "#555555")

    ax_d.set_yticks(y_coords)
    ax_d.set_yticklabels([
        "Plastic crystals\n(n = 40)",
        "Organic PT, pre-$T_{\\mathrm{tr}}$\n(n = 326)",
        "General solid–solid\n(n = 1,152)",
        "Measurement $T$ alone\n(full set, n = 390)",
    ], fontsize=6.5)
    ax_d.set_xlim(0.35, 0.99)
    ax_d.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    ax_d.set_ylim(-0.60, 3.92)
    ax_d.set_xlabel("Zero-shot AUROC (95% bootstrap CI)")
    ax_d.set_title("Scope of phase-transition screening", pad=8)
    ax_d.text(0.98, 3.80, "Occupancy entropy (fixed 200 K)", ha="right", va="top",
              fontsize=5.8, color=COL["DisorderNet"], style="italic")
    # Align `d` vertically with `b` (shifted cleanly left of y-tick labels)
    fig.text(x_right_lbl, box_d.y1 + 0.026, "d", fontsize=11.0, fontweight="bold", va="top", ha="left", color="#111111")

    # =========================================================================
    # PANEL e: Representative screened molecules (Two clearly separated groups)
    # =========================================================================
    b0 = gs_r3[0, 0].get_position(fig)
    b2 = gs_r3[0, 2].get_position(fig)
    b3 = gs_r3[0, 3].get_position(fig)
    b4 = gs_r3[0, 4].get_position(fig)
    y_title = b0.y1 + 0.056
    y_hdr = b0.y1 + 0.020

    fig.text(x_left_lbl, y_title + 0.005, "e", fontsize=11.0, fontweight="bold", va="top", ha="left", color="#111111")
    fig.text(0.52, y_title + 0.003, "Representative screened molecules",
             ha="center", va="top", fontsize=8.4, fontweight="bold", color="#111111")

    # Two distinct group headers + clean thin horizontal rules + light vertical divider
    fig.text(0.5 * (b0.x0 + b2.x1), y_hdr + 0.005, "DisorderNet Top-100",
             ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=COL["DisorderNet"])
    fig.text(0.5 * (b3.x0 + b4.x1), y_hdr + 0.005, "Control benchmarks",
             ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#666666")
    fig.add_artist(plt.Line2D([b0.x0 + 0.005, b2.x1 - 0.005], [y_hdr, y_hdr],
                              color=COL["DisorderNet"], lw=1.1, alpha=0.85))
    fig.add_artist(plt.Line2D([b3.x0 + 0.005, b4.x1 - 0.005], [y_hdr, y_hdr],
                              color="#A6A6A6", lw=1.1, alpha=0.85))
    x_div = 0.5 * (b2.x1 + b3.x0)
    fig.add_artist(plt.Line2D([x_div, x_div], [b0.y0 - 0.028, y_hdr + 0.014],
                              color="#D5DCE2", lw=0.95, linestyle="--"))

    gallery_specs = [
        ("FEWNUT", "FEWNUT", "Nateglinide", "Drug polymorphism", COL["DisorderNet"]),
        ("XOSLUP", "XOSLUP", "Dibenzo-rubicene", "Rigid aromatic polymorphism", COL["DisorderNet"]),
        ("TETBBZ02", "TETBBZ02", "1,2,4,5-Tetrabromobenzene", "Thermosalient crystal", COL["DisorderNet"]),
        ("SEGRAB", "SEGRAB (Random)", r"$o$-Carborane (B$_{10}$C$_2$)", "Plastic crystal", "#666666"),
        ("DIVKIC03", "DIVKIC03 (Geom.)", "Hexa-$t$-butyldisilane", "Solid-state phase transition", "#947B58"),
    ]
    for i, (rc, top_lbl, chem_name, phenom, accent) in enumerate(gallery_specs):
        ax_m = fig.add_subplot(gs_r3[0, i])
        if rc == "SEGRAB":
            draw_3d_cage(ax_m, s_dir / "SEGRAB_3d_cage.json")
        else:
            ax_m.axis("off")
            ax_m.imshow(render_bw_mol(s_dir / f"{rc}.mol", size=(380, 175)), aspect="equal")
        ax_m.text(0.50, -0.02, top_lbl, transform=ax_m.transAxes, ha="center", va="top",
                  fontsize=6.5, fontweight="bold", color=accent)
        ax_m.text(0.50, -0.16, chem_name, transform=ax_m.transAxes, ha="center", va="top",
                  fontsize=6.0, color="#222222")
        ax_m.text(0.50, -0.30, phenom, transform=ax_m.transAxes, ha="center", va="top",
                  fontsize=5.8, style="italic", color="#555555")

    for stem in out_stems:
        for ext in ("svg", "pdf", "png"):
            p = Path(f"{stem}.{ext}")
            p.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.07, facecolor="white")
        print(f"[Saved] {stem}.{{svg,pdf,png}}", flush=True)
    plt.close(fig)


def main():
    build_fig6([BUNDLE_DIR / "Fig6_preview", OUT_MAIN])


if __name__ == "__main__":
    main()
