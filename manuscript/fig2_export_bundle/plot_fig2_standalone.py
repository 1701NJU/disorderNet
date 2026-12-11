#!/usr/bin/env python3
"""
Standalone Nature Communications / JACS Figure 2 Renderer
Reads EXCLUSIVELY from `/data/disorderGNN/manuscript/fig2_export_bundle/` CSVs + PDBs
so you can freely customize layout, fonts, or drop in Mercury/Olex2/VESTA/Blender PNGs for Panel c!

Usage:
  python plot_fig2_standalone.py
  # Optional: pass pre-rendered Mercury/Olex2/Blender PNGs for TEVGEI & KUWBEL:
  python plot_fig2_standalone.py --tevgei-png TEVGEI_mercury.png --kuwbel-png KUWBEL_mercury.png
"""

import argparse
import io as pyio
import json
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
from scipy.spatial import cKDTree

RDLogger.DisableLog("rdApp.*")

BUNDLE_DIR = Path(__file__).resolve().parent
OUT_MAIN = Path("/data/disorderGNN/manuscript/figures/Fig2_conformational_competition")

# Unified paper-wide low-saturation scientific palette
COL = {
    "DisorderNet": "#307C9C",
    "Conformer_A": "#307C9C",
    "Conformer_B": "#DCA05E",
    "Isolated": "#A6A6A6",
    "XGBoost": "#C58C9E",
    "Experiment": "#262626",
    "Skeleton": "#8A8F98",
    "Shell": "#CFD4DA",
}

ELEM_COLOR = {
    "C": "#8A8F98",   # Neutral grey shared skeleton
    "N": "#4B6FA5",   # Muted blue-steel N
    "O": "#C05656",   # Muted coral O
    "Si": "#B69B74",  # Warm tan Si
    "Al": "#8F6CAE",  # Distinct muted violet Al metal center
    "P": "#D17B3A",   # Muted orange-ochre P
    "S": "#C9AD4B",
}


def set_nature_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.8,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    })


def panel_lbl(ax, ch, x=-0.13, y=1.08):
    ax.text(x, y, ch, transform=ax.transAxes, fontsize=12.5, fontweight="bold",
            va="top", ha="left", color="#111111")


def parse_multichain_pdb(pdb_path: Path):
    """Parse exported multichain PDB (S=skeleton, A=Conf A, B=Conf B, E=shell) + CONECT."""
    atoms = {}
    bonds = []
    for line in pdb_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("HETATM") or line.startswith("ATOM  "):
            serial = int(line[6:11])
            chain = line[21].strip()
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            elem = line[76:78].strip()
            atoms[serial] = {"chain": chain, "pos": np.array([x, y, z]), "elem": elem}
        elif line.startswith("CONECT"):
            u = int(line[6:11])
            rest = line[11:]
            for k in range(0, len(rest), 5):
                chunk = rest[k:k + 5].strip()
                if chunk:
                    v = int(chunk)
                    if u < v:
                        bonds.append((u, v))
    return atoms, bonds


def render_crystal_3d_clean(ax, pdb_path: Path, contacts_df: pd.DataFrame, refcode: str, custom_png: str = None):
    """Borderless, pure-white crystallography-style ball-and-stick render (or drops in Mercury/Blender PNG)."""
    ax.axis("off")
    ax.set_facecolor("white")

    if custom_png and Path(custom_png).exists():
        img = Image.open(custom_png)
        ax.imshow(img, aspect="equal")
        return

    atoms, bonds = parse_multichain_pdb(pdb_path)
    # PCA projection anchored on the host molecule (S + A + B)
    host_serials = [s for s, a in atoms.items() if a["chain"] in ("S", "A", "B")]
    host_pts = np.array([atoms[s]["pos"] for s in host_serials])
    ctr = host_pts.mean(axis=0)
    _, _, Vt = np.linalg.svd(host_pts - ctr, full_matrices=False)
    basis = Vt[:3].T
    if np.linalg.det(basis) < 0:
        basis[:, 2] *= -1
    # Slight oblique tilt for clean 3D depth separation
    ang = np.deg2rad(14.0)
    Rt = np.array([[np.cos(ang), 0, np.sin(ang)], [0, 1, 0], [-np.sin(ang), 0, np.cos(ang)]])
    basis = basis @ Rt

    proj = {s: (a["pos"] - ctr) @ basis for s, a in atoms.items()}
    hp = np.array([proj[s] for s in host_serials])
    pad = 1.65
    xmin, xmax = hp[:, 0].min() - pad, hp[:, 0].max() + pad
    ymin, ymax = hp[:, 1].min() - pad, hp[:, 1].max() + pad

    # 1. Surrounding crystal shell (Chain E): translucent soft grey, clipped to clean viewport
    in_shell = {
        s for s, a in atoms.items()
        if a["chain"] == "E" and (xmin - 0.5 <= proj[s][0] <= xmax + 0.5) and (ymin - 0.5 <= proj[s][1] <= ymax + 0.5)
    }
    for u, v in bonds:
        if u in in_shell and v in in_shell:
            ax.plot([proj[u][0], proj[v][0]], [proj[u][1], proj[v][1]],
                    color="#CFD4DA", lw=1.0, alpha=0.42, solid_capstyle="round", zorder=1)
    for s in in_shell:
        ax.scatter(proj[s][0], proj[s][1], s=24, color="#D5DAE0", edgecolor="#B8BFC7",
                   lw=0.35, alpha=0.40, zorder=2)

    # 2. Key intermolecular contacts (<3.8 A, top 2 per conformer) as fine dashed lines
    sub_ct = contacts_df[contacts_df["refcode"] == refcode]
    for conf_ch, ccol in [("A", COL["Conformer_A"]), ("B", COL["Conformer_B"])]:
        top_c = sub_ct[sub_ct["conformer"] == conf_ch].sort_values("distance_A").head(2)
        for _, r in top_c.iterrows():
            su = int(r["mobile_serial_in_multichain_pdb"])
            sv = int(r["env_serial_in_multichain_pdb"])
            if su in proj and sv in proj:
                ax.plot([proj[su][0], proj[sv][0]], [proj[su][1], proj[sv][1]],
                        color=ccol, linestyle=(0, (3.0, 2.5)), lw=1.05, alpha=0.82, zorder=3)

    # 3. Host bonds & atoms (depth-sorted ball-and-stick with soft specular highlight)
    zvals = hp[:, 2]
    zmin, zmax = float(zvals.min()), float(zvals.max())
    zspan = max(zmax - zmin, 1e-5)

    draw_items = []
    for u, v in bonds:
        cu, cv = atoms[u]["chain"], atoms[v]["chain"]
        if cu == "E" or cv == "E":
            continue
        zm = 0.5 * (proj[u][2] + proj[v][2])
        if cu == "A" or cv == "A":
            bcol, blw, balp = COL["Conformer_A"], 2.3, 0.94
        elif cu == "B" or cv == "B":
            bcol, blw, balp = COL["Conformer_B"], 2.1, 0.88
        else:
            bcol, blw, balp = "#9AA0A8", 1.9, 0.90
        draw_items.append((zm - 0.02, "bond", u, v, bcol, blw, balp))

    for s in host_serials:
        ch = atoms[s]["chain"]
        el = atoms[s]["elem"]
        zm = proj[s][2]
        dep = (zm - zmin) / zspan
        if ch == "A":
            acol, sz, alp = COL["Conformer_A"], 46 + 26 * dep, 0.96
        elif ch == "B":
            acol, sz, alp = COL["Conformer_B"], 44 + 24 * dep, 0.90
        else:
            acol = ELEM_COLOR.get(el, "#8A8F98")
            base_sz = 68 if el in ("Al", "Si", "P") else 34
            sz, alp = base_sz + 24 * dep, 0.94
        draw_items.append((zm, "atom", s, el, acol, sz, alp))

    draw_items.sort(key=lambda t: t[0])
    for item in draw_items:
        if item[1] == "bond":
            _, _, u, v, bcol, blw, balp = item
            ax.plot([proj[u][0], proj[v][0]], [proj[u][1], proj[v][1]],
                    color=bcol, lw=blw, alpha=balp, solid_capstyle="round", zorder=5)
        else:
            _, _, s, el, acol, sz, alp = item
            xx, yy = proj[s][0], proj[s][1]
            ax.scatter(xx, yy, s=sz, color=acol, edgecolor="#FFFFFF", lw=0.65, alpha=alp, zorder=6)
            # Label metal center Al cleanly
            if el == "Al":
                ax.text(xx, yy, "Al", ha="center", va="center", fontsize=5.6,
                        fontweight="bold", color="white", zorder=7)

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal", adjustable="datalim")


def draw_occupancy_bars(ax, df_bars: pd.DataFrame, refcode: str, show_ylabels: bool = True, show_legend: bool = False):
    """Three crisp horizontal stacked occupancy bars (Experiment / DisorderNet / Isolated) — zero ✓/✗."""
    sub = df_bars[df_bars["refcode"] == refcode].set_index("source")
    rows = ["Experiment", "DisorderNet", "Isolated"]
    y_pos = np.arange(len(rows))[::-1]
    bar_h = 0.54

    for i, src in enumerate(rows):
        pA = float(sub.loc[src, "p_conformer_A"])
        pB = float(sub.loc[src, "p_conformer_B"])
        ax.barh(y_pos[i], pA, height=bar_h, color=COL["Conformer_A"], edgecolor="white", lw=0.8,
                label="Conformer A" if (show_legend and i == 0) else None)
        ax.barh(y_pos[i], pB, left=pA, height=bar_h, color=COL["Conformer_B"], edgecolor="white", lw=0.8,
                label="Conformer B" if (show_legend and i == 0) else None)
        ax.text(1.04, y_pos[i], f"{pA:.2f}", va="center", ha="left", fontsize=7.6,
                fontweight="bold" if src in ("Experiment", "DisorderNet") else "normal",
                color=COL["Experiment"] if src == "Experiment" else (COL["DisorderNet"] if src == "DisorderNet" else "#666666"))

    ax.axvline(0.5, color="#FFFFFF", linestyle=":", lw=1.0, alpha=0.95)
    ax.set_yticks(y_pos)
    if show_ylabels:
        ax.set_yticklabels(rows, fontsize=7.6, color="#262626")
    else:
        ax.set_yticklabels([])
    ax.set_xlim(0.0, 1.26)
    ax.set_ylim(-0.55, 2.55)
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0, pad=5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    if show_legend:
        ax.legend(loc="upper center", bbox_to_anchor=(1.08, -0.06), ncol=2,
                  frameon=False, fontsize=7.6, handlelength=1.3, columnspacing=1.4)


def render_cevpok_disordered_bpe_img():
    """Render clean ChemDraw/ACS-style black-and-white 2D structure of actual disordered 4,4'-bpe."""
    mol = Chem.MolFromSmiles("c1ccncc1/C=C/c2ccncc2")
    AllChem.Compute2DCoords(mol)
    patt = Chem.MolFromSmarts("[CH]=[CH]")
    hit_atoms = list(mol.GetSubstructMatch(patt))
    hit_bonds = [mol.GetBondBetweenAtoms(hit_atoms[0], hit_atoms[1]).GetIdx()] if len(hit_atoms) == 2 else []

    drawer = rdMolDraw2D.MolDraw2DCairo(460, 175)
    opts = drawer.drawOptions()
    opts.bondLineWidth = 1.9
    opts.minFontSize = 15
    opts.padding = 0.14
    opts.clearBackground = True
    opts.useBWAtomPalette()  # Crisp ChemDraw black-and-white style
    hl_acols = {a: (0.188, 0.486, 0.612, 0.28) for a in hit_atoms}
    hl_bcols = {b: (0.188, 0.486, 0.612, 0.48) for b in hit_bonds}
    drawer.DrawMolecule(mol, highlightAtoms=hit_atoms, highlightBonds=hit_bonds,
                        highlightAtomColors=hl_acols, highlightBondColors=hl_bcols)
    drawer.FinishDrawing()
    return Image.open(pyio.BytesIO(drawer.GetDrawingText()))


def build_fig2(out_stems, tevgei_png=None, kuwbel_png=None):
    set_nature_style()
    df_a = pd.read_csv(BUNDLE_DIR / "panel_a_conformer_selection.csv")
    df_b = pd.read_csv(BUNDLE_DIR / "panel_b_occupancy_calibration.csv")
    b_sum = json.loads((BUNDLE_DIR / "panel_b_summary.json").read_text(encoding="utf-8"))
    df_bars = pd.read_csv(BUNDLE_DIR / "panel_c_occupancy_bars.csv")
    df_ct = pd.read_csv(BUNDLE_DIR / "panel_c_contacts.csv")
    df_d = pd.read_csv(BUNDLE_DIR / "panel_d_cevpok_vt.csv")

    fig = plt.figure(figsize=(11.6, 8.6), facecolor="white")
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.0, 1.16], hspace=0.38, wspace=0.30)

    # =========================================================================
    # PANEL a: Point–Line Conformer Selection Plot with 95% Cluster-Bootstrap CIs
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    sub_order = ["all_structures", "geometry_matched", "bond_matched", "rare_metals"]
    x_lbls = ["All structures", "Geometry-\nmatched", "Bond-\nmatched", "Rare metals\n(n = 83)"]
    x_base = np.arange(len(sub_order), dtype=float)

    model_styles = [
        ("DisorderNet", COL["DisorderNet"], "o", "-", 2.0, 6.2, +0.06, 5),
        ("Isolated molecule", COL["Isolated"], "s", "--", 1.6, 5.5, 0.00, 4),
        ("XGBoost", COL["XGBoost"], "^", ":", 1.6, 5.8, -0.06, 3),
    ]
    for mlbl, col, mk, ls, lw, ms, dx, zo in model_styles:
        sub_m = df_a[df_a["model_label"] == mlbl].set_index("subset_key").loc[sub_order]
        ys = sub_m["accuracy_pct"].to_numpy()
        yerr = np.vstack([sub_m["acc_err_low_pct"].to_numpy(), sub_m["acc_err_high_pct"].to_numpy()])
        ax_a.errorbar(
            x_base + dx, ys, yerr=yerr, color=col, marker=mk, linestyle=ls,
            lw=lw, ms=ms, capsize=2.8, capthick=0.95, elinewidth=1.05,
            markeredgecolor="white", markeredgewidth=0.6, label=mlbl, zorder=zo,
        )

    ax_a.axhline(50.0, color="#CCCCCC", linestyle="--", lw=0.9, zorder=1)
    ax_a.text(3.32, 51.0, "Chance", fontsize=6.8, color="#999999", ha="right", va="bottom")
    ax_a.set_xticks(x_base)
    ax_a.set_xticklabels(x_lbls, fontsize=7.9)
    ax_a.set_xlim(-0.35, 3.38)
    ax_a.set_ylim(48, 96)
    ax_a.set_yticks([50, 60, 70, 80, 90])
    ax_a.set_ylabel("Conformer selection accuracy (%)")
    ax_a.set_title("Conformer selection", pad=10)
    ax_a.legend(loc="lower left", frameon=False, fontsize=7.8, handlelength=2.0)
    ax_a.grid(axis="y", linestyle=":", alpha=0.40)
    panel_lbl(ax_a, "a", x=-0.14, y=1.09)

    # =========================================================================
    # PANEL b: Minimalist Occupancy Calibration Curve + Per-Bin 95% CIs
    # =========================================================================
    ax_b = fig.add_subplot(gs[0, 1])
    mp = df_b["mean_pred"].to_numpy()
    mt = df_b["mean_true"].to_numpy()
    cnt = df_b["count"].to_numpy(dtype=float)
    yerr_b = np.vstack([df_b["err_low"].to_numpy(), df_b["err_high"].to_numpy()])

    ax_b.plot([0, 1], [0, 1], color="#999999", linestyle="--", lw=1.0, zorder=1)
    ax_b.plot(mp, mt, color=COL["DisorderNet"], lw=1.8, zorder=3)
    ax_b.errorbar(mp, mt, yerr=yerr_b, fmt="none", ecolor=COL["DisorderNet"],
                  elinewidth=1.0, capsize=2.2, alpha=0.85, zorder=3)
    sizes = 20.0 + 125.0 * (cnt / cnt.max())
    ax_b.scatter(mp, mt, s=sizes, color=COL["DisorderNet"], edgecolor="white", lw=0.8, zorder=4)

    ax_b.text(0.95, 0.08, f"MAE = {b_sum['mae']:.4f}\nECE = {b_sum['ece']:.4f}",
              transform=ax_b.transAxes, ha="right", va="bottom", fontsize=8.3,
              color=COL["Experiment"], linespacing=1.4)
    ax_b.set_xlim(0.0, 1.0)
    ax_b.set_ylim(0.0, 1.0)
    ax_b.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_b.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_b.set_xlabel("Predicted occupancy")
    ax_b.set_ylabel("Experimental occupancy")
    ax_b.set_title("Occupancy calibration", pad=10)
    ax_b.grid(linestyle=":", alpha=0.38)
    panel_lbl(ax_b, "b", x=-0.14, y=1.09)

    # =========================================================================
    # PANEL c: Crystal-Environment Effects (Borderless 3D + Stacked Occupancy Bars)
    # =========================================================================
    gs_c = gridspec.GridSpecFromSubplotSpec(
        3, 2, subplot_spec=gs[1, 0], height_ratios=[0.16, 1.05, 0.44], hspace=0.14, wspace=0.14
    )
    ax_ch = fig.add_subplot(gs_c[0, :])
    ax_ch.axis("off")
    ax_ch.text(0.5, 0.85, "Crystal-environment effects", ha="center", va="center",
               fontsize=9.8, fontweight="bold", color="#111111")
    panel_lbl(ax_ch, "c", x=-0.14, y=1.35)

    struct_dir = BUNDLE_DIR / "panel_c_structures"
    for idx_c, (rc, lbl_c, custom_p) in enumerate([
        ("TEVGEI", "TEVGEI (296 K)", tevgei_png),
        ("KUWBEL", "KUWBEL (153 K)", kuwbel_png),
    ]):
        ax_3d = fig.add_subplot(gs_c[1, idx_c])
        render_crystal_3d_clean(ax_3d, struct_dir / f"{rc}_full_overlay_multichain.pdb", df_ct, rc, custom_p)
        ax_3d.set_title(lbl_c, fontsize=8.4, fontweight="bold", color="#262626", pad=3)

        ax_bar = fig.add_subplot(gs_c[2, idx_c])
        draw_occupancy_bars(ax_bar, df_bars, rc, show_ylabels=(idx_c == 0), show_legend=(idx_c == 0))

    # =========================================================================
    # PANEL d: Temperature-Dependent Disorder (CEVPOK 156-298 K + Disordered 4,4'-bpe Inset)
    # =========================================================================
    ax_d = fig.add_subplot(gs[1, 1])
    Ts = df_d["temperature_K"].to_numpy()
    ax_d.plot(Ts, df_d["exp_p_max"], color=COL["Experiment"], marker="o", lw=1.9, ms=6.0,
              markeredgecolor="white", markeredgewidth=0.6, label="Experiment", zorder=5)
    ax_d.plot(Ts, df_d["disordernet_p_max"], color=COL["DisorderNet"], marker="s", linestyle="--",
              lw=1.8, ms=5.5, markeredgecolor="white", markeredgewidth=0.6, label="DisorderNet", zorder=4)
    ax_d.plot(Ts, df_d["isolated_p_max"], color=COL["Isolated"], marker="^", linestyle=":",
              lw=1.5, ms=5.4, markeredgecolor="white", markeredgewidth=0.5, label="Isolated molecule", zorder=3)

    ax_d.set_xlabel("Temperature (K)")
    ax_d.set_ylabel("Major-conformer occupancy")
    ax_d.set_xlim(145, 310)
    ax_d.set_ylim(0.58, 0.90)
    ax_d.set_yticks([0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90])
    ax_d.set_title("Temperature-dependent disorder", pad=10)
    ax_d.legend(loc="lower left", frameon=False, fontsize=7.8, handlelength=2.0)
    ax_d.grid(linestyle=":", alpha=0.38)

    # Compact ChemDraw-style inset showing the ACTUAL disordered 4,4'-bpe olefin molecule
    ax_in = ax_d.inset_axes([0.46, 0.56, 0.51, 0.36])
    ax_in.axis("off")
    ax_in.imshow(render_cevpok_disordered_bpe_img(), aspect="equal")
    ax_in.text(0.5, -0.04, "CEVPOK (disordered 4,4'-bpe)", transform=ax_in.transAxes,
               ha="center", va="top", fontsize=7.0, color="#444444", style="italic")
    panel_lbl(ax_d, "d", x=-0.14, y=1.09)

    for stem in out_stems:
        for ext in ("pdf", "png"):
            p = Path(f"{stem}.{ext}")
            p.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.12, facecolor="white")
        print(f"[Saved] {stem}.{{pdf,png}}", flush=True)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Standalone Figure 2 publication renderer.")
    parser.add_argument("--tevgei-png", default=None, help="Optional Mercury/Olex2/VESTA/Blender render of TEVGEI")
    parser.add_argument("--kuwbel-png", default=None, help="Optional Mercury/Olex2/VESTA/Blender render of KUWBEL")
    args = parser.parse_args()
    build_fig2(
        [BUNDLE_DIR / "Fig2_preview", OUT_MAIN],
        tevgei_png=args.tevgei_png,
        kuwbel_png=args.kuwbel_png,
    )


if __name__ == "__main__":
    main()
