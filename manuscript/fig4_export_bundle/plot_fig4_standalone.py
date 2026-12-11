#!/usr/bin/env python3
"""
Standalone Nature Communications / JACS Figure 4 Renderer (210 mm x 172 mm, Arial, SVG/PDF/PNG)
Reads EXCLUSIVELY from `/data/disorderGNN/manuscript/fig4_export_bundle/` CSVs + intact-molecule PDBs.

Usage:
  python plot_fig4_standalone.py
  # Optional: drop in your own Mercury / Olex2 / VESTA / Blender 3D renders:
  python plot_fig4_standalone.py --enekoa-png ENEKOA_mercury.png \
                                 --bokrom-png BOKROM_mercury.png \
                                 --piroxicam-overlay-png Piroxicam_overlay_mercury.png
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from PIL import Image

BUNDLE_DIR = Path(__file__).resolve().parent
OUT_MAIN = Path("/data/disorderGNN/manuscript/figures/Fig4_principles_and_cs4")

MM = 1.0 / 25.4  # inches per mm

# Unified paper-wide low-saturation palette
COL = {
    "DisorderNet": "#307C9C",
    "ConfA": "#307C9C",
    "Polar": "#307C9C",
    "vdW": "#DCA05E",
    "ConfB": "#DCA05E",
    "MinDist": "#B9A07D",
    "Random": "#A6A6A6",
    "Aromatic": "#58A68E",
    "Partner": "#58A68E",
    "Skeleton": "#808080",
    "HostShell": "#D5DCE2",
    "HostBar": "#9AA6B2",
    "Dark": "#262626",
}


def set_nature_a4_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 7.5,
        "axes.titlesize": 8.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.8,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "legend.fontsize": 7.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.80,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "svg.fonttype": "none",  # Keep text cleanly editable as Arial in Illustrator/Inkscape!
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    })


def panel_lbl(ax, ch, x=-0.14, y=1.10):
    ax.text(x, y, ch, transform=ax.transAxes, fontsize=11.5, fontweight="bold",
            va="top", ha="left", color="#111111")


def parse_pdb(pdb_path: Path):
    atoms = {}
    bonds = []
    for line in pdb_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("HETATM") or line.startswith("ATOM  "):
            ser = int(line[6:11])
            ch = line[21].strip()
            res = int(line[22:26])
            x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
            el = line[76:78].strip()
            atoms[ser] = {"chain": ch, "res": res, "pos": np.array([x, y, z]), "elem": el}
        elif line.startswith("CONECT"):
            u = int(line[6:11])
            rest = line[11:]
            for k in range(0, len(rest), 5):
                s = rest[k:k + 5].strip()
                if s:
                    v = int(s)
                    if u < v:
                        bonds.append((u, v))
    return atoms, bonds


def render_intact_panel_c(ax, pdb_path: Path, contacts_df: pd.DataFrame, refcode: str, custom_png: str = None):
    """Pure-white borderless INTACT whole-molecule render for ENEKOA & BOKROM."""
    ax.axis("off")
    ax.set_facecolor("white")

    if custom_png and Path(custom_png).exists():
        ax.imshow(Image.open(custom_png), aspect="equal")
        return

    atoms, bonds = parse_pdb(pdb_path)
    host_ser = [s for s, a in atoms.items() if a["chain"] in ("S", "A", "B")]
    host_pts = np.array([atoms[s]["pos"] for s in host_ser])
    ctr = host_pts.mean(axis=0)
    _, _, Vt = np.linalg.svd(host_pts - ctr, full_matrices=False)
    basis = Vt[:3].T
    if np.linalg.det(basis) < 0:
        basis[:, 2] *= -1
    ang = np.deg2rad(16.0)
    Rt = np.array([[np.cos(ang), 0, np.sin(ang)], [0, 1, 0], [-np.sin(ang), 0, np.cos(ang)]])
    basis = basis @ Rt

    proj = {s: (a["pos"] - ctr) @ basis for s, a in atoms.items()}
    hp = np.array([proj[s] for s in host_ser])

    # Keep the 3 closest intact host-packing molecules & closest direct partner molecules cleanly in view
    host_res_ids = sorted({a["res"] for a in atoms.values() if a["chain"] == "H"})[:3]
    part_res_ids = sorted({a["res"] for a in atoms.values() if a["chain"] == "P"})[:3]
    show_h = {s for s, a in atoms.items() if a["chain"] == "H" and a["res"] in host_res_ids}
    show_p = {s for s, a in atoms.items() if a["chain"] == "P" and a["res"] in part_res_ids}

    # 1. Intact surrounding host molecules (#D5DCE2, clear complete molecular silhouettes!)
    for u, v in bonds:
        if u in show_h and v in show_h:
            ax.plot([proj[u][0], proj[v][0]], [proj[u][1], proj[v][1]],
                    color="#BCC6D0", lw=1.15, alpha=0.62, solid_capstyle="round", zorder=1)
    for s in show_h:
        ax.scatter(proj[s][0], proj[s][1], s=14, color=COL["HostShell"],
                   edgecolor="#AEB9C4", lw=0.32, alpha=0.68, zorder=2)

    # 2. Intact direct partner molecules (#58A68E)
    for u, v in bonds:
        if u in show_p and v in show_p:
            ax.plot([proj[u][0], proj[v][0]], [proj[u][1], proj[v][1]],
                    color=COL["Partner"], lw=1.35, alpha=0.82, solid_capstyle="round", zorder=3)
    for s in show_p:
        ax.scatter(proj[s][0], proj[s][1], s=20, color=COL["Partner"],
                   edgecolor="white", lw=0.40, alpha=0.88, zorder=4)

    # 3. Representative intermolecular contacts (<3.8 A) as fine dashed lines
    sub_ct = contacts_df[contacts_df["refcode"] == refcode]
    for conf_ch, ccol in [("A", COL["ConfA"]), ("B", COL["ConfB"])]:
        top_c = sub_ct[sub_ct["conformer"] == conf_ch].sort_values("distance_A").head(2)
        for _, r in top_c.iterrows():
            su, sv = int(r["mobile_serial"]), int(r["env_serial"])
            if su in proj and (sv in show_p or sv in show_h):
                ax.plot([proj[su][0], proj[sv][0]], [proj[su][1], proj[sv][1]],
                        color=ccol, linestyle=(0, (2.6, 2.2)), lw=0.90, alpha=0.85, zorder=4)

    # 4. Central host molecule: shared skeleton (#808080), Conf A (#307C9C), Conf B (#DCA05E)
    zmin, zmax = float(hp[:, 2].min()), float(hp[:, 2].max())
    zspan = max(zmax - zmin, 1e-5)
    items = []
    for u, v in bonds:
        cu, cv = atoms[u]["chain"], atoms[v]["chain"]
        if cu not in ("S", "A", "B") or cv not in ("S", "A", "B"):
            continue
        zm = 0.5 * (proj[u][2] + proj[v][2])
        if cu == "A" or cv == "A":
            col, lw = COL["ConfA"], 1.95
        elif cu == "B" or cv == "B":
            col, lw = COL["ConfB"], 1.85
        else:
            col, lw = COL["Skeleton"], 1.65
        items.append((zm - 0.02, "bond", u, v, col, lw))
    for s in host_ser:
        ch = atoms[s]["chain"]
        zm = proj[s][2]
        dep = (zm - zmin) / zspan
        if ch == "A":
            col, sz = COL["ConfA"], 26 + 14 * dep
        elif ch == "B":
            col, sz = COL["ConfB"], 24 + 13 * dep
        else:
            col, sz = COL["Skeleton"], 20 + 11 * dep
        items.append((zm, "atom", s, col, sz))

    items.sort(key=lambda t: t[0])
    for it in items:
        if it[1] == "bond":
            _, _, u, v, col, lw = it
            ax.plot([proj[u][0], proj[v][0]], [proj[u][1], proj[v][1]],
                    color=col, lw=lw, alpha=0.95, solid_capstyle="round", zorder=6)
        else:
            _, _, s, col, sz = it
            ax.scatter(proj[s][0], proj[s][1], s=sz, color=col, edgecolor="white", lw=0.50, alpha=0.96, zorder=7)

    # Frame snugly around host + immediate intact neighbors
    vis_pts = np.array([proj[s][:2] for s in (set(host_ser) | show_p | show_h)])
    # Blend host bbox with neighbor bbox so central host stays prominent while intact neighbors remain clearly visible
    hx0, hx1 = hp[:, 0].min(), hp[:, 0].max()
    hy0, hy1 = hp[:, 1].min(), hp[:, 1].max()
    pad_x = max(3.0, 0.35 * (hx1 - hx0))
    pad_y = max(2.8, 0.35 * (hy1 - hy0))
    ax.set_xlim(max(vis_pts[:, 0].min() - 0.6, hx0 - pad_x), min(vis_pts[:, 0].max() + 0.6, hx1 + pad_x))
    ax.set_ylim(max(vis_pts[:, 1].min() - 0.6, hy0 - pad_y), min(vis_pts[:, 1].max() + 0.6, hy1 + pad_y))
    ax.set_aspect("equal", adjustable="datalim")


def render_intact_overlay_panel_d(ax, pdb_path: Path, custom_png: str = None):
    """Pure-white borderless intact-molecule crystal-packing overlay of Piroxicam DIKCOQ vs CEKMIQ."""
    ax.axis("off")
    ax.set_facecolor("white")

    if custom_png and Path(custom_png).exists():
        ax.imshow(Image.open(custom_png), aspect="equal")
        return

    atoms, bonds = parse_pdb(pdb_path)
    core_ser = [s for s, a in atoms.items() if a["chain"] in ("S", "A", "B")]
    core_pts = np.array([atoms[s]["pos"] for s in core_ser])
    ctr = core_pts.mean(axis=0)
    _, _, Vt = np.linalg.svd(core_pts - ctr, full_matrices=False)
    basis = Vt[:3].T
    if np.linalg.det(basis) < 0:
        basis[:, 2] *= -1
    ang = np.deg2rad(14.0)
    Rt = np.array([[np.cos(ang), 0, np.sin(ang)], [0, 1, 0], [-np.sin(ang), 0, np.cos(ang)]])
    basis = basis @ Rt
    proj = {s: (a["pos"] - ctr) @ basis for s, a in atoms.items()}

    # Show top 2 closest intact surrounding host molecules from DIKCOQ (Chain X, blue) & CEKMIQ (Chain Y, orange)
    x_res = sorted({a["res"] for a in atoms.values() if a["chain"] == "X"})[:2]
    y_res = sorted({a["res"] for a in atoms.values() if a["chain"] == "Y"})[:2]
    show_x = {s for s, a in atoms.items() if a["chain"] == "X" and a["res"] in x_res}
    show_y = {s for s, a in atoms.items() if a["chain"] == "Y" and a["res"] in y_res}

    # Surrounding intact lattice molecules (translucent blue vs translucent orange sticks!)
    for u, v in bonds:
        if u in show_x and v in show_x:
            ax.plot([proj[u][0], proj[v][0]], [proj[u][1], proj[v][1]],
                    color=COL["ConfA"], lw=1.2, alpha=0.45, solid_capstyle="round", zorder=1)
        elif u in show_y and v in show_y:
            ax.plot([proj[u][0], proj[v][0]], [proj[u][1], proj[v][1]],
                    color=COL["ConfB"], lw=1.2, alpha=0.48, linestyle="--", solid_capstyle="round", zorder=2)
    for s in show_x:
        ax.scatter(proj[s][0], proj[s][1], s=11, color=COL["ConfA"], alpha=0.42, edgecolor="none", zorder=2)
    for s in show_y:
        ax.scatter(proj[s][0], proj[s][1], s=11, color=COL["ConfB"], alpha=0.46, edgecolor="none", zorder=3)

    # Central rigid core (#808080) + DIKCOQ Conf A wing (#307C9C) + CEKMIQ Conf B wing (#DCA05E)
    for u, v in bonds:
        cu, cv = atoms[u]["chain"], atoms[v]["chain"]
        if cu not in ("S", "A", "B") or cv not in ("S", "A", "B"):
            continue
        if cu == "A" or cv == "A":
            col, lw, ls = COL["ConfA"], 2.0, "-"
        elif cu == "B" or cv == "B":
            col, lw, ls = COL["ConfB"], 1.9, "-"
        else:
            col, lw, ls = COL["Skeleton"], 1.8, "-"
        ax.plot([proj[u][0], proj[v][0]], [proj[u][1], proj[v][1]],
                color=col, lw=lw, linestyle=ls, alpha=0.96, solid_capstyle="round", zorder=6)
    for s in core_ser:
        ch = atoms[s]["chain"]
        col = COL["Skeleton"] if ch == "S" else (COL["ConfA"] if ch == "A" else COL["ConfB"])
        sz = 22 if ch == "S" else 26
        ax.scatter(proj[s][0], proj[s][1], s=sz, color=col, edgecolor="white", lw=0.45, alpha=0.98, zorder=7)

    # Clean legend inside open upper-left white space (borderless, zero overlap with lattice rings!)
    ax.plot([], [], color=COL["ConfA"], lw=1.6, label="DIKCOQ (Conf A + lattice)")
    ax.plot([], [], color=COL["ConfB"], lw=1.6, linestyle="--", label="CEKMIQ (Conf B + lattice)")
    ax.legend(loc="upper left", frameon=False, fontsize=6.4, handlelength=1.6)

    hp = np.array([proj[s][:2] for s in core_ser])
    vis = np.array([proj[s][:2] for s in (set(core_ser) | show_x | show_y)])
    ax.set_xlim(max(vis[:, 0].min() - 0.8, hp[:, 0].min() - 4.2), min(vis[:, 0].max() + 0.8, hp[:, 0].max() + 4.2))
    ax.set_ylim(max(vis[:, 1].min() - 0.8, hp[:, 1].min() - 3.6), min(vis[:, 1].max() + 0.8, hp[:, 1].max() + 4.2))
    ax.set_aspect("equal", adjustable="datalim")


def build_fig4(out_stems, enekoa_png=None, bokrom_png=None, piroxicam_overlay_png=None):
    set_nature_a4_style()
    df_a = pd.read_csv(BUNDLE_DIR / "panel_a_crystal_contact_sensitivity.csv")
    df_b = pd.read_csv(BUNDLE_DIR / "panel_b_packing_error_sensitivity.csv")
    df_bars = pd.read_csv(BUNDLE_DIR / "panel_c_direct_vs_packing_bars.csv")
    df_ct = pd.read_csv(BUNDLE_DIR / "panel_c_contacts.csv")
    df_ecdf = pd.read_csv(BUNDLE_DIR / "panel_d_288families_chamfer_ecdf.csv")

    # Exact 210 mm x 172 mm A4 working canvas (top row ~76 mm, bottom row ~96 mm)
    fig = plt.figure(figsize=(210 * MM, 172 * MM), facecolor="white")
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[76.0, 96.0], hspace=0.34, wspace=0.28)

    # =========================================================================
    # PANEL a: Vertical Point–Error-Bar Plot (Sensitivity to crystal contacts, actual n=895)
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    grp_order = ["ALL", "solvate_swap", "counterion_swap", "cocrystal_swap", "metal_partner_swap"]
    x_pos = np.array([0.0, 1.25, 2.25, 3.25, 4.25])
    grp_lbls = []
    for g in grp_order:
        r0 = df_a[df_a["group_key"] == g].iloc[0]
        grp_lbls.append(f"{r0['group_short']}\n({int(r0['n_valid_envs'])})")

    a_styles = [
        ("Polar contacts", COL["Polar"], "o", -0.18, 5.4, 5),
        ("Random contacts", COL["Random"], "s", 0.00, 4.6, 3),
        ("Aromatic contacts", COL["Aromatic"], "^", +0.18, 5.0, 4),
    ]
    for clbl, col, mk, dx, ms, zo in a_styles:
        sub = df_a[df_a["contact_label"] == clbl].set_index("group_key").loc[grp_order]
        ys = sub["mean_abs_dS"].to_numpy()
        yerr = np.vstack([sub["err_low"].to_numpy(), sub["err_high"].to_numpy()])
        ax_a.errorbar(
            x_pos + dx, ys, yerr=yerr, fmt=mk, color=col, ms=ms,
            elinewidth=1.05, capsize=2.2, capthick=0.85,
            markeredgecolor="white", markeredgewidth=0.50, label=clbl, zorder=zo,
        )

    # Subtle separator between All (895) and the 4 partner axes + clean 1.55x / 3.96x callouts
    ax_a.axvline(0.62, color="#E4E7EB", lw=0.75, zorder=0)
    r_all = df_a[(df_a["group_key"] == "ALL") & (df_a["contact_key"] == "polar")].iloc[0]
    r_met = df_a[(df_a["group_key"] == "metal_partner_swap") & (df_a["contact_key"] == "polar")].iloc[0]
    ax_a.text(x_pos[0] - 0.18, r_all["ci95_high"] + 0.011, f"{r_all['polar_over_aromatic_ratio']:.2f}×",
              ha="center", va="bottom", fontsize=6.9, color=COL["Polar"])
    ax_a.text(x_pos[4] - 0.18, r_met["ci95_high"] + 0.011, f"{r_met['polar_over_aromatic_ratio']:.2f}×",
              ha="center", va="bottom", fontsize=6.9, color=COL["Polar"])

    ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels(grp_lbls, fontsize=7.0)
    ax_a.set_xlim(-0.52, 4.78)
    ax_a.set_ylim(0.0, 0.295)
    ax_a.set_yticks([0.00, 0.05, 0.10, 0.15, 0.20, 0.25])
    ax_a.set_ylabel("Selectivity change, $|\\Delta S_{AB}|$")
    ax_a.set_title("Sensitivity to crystal contacts", pad=16)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.50, 1.13), ncol=3,
                frameon=False, handletextpad=0.35, columnspacing=1.0, fontsize=6.8)
    panel_lbl(ax_a, "a", x=-0.16, y=1.16)

    # =========================================================================
    # PANEL b: Clean Simulated Packing Perturbation Curve (Strictly Separated from CS-4!)
    # =========================================================================
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.axvspan(0.0, 1.0, color="#EEF3F6", alpha=0.85, zorder=0)
    ax_b.text(0.50, 56.5, "Small perturbations", ha="center", va="bottom", fontsize=6.8, color="#5C7080")

    b_styles = [
        ("DisorderNet", COL["DisorderNet"], "o", "-", 1.9, 5.2, 5),
        ("vdW", COL["vdW"], "s", "--", 1.5, 4.5, 4),
        ("MinDist", COL["MinDist"], "D", ":", 1.5, 4.3, 3),
    ]
    for mlbl, col, mk, ls, lw, ms, zo in b_styles:
        sub = df_b[df_b["method_label"] == mlbl].sort_values("sigma_A")
        ax_b.plot(sub["sigma_A"], sub["top1_pct"], color=col, marker=mk, linestyle=ls,
                  lw=lw, ms=ms, markeredgecolor="white", markeredgewidth=0.5, label=mlbl, zorder=zo)

    ax_b.set_xlim(-0.08, 2.62)
    ax_b.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    ax_b.set_ylim(54, 96)
    ax_b.set_yticks([60, 70, 80, 90])
    ax_b.set_xlabel("Packing perturbation $\\sigma$ (Å)")
    ax_b.set_ylabel("Top-1 ranking accuracy (%)")
    ax_b.set_title("Sensitivity to packing errors", pad=16)
    ax_b.legend(loc="upper right", frameon=False, fontsize=7.0, handlelength=2.0)
    panel_lbl(ax_b, "b", x=-0.14, y=1.16)

    # =========================================================================
    # PANEL c: Direct Contacts and Collective Packing (Intact 3D + Shared-Scale Bars)
    # =========================================================================
    gs_c = gridspec.GridSpecFromSubplotSpec(
        3, 2, subplot_spec=gs[1, 0], height_ratios=[0.14, 1.18, 0.42], hspace=0.14, wspace=0.14
    )
    ax_ch = fig.add_subplot(gs_c[0, :])
    ax_ch.axis("off")
    ax_ch.text(0.5, 0.72, "Direct contacts and collective packing", ha="center", va="center",
               fontsize=8.6, fontweight="bold", color="#111111")
    panel_lbl(ax_ch, "c", x=-0.14, y=1.22)

    c_dir = BUNDLE_DIR / "panel_c_structures"
    for idx_c, (drug_nm, rc, c_png) in enumerate([
        ("Norfloxacin", "ENEKOA", enekoa_png),
        ("Sulfaguanidine", "BOKROM", bokrom_png),
    ]):
        ax_3d = fig.add_subplot(gs_c[1, idx_c])
        render_intact_panel_c(ax_3d, c_dir / f"{rc}_intact_crystal_env.pdb", df_ct, rc, c_png)
        ax_3d.set_title(f"{drug_nm} ({rc})", fontsize=7.5, fontweight="normal", color=COL["Dark"], pad=2)

        # Shared-scale horizontal sensitivity bar chart (0 -> 3.0)
        ax_bar = fig.add_subplot(gs_c[2, idx_c])
        sub_b = df_bars[df_bars["refcode"] == rc].set_index("component")
        v_dir = float(sub_b.loc["Direct partner", "delta_S_model_sensitivity"])
        v_pak = float(sub_b.loc["Host packing", "delta_S_model_sensitivity"])
        ys_b = [1.0, 0.0]
        vals_b = [v_dir, v_pak]
        cols_b = [COL["Partner"], COL["HostBar"]]
        ax_bar.barh(ys_b, vals_b, height=0.52, color=cols_b, edgecolor="none")
        for yv, vv, cc in zip(ys_b, vals_b, cols_b):
            ax_bar.text(vv + 0.08, yv, f"+{vv:.2f}", va="center", ha="left", fontsize=6.9, color=COL["Dark"])
        ax_bar.set_xlim(0.0, 3.25)
        ax_bar.set_xticks([0, 1, 2, 3])
        ax_bar.set_yticks(ys_b)
        if idx_c == 0:
            ax_bar.set_yticklabels(["Direct partner", "Host packing"], fontsize=6.9, color=COL["Dark"])
        else:
            ax_bar.set_yticklabels([])
        ax_bar.tick_params(axis="y", length=0, pad=4)
        ax_bar.set_xlabel("Model sensitivity $\\Delta S$", fontsize=6.9)
        ax_bar.set_ylim(-0.55, 1.55)

    # =========================================================================
    # PANEL d: Crystal Packing Rearrangement (Intact Lattice Overlay + 288-Family ECDF!)
    # =========================================================================
    gs_d = gridspec.GridSpecFromSubplotSpec(
        3, 1, subplot_spec=gs[1, 1], height_ratios=[0.14, 1.08, 0.56], hspace=0.16
    )
    ax_dh = fig.add_subplot(gs_d[0])
    ax_dh.axis("off")
    ax_dh.text(0.5, 0.72, "Crystal packing rearrangement", ha="center", va="center",
               fontsize=8.6, fontweight="bold", color="#111111")
    panel_lbl(ax_dh, "d", x=-0.12, y=1.22)

    d_dir = BUNDLE_DIR / "panel_d_structures"
    ax_ov = fig.add_subplot(gs_d[1])
    render_intact_overlay_panel_d(ax_ov, d_dir / "Piroxicam_DIKCOQ_CEKMIQ_intact_overlay.pdb", piroxicam_overlay_png)
    ax_ov.set_title("Piroxicam: DIKCOQ vs CEKMIQ (Packing Chamfer distance = 1.89 Å)",
                    fontsize=7.3, fontweight="normal", color=COL["Dark"], pad=2)

    # Bottom of Panel d: Full-library 288-family Packing Chamfer distance ECDF!
    ax_ec = fig.add_subplot(gs_d[2])
    xs_e = df_ecdf["packing_chamfer_median_A"].to_numpy()
    ys_e = df_ecdf["ecdf_y"].to_numpy()
    med_c = float(np.median(xs_e))
    pct_gt1 = float((xs_e > 1.0).mean() * 100.0)
    pir_c = 1.890
    pir_y = float(np.mean(xs_e <= pir_c))

    ax_ec.step(xs_e, ys_e, where="post", color=COL["DisorderNet"], lw=1.6, zorder=3)
    ax_ec.fill_between(xs_e, 0, ys_e, step="post", color=COL["DisorderNet"], alpha=0.10, zorder=1)
    # Vertical 1.0 A threshold & median 2.05 A
    ax_ec.axvline(1.0, color="#999999", linestyle="--", lw=0.85, zorder=2)
    ax_ec.text(1.04, 0.88, f"{pct_gt1:.1f}% > 1.0 Å\n(280/288 families)",
               ha="left", va="top", fontsize=6.5, color=COL["Dark"])
    ax_ec.plot([med_c, med_c], [0.0, 0.50], color=COL["DisorderNet"], linestyle=":", lw=0.95, zorder=2)
    ax_ec.scatter([med_c], [0.50], s=24, color=COL["DisorderNet"], edgecolor="white", lw=0.6, zorder=5)
    ax_ec.annotate(f"Median = {med_c:.2f} Å", xy=(med_c, 0.50), xytext=(med_c + 0.34, 0.42),
                   ha="left", va="center", fontsize=6.6, color=COL["DisorderNet"],
                   arrowprops=dict(arrowstyle="-", color=COL["DisorderNet"], lw=0.7))
    # Highlight Piroxicam DIKCOQ-CEKMIQ cleanly to the left of the orange diamond!
    ax_ec.scatter([pir_c], [pir_y], s=26, color=COL["ConfB"], marker="D", edgecolor="white", lw=0.5, zorder=6)
    ax_ec.annotate("DIKCOQ–CEKMIQ\n(1.89 Å)", xy=(pir_c - 0.03, pir_y), xytext=(1.68, 0.30),
                   ha="right", va="center", fontsize=6.2, color="#9E6A30",
                   arrowprops=dict(arrowstyle="-", color=COL["ConfB"], lw=0.65))

    ax_ec.set_xlim(0.2, 3.3)
    ax_ec.set_xticks([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    ax_ec.set_ylim(0.0, 1.04)
    ax_ec.set_yticks([0.0, 0.5, 1.0])
    ax_ec.set_xlabel("Packing Chamfer distance (Å)", fontsize=7.0)
    ax_ec.set_ylabel("Cumulative\nfraction", fontsize=6.9)

    for stem in out_stems:
        for ext in ("svg", "pdf", "png"):
            p = Path(f"{stem}.{ext}")
            p.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.08, facecolor="white")
        print(f"[Saved] {stem}.{{svg,pdf,png}}", flush=True)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Standalone Figure 4 A4 Arial renderer (210 x 172 mm, SVG/PDF/PNG).")
    parser.add_argument("--enekoa-png", default=None)
    parser.add_argument("--bokrom-png", default=None)
    parser.add_argument("--piroxicam-overlay-png", default=None)
    args = parser.parse_args()
    build_fig4(
        [BUNDLE_DIR / "Fig4_preview", OUT_MAIN],
        enekoa_png=args.enekoa_png,
        bokrom_png=args.bokrom_png,
        piroxicam_overlay_png=args.piroxicam_overlay_png,
    )


if __name__ == "__main__":
    main()
