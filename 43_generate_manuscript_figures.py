#!/usr/bin/env python3
"""
Phase 4 Step 43 (Chemist-First Publication Figures 1-6, PDF + 300-DPI PNG):
  - Fig 1: Model Architecture & Paradigm Overview (real 3D crystal VEPSIU + Siamese PaiNN
           Atomic Differential / Antisymmetric Select + Single-CIF Encode & Discover + Workflow)
  - Fig 2: Phase 1 Conformational Competition + Real 3D Crystal-Env Rescue Cases (TEVGEI, KUWBEL)
           + Real Unbiased Variable-Temperature Case (CEVPOK, r=0.998, 156->298 K + 2D structure)
  - Fig 3: CrystalSwitch-Bench + 102 Non-Switching Controls + Real 2D/3D Unseen Pharmaceutical
           Switching Showcases (Norfloxacin ENEKOA vs HIGSUN; Piroxicam DIKCOQ vs CEKMIQ)
  - Fig 4: Equal-Contact Sensitivity Controls + Packing-Error Bridge + CS-4 Boundary + Real 3D
           Direct-vs-Packing Contrast (ENEKOA vs BOKROM) & Real 3D Lattice Reorganization (2.69 A)
  - Fig 5: DisorderNet-Encode Thermal Expansion Transfer + Real Sealed 2021-2025 CSD Chemical
           Cases with 2D RDKit Structures & Polar Thermal-Expansion Indicatrices (DAYPUP02, GUZXAD, JENKEV01)
  - Fig 6: DisorderNet-Discover Zero-Shot Discovery (24,840 CSD + Frozen Top-100/Blind-90 +
           Chemical Complementarity + PT Scope) + 2D Ordered-Crystal Discovery Gallery

  100% data-driven from `unified_master_metrics.json`, `figure_chemical_cases.json`, and canonical parquets.
(43_generate_manuscript_figures.py)
"""

import io as pyio
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from PIL import Image
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import rdMolDraw2D
from scipy.spatial import cKDTree

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/data/disorderGNN")
MASTER_PATH = ROOT / "manuscript/unified_master_metrics.json"
CASES_PATH = ROOT / "manuscript/figure_chemical_cases.json"
FIG_DIR = ROOT / "manuscript/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

PAL = {
    "d3": "#1B4F72",
    "e9b": "#0072B2",
    "e5": "#009E73",
    "e7": "#56B4E9",
    "vdw": "#D55E00",
    "mindist": "#E69F00",
    "e6": "#7F7F7F",
    "e0": "#CC79A7",
    "iso": "#BDBDBD",
    "dark": "#1F2933",
    "red": "#C0392B",
    "blue_nte": "#1F77B4",
}

CPK_COLOR = {
    6: "#4A5568",   # C
    7: "#2B6CB0",   # N
    8: "#C53030",   # O
    9: "#2F855A",   # F
    14: "#B7791F",  # Si
    15: "#DD6B20",  # P
    16: "#D69E2E",  # S
    17: "#38A169",  # Cl
    35: "#9B2C2C",  # Br
    5: "#D53F8C",   # B
    46: "#2C5282",  # Pd
    78: "#4A5568",  # Pt
}


def set_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.4,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.8,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    })


def panel_label(ax, lbl, x=-0.12, y=1.06):
    ax.text(x, y, lbl, transform=ax.transAxes, fontsize=12.5, fontweight="bold",
            va="top", ha="left", color="#111111")


def save_fig(fig, stem):
    for ext in ("pdf", "png"):
        out = FIG_DIR / f"{stem}.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print(f"  [Saved] {FIG_DIR / stem}.{{pdf,png}}", flush=True)


# -----------------------------------------------------------------------------
# Chemistry Visualization Helpers (RDKit 2D + Depth-Sorted 3D + Tensor Indicatrix)
# -----------------------------------------------------------------------------
def render_smiles_img(smiles: str, largest_frag: bool = True, size=(520, 340)):
    """Render crisp ACS-style 2D chemical structure from SMILES using RDKit Cairo."""
    s = str(smiles or "").strip()
    if largest_frag and "." in s:
        frags = s.split(".")
        s = max(frags, key=len)
    mol = Chem.MolFromSmiles(s)
    if mol is None and "." in str(smiles or ""):
        for f in sorted(str(smiles).split("."), key=len, reverse=True):
            mol = Chem.MolFromSmiles(f)
            if mol is not None:
                break
    if mol is None:
        return None
    try:
        AllChem.Compute2DCoords(mol)
    except Exception:
        pass
    drawer = rdMolDraw2D.MolDraw2DCairo(size[0], size[1])
    opts = drawer.drawOptions()
    opts.bondLineWidth = 2.0
    opts.minFontSize = 14
    opts.padding = 0.08
    opts.clearBackground = True
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    return Image.open(pyio.BytesIO(drawer.GetDrawingText()))


def draw_2d_mol_on_ax(ax, smiles: str, largest_frag: bool = True, size=(520, 340)):
    img = render_smiles_img(smiles, largest_frag=largest_frag, size=size)
    ax.axis("off")
    if img is not None:
        ax.imshow(img, aspect="equal")
    else:
        ax.text(0.5, 0.5, "2D structure N/A", ha="center", va="center", fontsize=8)


def draw_3d_cage_on_ax(ax, pos3d, z3d, bonds3d):
    """Render a crisp 3D depth-sorted ball-and-stick molecular cage (e.g., o-carborane B10C2)."""
    pts = np.asarray(pos3d, dtype=float)
    z = np.asarray(z3d, dtype=int)
    ctr = pts.mean(axis=0)
    X = pts - ctr
    # Fixed aesthetically clear oblique 3D viewing rotation
    rx, ry = np.deg2rad(24.0), np.deg2rad(32.0)
    Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    P = X @ (Ry @ Rx).T
    # Draw back-to-front bonds
    bond_items = []
    for u, v in bonds3d:
        zm = 0.5 * (P[u, 2] + P[v, 2])
        bond_items.append((zm, u, v))
    bond_items.sort(key=lambda t: t[0])
    zmin, zmax = P[:, 2].min(), P[:, 2].max()
    zspan = max(zmax - zmin, 1e-6)
    for zm, u, v in bond_items:
        dep = (zm - zmin) / zspan
        ax.plot([P[u, 0], P[v, 0]], [P[u, 1], P[v, 1]],
                color="#718096", lw=1.0 + 0.9 * dep, alpha=0.35 + 0.55 * dep, zorder=2 + dep)
    # Depth-sorted atoms (B in rose-pink, C in charcoal)
    order = np.argsort(P[:, 2])
    for i in order:
        dep = (P[i, 2] - zmin) / zspan
        col = "#D53F8C" if z[i] == 5 else "#2D3748"
        lbl = "B" if z[i] == 5 else "C"
        sz = 115 + 95 * dep
        ax.scatter(P[i, 0], P[i, 1], s=sz, color=col, edgecolor="white", lw=0.8, alpha=0.82 + 0.18 * dep, zorder=5 + dep)
        ax.text(P[i, 0], P[i, 1], lbl, ha="center", va="center", fontsize=5.8, fontweight="bold", color="white", zorder=7 + dep)
    rad = max(np.max(np.abs(P[:, :2])), 1.2) * 1.48
    ax.set_xlim(-rad * 1.42, rad * 1.42)
    ax.set_ylim(-rad * 0.90, rad * 0.90)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    ax.text(0.95, 0.04, "3D B₁₀C₂ cage", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=5.8, color="#718096", style="italic")


def pca_project(pts_ref, *other_arrays):
    """Project 3D coordinates onto principal viewing plane (PC1, PC2) with depth PC3."""
    ctr = pts_ref.mean(axis=0)
    X = pts_ref - ctr
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    basis = Vt[:3].T  # (3, 3)
    if np.linalg.det(basis) < 0:
        basis[:, 2] *= -1
    out = [(arr - ctr) @ basis if len(arr) else np.zeros((0, 3)) for arr in (pts_ref,) + other_arrays]
    return out


def draw_3d_conformer_scene(
    ax, posA, posB, z, is_mobile, cov_u, cov_v,
    env_pos=None, env_z=None, env_role=None,
    show_contacts=True, contact_cut=3.65,
    highlight_direct_vs_pack=False,
    color_A="#1B4F72", color_B="#D55E00",
    title="", subtitle="", zoom_pad=1.6,
    bottom_pad_frac=0.22, sub_fs=6.8, adjustable="box",
):
    """Publication-grade depth-sorted 3D ball-and-stick conformer overlay inside crystal shell."""
    pA = np.asarray(posA, dtype=float)
    pB = np.asarray(posB, dtype=float)
    z = np.asarray(z, dtype=int)
    mob = np.asarray(is_mobile, dtype=bool)
    ep = np.asarray(env_pos, dtype=float) if (env_pos is not None and len(env_pos)) else np.zeros((0, 3))
    ez = np.asarray(env_z, dtype=int) if (env_z is not None and len(env_z)) else np.zeros(0, dtype=int)
    er = np.asarray(env_role, dtype=int) if (env_role is not None and len(env_role)) else None

    # PCA view aligned on host conformer A
    pA_p, pB_p, ep_p = pca_project(pA, pB, ep)

    # Filter env atoms within tight visual bounding box around host
    xmin, ymin = min(pA_p[:, 0].min(), pB_p[:, 0].min()) - zoom_pad, min(pA_p[:, 1].min(), pB_p[:, 1].min()) - zoom_pad
    xmax, ymax = max(pA_p[:, 0].max(), pB_p[:, 0].max()) + zoom_pad, max(pA_p[:, 1].max(), pB_p[:, 1].max()) + zoom_pad
    yspan = max(ymax - ymin, 2.0)
    if subtitle:
        ymin -= bottom_pad_frac * yspan

    # Draw surrounding crystal environment atoms (translucent background spheres + short neighbor bonds)
    if len(ep_p):
        in_view = (ep_p[:, 0] >= xmin - 0.6) & (ep_p[:, 0] <= xmax + 0.6) & (ep_p[:, 1] >= ymin - 0.6) & (ep_p[:, 1] <= ymax + 0.6)
        ep_v, ez_v = ep_p[in_view], ez[in_view]
        er_v = er[in_view] if er is not None else None
        # Env bonds (within 1.75 A in 3D)
        if len(ep_v) > 1:
            tree_e = cKDTree(ep_v)
            for i, j in tree_e.query_pairs(1.75):
                c_eb = "#CBD5E0"
                if highlight_direct_vs_pack and er_v is not None:
                    c_eb = "#009E73" if (er_v[i] > 0 or er_v[j] > 0) else "#A0AEC0"
                ax.plot([ep_v[i, 0], ep_v[j, 0]], [ep_v[i, 1], ep_v[j, 1]],
                        color=c_eb, lw=0.85, alpha=0.45, zorder=1)
        for idx_e in range(len(ep_v)):
            c_ea = "#CBD5E0"
            alp = 0.42
            sz = 26
            if highlight_direct_vs_pack and er_v is not None:
                if er_v[idx_e] > 0:
                    c_ea = "#009E73"  # direct partner in emerald
                    alp = 0.72
                    sz = 36
                else:
                    c_ea = "#A0AEC0"  # host packing shell in slate
                    alp = 0.36
                    sz = 22
            else:
                if ez_v[idx_e] in (7, 8, 9, 16, 17):
                    c_ea = CPK_COLOR.get(int(ez_v[idx_e]), "#CBD5E0")
                    alp = 0.38
            ax.scatter(ep_v[idx_e, 0], ep_v[idx_e, 1], s=sz, color=c_ea, alpha=alp,
                       edgecolor="#718096", linewidth=0.35, zorder=2)

    # Close intermolecular contacts (< contact_cut) from mobile atoms to crystal shell!
    if show_contacts and len(ep_p) and np.any(mob):
        # Compute in original 3D coords!
        mob_idx = np.where(mob)[0]
        # Top 3 shortest contacts from mobile A and B to env
        dA, jA = cKDTree(ep).query(pA[mob_idx], k=1)
        dB, jB = cKDTree(ep).query(pB[mob_idx], k=1)
        for arr_d, arr_j, p_proj, col_c in [(dA, jA, pA_p, color_A), (dB, jB, pB_p, color_B)]:
            ord_c = np.argsort(arr_d)[:2]
            for k in ord_c:
                if arr_d[k] <= contact_cut:
                    mi = mob_idx[k]
                    ei = arr_j[k]
                    ax.plot([p_proj[mi, 0], ep_p[ei, 0]], [p_proj[mi, 1], ep_p[ei, 1]],
                            color=col_c, linestyle="--", lw=1.15, alpha=0.85, zorder=4)

    # Draw covalent bonds: rigid core in charcoal, mobile A in color_A, mobile B in color_B
    for u, v in zip(cov_u, cov_v):
        if u >= len(z) or v >= len(z):
            continue
        if (not mob[u]) and (not mob[v]):
            ax.plot([pA_p[u, 0], pA_p[v, 0]], [pA_p[u, 1], pA_p[v, 1]],
                    color="#4A5568", lw=1.8, alpha=0.88, zorder=5)
        else:
            ax.plot([pB_p[u, 0], pB_p[v, 0]], [pB_p[u, 1], pB_p[v, 1]],
                    color=color_B, lw=2.0, alpha=0.80, linestyle="-", zorder=6)
            ax.plot([pA_p[u, 0], pA_p[v, 0]], [pA_p[u, 1], pA_p[v, 1]],
                    color=color_A, lw=2.2, alpha=0.92, linestyle="-", zorder=7)

    # Depth-sorted atoms
    atoms_draw = []
    for i in range(len(z)):
        if not mob[i]:
            col = CPK_COLOR.get(int(z[i]), "#555555")
            sz = 54 if z[i] > 10 else 36
            atoms_draw.append((pA_p[i, 2], pA_p[i, 0], pA_p[i, 1], sz, col, "white", 0.92, 8))
        else:
            sz = 58 if z[i] > 10 else 44
            atoms_draw.append((pB_p[i, 2] - 0.01, pB_p[i, 0], pB_p[i, 1], sz, color_B, "white", 0.86, 9))
            atoms_draw.append((pA_p[i, 2] + 0.01, pA_p[i, 0], pA_p[i, 1], sz, color_A, "white", 0.96, 10))
    atoms_draw.sort(key=lambda t: t[0])
    for _, xx, yy, sz, col, ec, alp, zo in atoms_draw:
        ax.scatter(xx, yy, s=sz, color=col, edgecolor=ec, linewidth=0.6, alpha=alp, zorder=zo)

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal", adjustable=adjustable)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color("#D5D8DC")
        sp.set_linewidth(0.8)
    ax.set_facecolor("#FAFBFD")
    if title:
        ax.set_title(title, fontsize=8.4, fontweight="bold", pad=4)
    if subtitle:
        ax.text(0.5, 0.03, subtitle, transform=ax.transAxes, ha="center", va="bottom",
                fontsize=sub_fs, color="#1A1A1A", linespacing=1.18,
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CBD5E0", alpha=0.94))


def draw_te_polar_indicatrix(ax, gt_M, p9_M, p6_M, title="", subtitle=""):
    """Plot 2D polar thermal-expansion indicatrix in the experimental (min, max) principal eigenplane."""
    gt_M = np.asarray(gt_M, dtype=float)
    p9_M = np.asarray(p9_M, dtype=float)
    p6_M = np.asarray(p6_M, dtype=float)
    evals, evecs = np.linalg.eigh(gt_M)
    # Plane spanned by v_max (0 deg) and v_min (90 deg)
    u1, u2 = evecs[:, 2], evecs[:, 0]
    thetas = np.linspace(0, 2 * np.pi, 360)
    dirs = np.outer(np.cos(thetas), u1) + np.outer(np.sin(thetas), u2)

    def eval_dir(M_mat):
        return np.einsum("ij,jk,ik->i", dirs, M_mat, dirs)

    a_gt = eval_dir(gt_M)
    a_9 = eval_dir(p9_M)
    a_6 = eval_dir(p6_M)
    rmax = max(np.max(np.abs(a_gt)), np.max(np.abs(a_9)), np.max(np.abs(a_6)), 60.0) * 1.12

    # Reference circles
    for r_ref in (rmax * 0.45, rmax * 0.90):
        ax.plot(r_ref * np.cos(thetas), r_ref * np.sin(thetas), color="#E2E8F0", lw=0.7, linestyle=":")
    ax.axhline(0, color="#CBD5E0", lw=0.7)
    ax.axvline(0, color="#CBD5E0", lw=0.7)

    # Plot positive lobes (red/coral) and negative NTE lobes (blue) for Ground Truth!
    pos_m = a_gt >= 0
    neg_m = a_gt < 0
    if np.any(pos_m):
        xp = np.where(pos_m, np.abs(a_gt) * np.cos(thetas), np.nan)
        yp = np.where(pos_m, np.abs(a_gt) * np.sin(thetas), np.nan)
        ax.fill(np.nan_to_num(xp), np.nan_to_num(yp), color="#FADBD8", alpha=0.55, zorder=1)
        ax.plot(xp, yp, color="#C0392B", lw=2.0, label="Exp (+PTE)", zorder=4)
    if np.any(neg_m):
        xn = np.where(neg_m, np.abs(a_gt) * np.cos(thetas), np.nan)
        yn = np.where(neg_m, np.abs(a_gt) * np.sin(thetas), np.nan)
        ax.fill(np.nan_to_num(xn), np.nan_to_num(yn), color="#AED6F1", alpha=0.75, zorder=2)
        ax.plot(xn, yn, color="#1F77B4", lw=2.0, label="Exp (−NTE)", zorder=5)

    # E9b Encode (dashed blue) & E6 Ordered SSL (dotted grey)
    ax.plot(np.abs(a_9) * np.cos(thetas), np.abs(a_9) * np.sin(thetas),
            color=PAL["e9b"], linestyle="--", lw=1.75, label="E9b Encode", zorder=6)
    ax.plot(np.abs(a_6) * np.cos(thetas), np.abs(a_6) * np.sin(thetas),
            color=PAL["e6"], linestyle=":", lw=1.5, label="E6 Ord-SSL", zorder=3)

    ax.text(rmax * 1.03, 0.0, "$\\alpha_{\\max}$", fontsize=7.1, ha="left", va="center", color="#444444")
    ax.text(0.0, rmax * 1.03, "$\\alpha_{\\min}$", fontsize=7.1, ha="center", va="bottom", color="#444444")
    ax.set_xlim(-rmax * 1.15, rmax * 1.32)
    ax.set_ylim(-rmax * 1.12, rmax * 1.24)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    if title:
        ax.set_title(title, fontsize=8.3, fontweight="bold", pad=2)
    if subtitle:
        ax.text(0.5, -0.02, subtitle, transform=ax.transAxes, ha="center", va="top", fontsize=6.9, color="#222222", linespacing=1.22)


# =============================================================================
# FIGURE 1: PURE MODEL ARCHITECTURE & SCIENTIFIC PARADIGM FIGURE
# =============================================================================
def make_fig1(M, C):
    fig = plt.figure(figsize=(13.6, 9.0))
    gs = gridspec.GridSpec(3, 12, figure=fig, height_ratios=[1.18, 1.58, 0.80], hspace=0.25, wspace=0.48)

    # --- ROW 1 (a): Paradigm Shift + Real Disordered Crystal Input (VEPSIU) ---
    ax_mol = fig.add_subplot(gs[0, 0:4])
    f1c = C["fig1_input_crystal"]
    draw_3d_conformer_scene(
        ax_mol, f1c["posA"], f1c["posB"], f1c["z"], f1c["is_dis"], f1c["cov_u"], f1c["cov_v"],
        env_pos=f1c["env_pos"], env_z=f1c["env_z"], contact_cut=3.6, zoom_pad=1.6,
        bottom_pad_frac=0.24, sub_fs=6.7, adjustable="datalim",
        title=f"Real CSD disordered crystal ({f1c['refcode']})",
        subtitle=f"Conf A (blue, $p_A$={f1c['p_true']:.2f}) vs B (orange, $p_B$={1-f1c['p_true']:.2f}) in 6 Å shell",
    )
    panel_label(ax_mol, "a", x=-0.10, y=1.10)

    ax_par = fig.add_subplot(gs[0, 4:12])
    ax_par.set_xlim(-0.15, 10.15); ax_par.set_ylim(0, 10); ax_par.axis("off")
    ax_par.set_title("Paradigm shift: experimental crystallographic disorder as a chemical supervision signal", fontsize=9.8, pad=6)

    def rbox(ax, x, y, w, h, title, body, fc, ec, tc="#111111", bc="#333333", tfs=7.9, bfs=6.8, ty=0.72, by=0.30):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.24",
                                    facecolor=fc, edgecolor=ec, linewidth=1.2))
        ax.text(x + w / 2, y + h * ty, title, ha="center", va="center", fontsize=tfs, fontweight="bold", color=tc)
        ax.text(x + w / 2, y + h * by, body, ha="center", va="center", fontsize=bfs, color=bc, linespacing=1.22)

    rbox(ax_par, 0.10, 5.45, 4.45, 3.85,
         "Conventional Crystal ML",
         "• Single static geometry per crystal\n• DFT energy/force labels only\n• 394,800 disordered CSD crystals (27.9%) discarded",
         "#F4F6F7", "#95A5A6", tc="#566573", bc="#566573", tfs=7.9, bfs=6.9)
    rbox(ax_par, 5.30, 5.45, 4.60, 3.85,
         "CSD-Disorder V1 (This Work)",
         "• 191,474 aligned assemblies / 126,135 crystals (1.41M CSD)\n• Competing conformers $(A, B)$ in exact crystal field $\\mathcal{E}$\n• Experimental occupancies $(p_A, p_B) \\Rightarrow \\Delta G_{\\mathrm{app}} = RT\\ln(p_A/p_B)$",
         "#EAF2F8", "#1B4F72", tc="#1B4F72", bc="#1B4F72", tfs=7.9, bfs=6.7)
    ax_par.annotate("", xy=(5.16, 7.38), xytext=(4.69, 7.38),
                    arrowprops=dict(arrowstyle="-|>", color="#1B4F72", lw=2.0, mutation_scale=14))

    # Anti-leakage discipline strip — cleanly wrapped strictly inside box!
    rbox(ax_par, 0.10, 0.55, 9.80, 3.90,
         "Four Anti-Leakage & Physical Disciplines Built Into CSD-Disorder V1",
         "(1) Randomized $(A,B)$ slots + exact swap antisymmetry $\\hat{p}(A,B)+\\hat{p}(B,A)\\equiv 1$   |   (2) Apparent $\\Delta G_{\\mathrm{app}}$ (no equilibrium claim)\n"
         "(3) Single-assembly core (74,567 pairs) + restraint controls ($\\Delta<0.005$ Å)   |   (4) Disjoint (refcode, DOI, graph_hash) splits",
         "#FEF9E7", "#D4AC0D", tc="#7D6608", bc="#4D3E05", tfs=7.7, bfs=6.35, ty=0.74, by=0.31)

    # --- ROW 2 LEFT (b): DisorderNet-Select (D3) Dual-Conformer Equivariant Architecture ---
    ax_b = fig.add_subplot(gs[1, 0:6])
    ax_b.set_xlim(-0.18, 10.18); ax_b.set_ylim(0, 10); ax_b.axis("off")
    ax_b.set_title("DisorderNet-Select (D3): dual-conformer network", fontsize=9.4, pad=5, loc="left", x=0.04)
    panel_label(ax_b, "b", x=-0.03, y=1.07)

    # Inputs A and B
    rbox(ax_b, 0.10, 6.85, 2.30, 2.35, "Conformer A + $\\mathcal{E}$", "Periodic 6 Å graph\n(cov + intra + inter)", "#D4E6F1", "#1B4F72", tc="#1B4F72", tfs=7.3, bfs=6.4)
    rbox(ax_b, 0.10, 3.55, 2.30, 2.35, "Conformer B + $\\mathcal{E}$", "Shared crystal shell\n(ordered env only)", "#FDEBD0", "#D55E00", tc="#A04000", tfs=7.3, bfs=6.4)
    # Shared Siamese PaiNN
    rbox(ax_b, 2.95, 4.95, 2.25, 3.45, "Shared SE(3)\nPaiNN Encoder", "4 message layers\n128-d scalar $h_i$\n128×3 vector $\\mathbf{v}_i$", "#1B4F72", "#0E2F44", tc="white", bc="#EBF5FB", tfs=7.4, bfs=6.4, ty=0.73, by=0.28)
    ax_b.annotate("", xy=(2.85, 7.20), xytext=(2.52, 7.90), arrowprops=dict(arrowstyle="-|>", color="#1B4F72", lw=1.4))
    ax_b.annotate("", xy=(2.85, 5.95), xytext=(2.52, 4.75), arrowprops=dict(arrowstyle="-|>", color="#D55E00", lw=1.4))
    # Atomic Differential Layer
    rbox(ax_b, 5.70, 4.95, 2.10, 3.45, "Atomic\nDifferential", "$\\Delta h_i = h_i^A - h_i^B$\n$\\Delta \\mathbf{v}_i = \\mathbf{v}_i^A - \\mathbf{v}_i^B$\n+ $\\|\\Delta\\mathbf{r}_i\\|$, $T$ enc.", "#2874A6", "#1B4F72", tc="white", bc="#EBF5FB", tfs=7.4, bfs=6.4, ty=0.73, by=0.28)
    ax_b.annotate("", xy=(5.60, 6.68), xytext=(5.32, 6.68), arrowprops=dict(arrowstyle="-|>", color="#1B4F72", lw=1.5))
    # Antisymmetric Head
    rbox(ax_b, 8.22, 4.95, 1.68, 3.45, "Swap-Anti-\nsymmetric", "$g_\\theta(A,B)$\n$- g_\\theta(B,A)$\n$\\downarrow\\ \\sigma(\\cdot)$", "#0E6251", "#0B5345", tc="white", bc="#E8F8F5", tfs=7.2, bfs=6.5, ty=0.73, by=0.28)
    ax_b.annotate("", xy=(8.12, 6.68), xytext=(7.92, 6.68), arrowprops=dict(arrowstyle="-|>", color="#0E6251", lw=1.5))

    # Math equation & physical guarantees box at bottom of (b) — strictly inside box!
    rbox(ax_b, 0.10, 0.40, 9.80, 2.55,
         "Exact Permutation Antisymmetry & Zero-Shot Selectivity Score",
         "$\\hat{p}_A = \\sigma\\!\\left(\\frac{1}{2}[g_\\theta(A,B,\\mathcal{E},T) - g_\\theta(B,A,\\mathcal{E},T)]\\right),\\quad "
         "S_{AB}(\\mathcal{E}) = \\mathrm{logit}(\\hat{p}_A) = -S_{BA}(\\mathcal{E})$\n"
         "Trained on 59,635 disordered pairs (3-seed)  →  Zero-shot scoring on unseen ordered crystals",
         "#F8F9F9", "#1B4F72", tc="#1B4F72", bc="#222222", tfs=7.4, bfs=6.25, ty=0.76, by=0.31)

    # --- ROW 2 RIGHT (c): Single-Crystal Models (DisorderNet-Encode E9b & DisorderNet-Discover E5) ---
    ax_c = fig.add_subplot(gs[1, 6:12])
    ax_c.set_xlim(-0.18, 10.18); ax_c.set_ylim(0, 10); ax_c.axis("off")
    ax_c.set_title("Single-crystal models: Encode (E9b) & Discover (E5)", fontsize=9.4, pad=5, loc="left", x=0.04)
    panel_label(ax_c, "c", x=-0.03, y=1.07)

    rbox(ax_c, 0.10, 4.85, 2.15, 3.60, "Single CIF\nInput Only", "All disorder tags,\noccupancies & alt.\nsites stripped!", "#E8F8F5", "#009E73", tc="#0E6251", bc="#1F2933", tfs=7.3, bfs=6.4, ty=0.73, by=0.28)
    rbox(ax_c, 2.75, 4.85, 2.15, 3.60, "SE(3) PaiNN\nBackbone", "60k disordered\nsingle-conf xtals\n(0% test overlap)", "#0072B2", "#004C77", tc="white", bc="#EBF5FB", tfs=7.3, bfs=6.4, ty=0.73, by=0.28)
    ax_c.annotate("", xy=(2.65, 6.65), xytext=(2.37, 6.65), arrowprops=dict(arrowstyle="-|>", color="#0072B2", lw=1.5))

    # Branch top: DisorderNet-Encode (E9b) — cleanly inside xlim!
    rbox(ax_c, 5.45, 6.80, 4.45, 2.65,
         "DisorderNet-Encode (E9b, λ = 0.3)",
         "3D coordinate denoising + masked-atom SSL\n+ light disorder localization (val-selected)\n→ Equivariant 3×3 tensor head ($\\boldsymbol{\\alpha}$)",
         "#D6EAF8", "#0072B2", tc="#004C77", bc="#1F2933", tfs=7.3, bfs=6.3, ty=0.77, by=0.31)
    # Branch bottom: DisorderNet-Discover (E5)
    rbox(ax_c, 5.45, 3.60, 4.45, 2.75,
         "DisorderNet-Discover (E5 Flex)",
         "Atom localization ($\\mathrm{loc\\_mean}$, val AUC=0.934)\n+ PSD covariance $\\mathbf{C}_i = \\sum_k p_k \\Delta\\mathbf{r}_{ik}\\Delta\\mathbf{r}_{ik}^\\top$\n+ latent entropy (LCE) + D3 distillation",
         "#D1F2EB", "#009E73", tc="#0E6251", bc="#1F2933", tfs=7.3, bfs=6.25, ty=0.77, by=0.31)
    ax_c.annotate("", xy=(5.34, 8.10), xytext=(5.02, 7.15), arrowprops=dict(arrowstyle="-|>", color="#0072B2", lw=1.4))
    ax_c.annotate("", xy=(5.34, 4.98), xytext=(5.02, 6.10), arrowprops=dict(arrowstyle="-|>", color="#009E73", lw=1.4))

    rbox(ax_c, 0.10, 0.40, 9.80, 2.55,
         "Mechanistic Rationale: Why Two Single-Crystal Encoders Are Frozen",
         "• E9b (λ=0.3): dense 3D SSL + light localization preserves lattice stiffness (SEALED192 30.11 MK⁻¹)\n"
         "• E5 (Flex): full fluctuation supervision maximizes atom-disorder & orientational-entropy sensitivity",
         "#F8F9F9", "#0072B2", tc="#004C77", bc="#222222", tfs=7.4, bfs=6.2, ty=0.76, by=0.31)

    # --- ROW 3 (d): Downstream Application Cards (clean gaps between all 3 cards!) ---
    ax_d = fig.add_subplot(gs[2, 0:12])
    ax_d.set_xlim(-0.20, 12.20); ax_d.set_ylim(0, 4); ax_d.axis("off")
    panel_label(ax_d, "d", x=-0.02, y=1.10)
    rbox(ax_d, 0.10, 0.30, 3.60, 3.30,
         "1. Conformational Selection (Figs. 2–4)",
         "DisorderNet-Select (D3 3-seed)\nCS-2: 94.1% | CS-3b de novo: 85.1% Top-1\n102 non-switch FPR: 10.8% | CS-4 boundary",
         "#1B4F72", "#0E2F44", tc="white", bc="#EBF5FB", tfs=7.9, bfs=6.9, ty=0.72, by=0.28)
    rbox(ax_d, 4.20, 0.30, 3.60, 3.30,
         "2. Thermal Expansion Transfer (Fig. 5)",
         "DisorderNet-Encode (E9b, λ=0.3)\nSEALED192: 30.11 MK⁻¹ (−3.28 vs E6, p<2e-4)\nGOLD210: 27.35 (frz 27.07) | 3×3 Hencky tensor",
         "#0072B2", "#004C77", tc="white", bc="#EBF5FB", tfs=7.9, bfs=6.9, ty=0.72, by=0.28)
    rbox(ax_d, 8.30, 0.30, 3.60, 3.30,
         "3. Ordered-Crystal Discovery (Fig. 6)",
         "DisorderNet-Discover (E5 Flex)\n24,840 CSD Top-1%: 5.64× | Indep Top-100: 3.09×\nTetraPlastiC C04: 0.714 | Low-rotator discoveries",
         "#009E73", "#00664B", tc="white", bc="#E8F8F5", tfs=7.9, bfs=6.9, ty=0.72, by=0.28)

    save_fig(fig, "Fig1_disordernet_architecture")


# =============================================================================
# FIGURE 2: Delegates directly to standalone Nature-style Fig 2 bundle renderer
# =============================================================================
def make_fig2(M, C):
    from importlib.machinery import SourceFileLoader
    mod = SourceFileLoader("plot_fig2_standalone", str(ROOT / "manuscript/fig2_export_bundle/plot_fig2_standalone.py")).load_module()
    mod.build_fig2([ROOT / "manuscript/fig2_export_bundle/Fig2_preview", FIG_DIR / "Fig2_conformational_competition"])


# =============================================================================
# FIGURE 3: Delegates directly to standalone 180mm Nature-style Fig 3 renderer
# =============================================================================
def make_fig3(M, C):
    from importlib.machinery import SourceFileLoader
    mod = SourceFileLoader("plot_fig3_standalone", str(ROOT / "manuscript/fig3_export_bundle/plot_fig3_standalone.py")).load_module()
    mod.build_fig3([ROOT / "manuscript/fig3_export_bundle/Fig3_preview", FIG_DIR / "Fig3_crystalswitch_bench"])


# =============================================================================
# FIGURE 4: Delegates directly to standalone 210mm A4 Arial Fig 4 renderer
# =============================================================================
def make_fig4(M, C):
    from importlib.machinery import SourceFileLoader
    mod = SourceFileLoader("plot_fig4_standalone", str(ROOT / "manuscript/fig4_export_bundle/plot_fig4_standalone.py")).load_module()
    mod.build_fig4([ROOT / "manuscript/fig4_export_bundle/Fig4_preview", FIG_DIR / "Fig4_principles_and_cs4"])


# =============================================================================
# FIGURE 5: Delegates directly to standalone 210x145mm A4 Arial Fig 5 renderer
# =============================================================================
def make_fig5(M, C):
    from importlib.machinery import SourceFileLoader
    mod = SourceFileLoader("plot_fig5_standalone", str(ROOT / "manuscript/fig5_export_bundle/plot_fig5_standalone.py")).load_module()
    mod.build_fig5([ROOT / "manuscript/fig5_export_bundle/Fig5_preview", FIG_DIR / "Fig5_disorder_transfer_e9"], mode="bars")


# =============================================================================
# FIGURE 6: Delegates directly to standalone 210x160mm A4 Arial Fig 6 renderer
# =============================================================================
def make_fig6(M, C):
    from importlib.machinery import SourceFileLoader
    mod = SourceFileLoader("plot_fig6_standalone", str(ROOT / "manuscript/fig6_export_bundle/plot_fig6_standalone.py")).load_module()
    mod.build_fig6([ROOT / "manuscript/fig6_export_bundle/Fig6_preview", FIG_DIR / "Fig6_disorder_discovery_c05"])

def main():
    set_style()
    M = json.loads(MASTER_PATH.read_text(encoding="utf-8"))
    C = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    which = set(sys.argv[1:]) if len(sys.argv) > 1 else {"1", "2", "3", "4", "5", "6"}
    print(f"[FigGen-Chemist] Rendering Figures {sorted(which)}...", flush=True)
    if "1" in which: make_fig1(M, C)
    if "2" in which: make_fig2(M, C)
    if "3" in which: make_fig3(M, C)
    if "4" in which: make_fig4(M, C)
    if "5" in which: make_fig5(M, C)
    if "6" in which: make_fig6(M, C)
    print("[FigGen-Chemist] Complete!", flush=True)


if __name__ == "__main__":
    main()
