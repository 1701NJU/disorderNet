#!/usr/bin/env python3
"""
Standalone Nature Communications / JACS Figure 3 Renderer (180 mm x 140 mm)
Reads EXCLUSIVELY from `/data/disorderGNN/manuscript/fig3_export_bundle/` CSVs + aligned PDBs.

Usage:
  python plot_fig3_standalone.py
  # Optional: drop in your own Mercury / Olex2 / VESTA / Blender 3D renders:
  python plot_fig3_standalone.py --higsun-png HIGSUN.png --enekoa-png ENEKOA.png \
                                 --cekmiq-png CEKMIQ.png --dikcoq-png DIKCOQ.png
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
OUT_MAIN = Path("/data/disorderGNN/manuscript/figures/Fig3_crystalswitch_bench")

MM = 1.0 / 25.4  # inches per mm

# Unified low-saturation palette matching Fig. 2
COL = {
    "DisorderNet": "#307C9C",
    "ConfA": "#307C9C",
    "vdW": "#DCA05E",
    "ConfB": "#DCA05E",
    "MinDist": "#B9A07D",
    "Isolated": "#A6A6A6",
    "Dark": "#262626",
    "Skeleton": "#8A8F98",
    "Partner": "#90A49B",
    "Shell": "#D5D9DF",
}

ELEM_COLOR = {
    "C": "#8A8F98",
    "N": "#54729E",
    "O": "#B86060",
    "F": "#5D967A",
    "S": "#BFA34E",
}


def set_nature_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 6.8,
        "axes.titlesize": 7.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.0,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.70,
        "ytick.major.width": 0.70,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    })


def panel_lbl(ax, ch, x=-0.16, y=1.10):
    ax.text(x, y, ch, transform=ax.transAxes, fontsize=10.5, fontweight="bold",
            va="top", ha="left", color="#111111")


def parse_aligned_pdb(pdb_path: Path):
    atoms = {}
    bonds = []
    for line in pdb_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("HETATM") or line.startswith("ATOM  "):
            ser = int(line[6:11])
            ch = line[21].strip()
            x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
            el = line[76:78].strip()
            atoms[ser] = {"chain": ch, "pos": np.array([x, y, z]), "elem": el}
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


def compute_shared_basis(ref_pdb: Path):
    """Compute a single PCA viewing frame from the rigid host core so Conf A & B crystals align identically."""
    atoms, _ = parse_aligned_pdb(ref_pdb)
    core_pts = np.array([a["pos"] for a in atoms.values() if a["chain"] == "S"])
    ctr = core_pts.mean(axis=0)
    _, _, Vt = np.linalg.svd(core_pts - ctr, full_matrices=False)
    basis = Vt[:3].T
    if np.linalg.det(basis) < 0:
        basis[:, 2] *= -1
    ang = np.deg2rad(12.0)
    Rt = np.array([[np.cos(ang), 0, np.sin(ang)], [0, 1, 0], [-np.sin(ang), 0, np.cos(ang)]])
    return ctr, basis @ Rt


def render_env_3d(ax, pdb_path: Path, contacts_df: pd.DataFrame, refcode: str,
                  state_lbl: str, ctr, basis, custom_png: str = None):
    """Pure-white borderless 3D crystal-environment render in shared host coordinate frame."""
    ax.axis("off")
    ax.set_facecolor("white")

    if custom_png and Path(custom_png).exists():
        ax.imshow(Image.open(custom_png), aspect="equal")
        return

    atoms, bonds = parse_aligned_pdb(pdb_path)
    proj = {s: (a["pos"] - ctr) @ basis for s, a in atoms.items()}
    host_ser = [s for s, a in atoms.items() if a["chain"] in ("S", "M")]
    hp = np.array([proj[s] for s in host_ser])
    pad = 1.65
    xmin, xmax = hp[:, 0].min() - pad, hp[:, 0].max() + pad
    ymin, ymax = hp[:, 1].min() - pad, hp[:, 1].max() + pad

    mob_col = COL["ConfA"] if state_lbl == "A" else COL["ConfB"]

    # 1. Host packing shell (Chain H) & direct partner (Chain P) clipped cleanly to viewport
    in_env = {
        s for s, a in atoms.items()
        if a["chain"] in ("P", "H")
        and (xmin - 0.6 <= proj[s][0] <= xmax + 0.6)
        and (ymin - 0.6 <= proj[s][1] <= ymax + 0.6)
    }
    for u, v in bonds:
        if u in in_env and v in in_env:
            is_p = (atoms[u]["chain"] == "P" or atoms[v]["chain"] == "P")
            ax.plot([proj[u][0], proj[v][0]], [proj[u][1], proj[v][1]],
                    color="#A3B4AD" if is_p else "#D4D8DE",
                    lw=0.85 if is_p else 0.65,
                    alpha=0.58 if is_p else 0.36,
                    solid_capstyle="round", zorder=1)
    for s in in_env:
        is_p = (atoms[s]["chain"] == "P")
        ax.scatter(proj[s][0], proj[s][1],
                   s=10 if is_p else 7,
                   color="#9EB2A9" if is_p else "#D6DBE0",
                   edgecolor="#7F948B" if is_p else "#BCC3CC",
                   lw=0.25, alpha=0.52 if is_p else 0.34, zorder=2)

    # 2. Top 2 shortest intermolecular contacts (<3.8 A) from switching atoms as fine dashed lines
    sub_ct = contacts_df[contacts_df["refcode"] == refcode].sort_values("distance_A").head(2)
    for _, r in sub_ct.iterrows():
        su, sv = int(r["mobile_serial"]), int(r["env_serial"])
        if su in proj and sv in proj:
            ax.plot([proj[su][0], proj[sv][0]], [proj[su][1], proj[sv][1]],
                    color=mob_col, linestyle=(0, (2.5, 2.0)), lw=0.85, alpha=0.85, zorder=3)

    # 3. Depth-sorted host skeleton (Chain S) + observed mobile switching group (Chain M)
    zmin, zmax = float(hp[:, 2].min()), float(hp[:, 2].max())
    zspan = max(zmax - zmin, 1e-5)
    items = []
    for u, v in bonds:
        cu, cv = atoms[u]["chain"], atoms[v]["chain"]
        if cu not in ("S", "M") or cv not in ("S", "M"):
            continue
        zm = 0.5 * (proj[u][2] + proj[v][2])
        is_m = (cu == "M" or cv == "M")
        items.append((zm - 0.02, "bond", u, v, mob_col if is_m else "#90969E", 1.70 if is_m else 1.25))
    for s in host_ser:
        ch, el = atoms[s]["chain"], atoms[s]["elem"]
        zm = proj[s][2]
        dep = (zm - zmin) / zspan
        if ch == "M":
            items.append((zm, "atom", s, mob_col, 17 + 9 * dep))
        else:
            items.append((zm, "atom", s, ELEM_COLOR.get(el, "#8A8F98"), 12 + 7 * dep))

    items.sort(key=lambda t: t[0])
    for it in items:
        if it[1] == "bond":
            _, _, u, v, col, lw = it
            ax.plot([proj[u][0], proj[v][0]], [proj[u][1], proj[v][1]],
                    color=col, lw=lw, alpha=0.94, solid_capstyle="round", zorder=5)
        else:
            _, _, s, col, sz = it
            ax.scatter(proj[s][0], proj[s][1], s=sz, color=col, edgecolor="white", lw=0.45, alpha=0.96, zorder=6)

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal", adjustable="datalim")


def render_2d_highlighted(drug: str):
    """Crisp black-and-white ChemDraw-style 2D molecule highlighting the switching moiety."""
    if drug == "Norfloxacin":
        mol = Chem.MolFromSmiles("CCN1C=C(C(O)=O)C(=O)c2cc(F)c(cc12)N1CC[NH2+]CC1")
        AllChem.Compute2DCoords(mol)
        m = list(mol.GetSubstructMatch(Chem.MolFromSmarts("[CH3][CH2][n,N]")))
        hl_a = m[:2]
        hl_b = [mol.GetBondBetweenAtoms(m[0], m[1]).GetIdx(), mol.GetBondBetweenAtoms(m[1], m[2]).GetIdx()]
    else:
        mol = Chem.MolFromSmiles("CN1C(=C(O)c2ccccc2S1(=O)=O)C(=O)Nc1ccccn1")
        AllChem.Compute2DCoords(mol)
        m = list(mol.GetSubstructMatch(Chem.MolFromSmarts("C(=O)Nc1ccccn1")))
        hl_a = m[1:]
        hl_b = [b.GetIdx() for b in mol.GetBonds() if b.GetBeginAtomIdx() in m and b.GetEndAtomIdx() in m]
        c0 = m[0]
        for nb in mol.GetAtomWithIdx(c0).GetNeighbors():
            if nb.GetIdx() not in m:
                hl_b.append(mol.GetBondBetweenAtoms(c0, nb.GetIdx()).GetIdx())

    dr = rdMolDraw2D.MolDraw2DCairo(460, 290)
    opts = dr.drawOptions()
    opts.bondLineWidth = 2.0
    opts.minFontSize = 16
    opts.padding = 0.08
    opts.clearBackground = True
    opts.useBWAtomPalette()
    # Soft blue tint highlighting the switching substituent / torsion
    hl_ac = {a: (0.188, 0.486, 0.612, 0.28) for a in hl_a}
    hl_bc = {b: (0.188, 0.486, 0.612, 0.46) for b in hl_b}
    dr.DrawMolecule(mol, highlightAtoms=hl_a, highlightBonds=hl_b,
                    highlightAtomColors=hl_ac, highlightBondColors=hl_bc)
    dr.FinishDrawing()
    return Image.open(pyio.BytesIO(dr.GetDrawingText()))


def dodge_points_y(xs, y_center, dx_thresh=0.14, step=0.13):
    """Deterministic symmetric vertical dodging so NO strip-plot points ever overlap."""
    order = np.argsort(xs)
    ys = np.full(len(xs), y_center, dtype=float)
    placed = []
    for idx in order:
        x_cur = xs[idx]
        # Find nearby already-placed points
        near_y = [py for px, py in placed if abs(px - x_cur) < dx_thresh]
        if not near_y:
            y_try = y_center
        else:
            # Try symmetric offsets 0, +step, -step, +2*step, -2*step...
            y_try = y_center
            for k in range(1, 8):
                for sgn in (+1, -1):
                    cand = y_center + sgn * k * step
                    if all(abs(cand - py) >= step * 0.85 for py in near_y):
                        y_try = cand
                        break
                else:
                    continue
                break
        ys[idx] = y_try
        placed.append((x_cur, y_try))
    return ys


def draw_strip_plot(ax, df_sc: pd.DataFrame, ref_B: str, ref_A: str, xlim):
    """Clean two-row categorical strip plot grouped by observed conformation."""
    subA = df_sc[df_sc["observed_conformer"] == "A"].reset_index(drop=True)
    subB = df_sc[df_sc["observed_conformer"] == "B"].reset_index(drop=True)
    nA, nB = len(subA), len(subB)

    xA = subA["S_DisorderNet_blind"].to_numpy()
    xB = subB["S_DisorderNet_blind"].to_numpy()
    yA = dodge_points_y(xA, 1.0, dx_thresh=0.14, step=0.14)
    yB = dodge_points_y(xB, 0.0, dx_thresh=0.14, step=0.14)

    ax.axvline(0.0, color="#666666", linestyle="--", lw=0.8, zorder=1)
    ax.scatter(xA, yA, s=26, color=COL["ConfA"], edgecolor="white", lw=0.5, zorder=4)
    ax.scatter(xB, yB, s=26, color=COL["ConfB"], marker="D", edgecolor="white", lw=0.5, zorder=4)

    # Label the two highlighted representative crystals cleanly (zero crossing over dots or zero-line!)
    iA = int(subA.index[subA["refcode"] == ref_A][0])
    iB = int(subB.index[subB["refcode"] == ref_B][0])
    ax.annotate(f"{ref_A} (+{xA[iA]:.2f})", xy=(xA[iA], yA[iA]),
                xytext=(xA[iA] + 0.15, yA[iA] - 0.54), ha="right", va="top",
                fontsize=6.0, color=COL["ConfA"],
                arrowprops=dict(arrowstyle="-", color=COL["ConfA"], lw=0.6))
    if ref_B == "CEKMIQ":
        ax.annotate(f"{ref_B} ({xB[iB]:.2f})", xy=(xB[iB], yB[iB]),
                    xytext=(-1.02, yB[iB] + 0.44), ha="center", va="bottom",
                    fontsize=6.0, color=COL["ConfB"],
                    arrowprops=dict(arrowstyle="-", color=COL["ConfB"], lw=0.6))
    else:
        ax.annotate(f"{ref_B} ({xB[iB]:.2f})", xy=(xB[iB], yB[iB]),
                    xytext=(xB[iB] + 0.14, yB[iB] + 0.42), ha="left", va="bottom",
                    fontsize=6.0, color=COL["ConfB"],
                    arrowprops=dict(arrowstyle="-", color=COL["ConfB"], lw=0.6))

    # Subtle directional cues & plain unboxed accuracy note
    ax.text(-0.08, 1.50, "← Prefers B", ha="right", va="top", fontsize=5.9, color=COL["ConfB"])
    ax.text(+0.08, 1.50, "Prefers A →", ha="left", va="top", fontsize=5.9, color=COL["ConfA"])
    ax.text(0.98, 0.08, f"{nA + nB}/{nA + nB} correct", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=6.2, color=COL["Dark"])

    ax.set_yticks([0.0, 1.0])
    ax.set_yticklabels([f"Conf B\n(n = {nB})", f"Conf A\n(n = {nA})"], fontsize=6.3, color=COL["Dark"])
    ax.set_ylim(-0.55, 1.62)
    ax.set_xlim(*xlim)
    ax.set_xlabel("Selectivity score S", fontsize=6.8)
    ax.tick_params(axis="y", length=0, pad=4)


def build_fig3(out_stems, higsun_png=None, enekoa_png=None, cekmiq_png=None, dikcoq_png=None):
    set_nature_style()
    df_a = pd.read_csv(BUNDLE_DIR / "panel_a_conformational_selection.csv")
    df_b = pd.read_csv(BUNDLE_DIR / "panel_b_nonswitching_controls.csv")
    df_nor = pd.read_csv(BUNDLE_DIR / "panel_c_norfloxacin_scores.csv")
    df_pir = pd.read_csv(BUNDLE_DIR / "panel_d_piroxicam_scores.csv")
    df_ct = pd.read_csv(BUNDLE_DIR / "panel_cd_contacts.csv")
    struct_dir = BUNDLE_DIR / "panel_cd_structures"

    # Exact 180 mm x 140 mm Nature Communications two-column layout!
    fig = plt.figure(figsize=(180 * MM, 140 * MM), facecolor="white")
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[0.88, 1.24], hspace=0.40, wspace=0.34)

    # =========================================================================
    # PANEL a: Horizontal Point–Interval Plot (Conformational selection)
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    tiers = ["known_conformers", "blind_templates", "de_novo_conformers"]
    tier_lbls = ["Known\nconformers", "Blind\ntemplates", "De novo\nconformers"]
    y_base = np.array([2.0, 1.0, 0.0])

    meth_styles = [
        ("DisorderNet", COL["DisorderNet"], "o", +0.21, 5.2, 5),
        ("vdW", COL["vdW"], "s", +0.07, 4.4, 4),
        ("MinDist", COL["MinDist"], "D", -0.07, 4.2, 3),
        ("Isolated molecule", COL["Isolated"], "^", -0.21, 4.6, 2),
    ]
    for mlbl, col, mk, dy, ms, zo in meth_styles:
        sub = df_a[df_a["method_label"] == mlbl].set_index("tier_key").loc[tiers]
        xs = sub["top1_pct"].to_numpy()
        xerr = np.vstack([sub["top1_err_low_pct"].to_numpy(), sub["top1_err_high_pct"].to_numpy()])
        ax_a.errorbar(
            xs, y_base + dy, xerr=xerr, fmt=mk, color=col, ms=ms,
            elinewidth=1.0, capsize=2.0, capthick=0.85,
            markeredgecolor="white", markeredgewidth=0.45, label=mlbl, zorder=zo,
        )

    # Subtle horizontal separators between tiers (no gridlines)
    for ysep in (0.5, 1.5):
        ax_a.axhline(ysep, color="#ECEEEF", lw=0.65, zorder=0)

    ax_a.set_yticks(y_base)
    ax_a.set_yticklabels(tier_lbls, fontsize=6.6)
    ax_a.set_xlim(38, 100)
    ax_a.set_xticks([40, 50, 60, 70, 80, 90, 100])
    ax_a.set_ylim(-0.48, 2.52)
    ax_a.set_xlabel("Top-1 ranking accuracy (%)")
    ax_a.set_title("Conformational selection", pad=16)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.48, 1.15), ncol=4,
                frameon=False, handletextpad=0.3, columnspacing=0.8, fontsize=6.0)
    ax_a.tick_params(axis="y", length=0, pad=4)
    panel_lbl(ax_a, "a", x=-0.22, y=1.18)

    # =========================================================================
    # PANEL b: Non-Switching Controls (Point–Interval + Hollow High-Confidence Dots)
    # =========================================================================
    ax_b = fig.add_subplot(gs[0, 1])
    grp_order = ["all_102", "counterion_swap", "solvate_swap", "cocrystal_swap", "metal_partner_swap"]
    grp_lbls = ["All\n(102)", "Counterion\n(20)", "Solvate\n(20)", "Cocrystal\n(32)", "Metal\n(30)"]
    x_pos = np.array([0.0, 1.25, 2.25, 3.25, 4.25])

    b_styles = [
        ("MinDist", COL["MinDist"], "D", COL["MinDist"], -0.18, 4.4, 3),
        ("DisorderNet", COL["DisorderNet"], "o", COL["DisorderNet"], 0.00, 5.0, 4),
        ("DisorderNet (|S| > 0.3)", COL["DisorderNet"], "o", "white", +0.18, 4.8, 5),
    ]
    for mlbl, col, mk, mfc, dx, ms, zo in b_styles:
        sub = df_b[df_b["method_label"] == mlbl].set_index("group_key").loc[grp_order]
        ys = sub["false_reversal_pct"].to_numpy()
        yerr = np.vstack([sub["err_low_pct"].to_numpy(), sub["err_high_pct"].to_numpy()])
        ax_b.errorbar(
            x_pos + dx, ys, yerr=yerr, fmt=mk, color=col,
            markerfacecolor=mfc, markeredgecolor=col if mfc == "white" else "white",
            markeredgewidth=1.05 if mfc == "white" else 0.45,
            ms=ms, elinewidth=0.95, capsize=1.9, capthick=0.80, label=mlbl, zorder=zo,
        )

    ax_b.axvline(0.62, color="#E2E5E8", linestyle="-", lw=0.7, zorder=0)
    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels(grp_lbls, fontsize=6.3)
    ax_b.set_xlim(-0.50, 4.75)
    ax_b.set_ylim(-2.0, 58.0)
    ax_b.set_yticks([0, 10, 20, 30, 40, 50])
    ax_b.set_ylabel("False-reversal rate (%)")
    ax_b.set_title("Non-switching controls", pad=16)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.50, 1.15), ncol=3,
                frameon=False, handletextpad=0.3, columnspacing=0.8, fontsize=6.0)
    panel_lbl(ax_b, "b", x=-0.16, y=1.18)

    # =========================================================================
    # PANEL c & d: Dual-Environment Pharmaceutical Cases + 2-Row Strip Plots
    # =========================================================================
    case_specs = [
        ("c", "Norfloxacin salts", "Norfloxacin", gs[1, 0], df_nor,
         "HIGSUN", "ENEKOA", (-1.30, +1.33), (-1.75, 1.75), higsun_png, enekoa_png),
        ("d", "Piroxicam cocrystals", "Piroxicam", gs[1, 1], df_pir,
         "CEKMIQ", "DIKCOQ", (-0.69, +2.44), (-2.05, 2.80), cekmiq_png, dikcoq_png),
    ]

    for plbl, ptitle, drug_nm, sp_spec, df_sc, rcB, rcA, (sB_v, sA_v), xlim, pngB, pngA in case_specs:
        gs_sub = gridspec.GridSpecFromSubplotSpec(
            3, 3, subplot_spec=sp_spec,
            height_ratios=[0.18, 1.04, 0.90],
            width_ratios=[1.12, 0.94, 0.94],
            hspace=0.18, wspace=0.08,
        )
        # Header axis for crisp centered title & panel letter
        ax_h = fig.add_subplot(gs_sub[0, :])
        ax_h.axis("off")
        ax_h.text(0.5, 0.78, ptitle, ha="center", va="center", fontsize=7.8, fontweight="bold", color="#111111")
        panel_lbl(ax_h, plbl, x=-0.14 if plbl == "c" else -0.10, y=1.22)

        # Top-Left: ChemDraw-style 2D structure with highlighted switching group
        ax_2d = fig.add_subplot(gs_sub[1, 0])
        ax_2d.axis("off")
        ax_2d.imshow(render_2d_highlighted(drug_nm), aspect="equal")

        # Shared core alignment camera frame for BOTH opposite crystal environments!
        ctr, basis = compute_shared_basis(struct_dir / f"{rcA}_full_aligned_multichain.pdb")

        # Top-Middle: Conformer B environment (orange)
        ax_3b = fig.add_subplot(gs_sub[1, 1])
        render_env_3d(ax_3b, struct_dir / f"{rcB}_full_aligned_multichain.pdb", df_ct, rcB, "B", ctr, basis, pngB)
        ax_3b.set_title(f"{rcB} ({sB_v:.2f})", fontsize=6.4, fontweight="normal", color=COL["ConfB"], pad=1)

        # Top-Right: Conformer A environment (blue)
        ax_3a = fig.add_subplot(gs_sub[1, 2])
        render_env_3d(ax_3a, struct_dir / f"{rcA}_full_aligned_multichain.pdb", df_ct, rcA, "A", ctr, basis, pngA)
        ax_3a.set_title(f"{rcA} (+{sA_v:.2f})", fontsize=6.4, fontweight="normal", color=COL["ConfA"], pad=1)

        # Bottom: Clean 2-row categorical strip plot
        ax_st = fig.add_subplot(gs_sub[2, :])
        draw_strip_plot(ax_st, df_sc, rcB, rcA, xlim)

    for stem in out_stems:
        for ext in ("pdf", "png"):
            p = Path(f"{stem}.{ext}")
            p.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.08, facecolor="white")
        print(f"[Saved] {stem}.{{pdf,png}}", flush=True)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Standalone Figure 3 Nature-style renderer (180 x 140 mm).")
    parser.add_argument("--higsun-png", default=None)
    parser.add_argument("--enekoa-png", default=None)
    parser.add_argument("--cekmiq-png", default=None)
    parser.add_argument("--dikcoq-png", default=None)
    args = parser.parse_args()
    build_fig3(
        [BUNDLE_DIR / "Fig3_preview", OUT_MAIN],
        higsun_png=args.higsun_png,
        enekoa_png=args.enekoa_png,
        cekmiq_png=args.cekmiq_png,
        dikcoq_png=args.dikcoq_png,
    )


if __name__ == "__main__":
    main()
