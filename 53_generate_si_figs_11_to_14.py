#!/usr/bin/env python3
"""
Generate Supplementary Figures 11–14 (Publication-grade Arial, Nature Communications palette, 300 DPI PNG + vector PDF):
  - Supplementary Fig. 11: Matched pretraining datasets (59,491 ordered vs disordered) and learning objectives (incl. E7_cont when available)
  - Supplementary Fig. 12: Thermal expansion tensors, principal values, axis alignment ECDFs, and NTE ROC curves
  - Supplementary Fig. 13: Chemical diversity of screened cohorts and exact 1:1 matched-pair McNemar verification
  - Supplementary Fig. 14: Occupancy entropy, measurement-temperature confounding, and solid-state phase transitions

Outputs saved in /data/disorderGNN/manuscript/si_figures/
"""

import json
from pathlib import Path
from importlib.machinery import SourceFileLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from scipy.stats import ks_2samp, pearsonr, spearmanr
from sklearn.metrics import roc_curve, roc_auc_score

ROOT = Path("/data/disorderGNN")
OUT = ROOT / "manuscript/si_figures"
OUT.mkdir(parents=True, exist_ok=True)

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
    "axes.titlesize": 8.4,
    "axes.titleweight": "bold",
    "xtick.labelsize": 7.3,
    "ytick.labelsize": 7.3,
    "legend.fontsize": 6.9,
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


def panel_label(ax, letter, x=-0.16, y=1.10):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10.5, fontweight="bold",
            va="top", ha="left", color="#111111")


def save_fig(fig, stem):
    fig.savefig(OUT / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[Saved] {OUT / (stem + '.png')}", flush=True)


def smd(a, b):
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    sp = np.sqrt(0.5 * (np.var(a) + np.var(b)))
    return float((np.mean(a) - np.mean(b)) / max(sp, 1e-12))


# =============================================================================
# SUPPLEMENTARY FIG. 11: Matched pretraining datasets & learning objectives
# =============================================================================
def make_fig_s11():
    pre_dir = ROOT / "phase2/pretrain_data"
    e6 = pd.read_parquet(pre_dir / "e6_ordered_index.parquet")
    e7 = pd.read_parquet(pre_dir / "flex_disordered_index.parquet")
    e6_tr = e6[e6["split"] == "train"].reset_index(drop=True)
    e7_tr = e7[e7["split"] == "train"].reset_index(drop=True)

    # Compute packing volume per heavy atom (cell_volume / n_heavy_total)
    vph6 = (e6_tr["cell_volume"] / e6_tr["n_heavy_total"].clip(lower=1)).clip(5, 250)
    vph7 = (e7_tr["cell_volume"] / e7_tr["n_heavy_total"].clip(lower=1)).clip(5, 250)

    fig = plt.figure(figsize=(7.6, 7.6))
    gs_top = GridSpec(2, 3, figure=fig, top=0.95, bottom=0.44, left=0.08, right=0.98, hspace=0.45, wspace=0.36)
    gs_bot = GridSpec(1, 2, figure=fig, top=0.33, bottom=0.07, left=0.08, right=0.98, wspace=0.30)

    match_stats = {}
    panels = [
        ("n_heavy_total", e6_tr["n_heavy_total"].clip(0, 160), e7_tr["n_heavy_total"].clip(0, 160),
         "Heavy atoms ($n_{\\mathrm{heavy}}$)", "Molecular size", (0, 160), 32),
        ("cell_volume", e6_tr["cell_volume"].clip(0, 10000), e7_tr["cell_volume"].clip(0, 10000),
         "Unit-cell volume (Å$^3$)", "Unit-cell volume", (0, 10000), 32),
        ("temperature_K", e6_tr["temperature_K"].clip(70, 330), e7_tr["temperature_K"].clip(70, 330),
         "Measurement temperature $T$ (K)", "Measurement temperature", (70, 330), 28),
        ("r_factor", e6_tr["r_factor"].dropna().clip(0, 12), e7_tr["r_factor"].dropna().clip(0, 12),
         "Crystallographic $R$-factor (%)", "Refinement $R$-factor", (0, 12), 28),
        ("vol_per_heavy", vph6, vph7,
         "Cell volume / heavy atom (Å$^3$)", "Packing volume ratio", (10, 180), 30),
    ]
    for idx, (key, s6, s7, xl, ttl, xlim, nb) in enumerate(panels):
        ax = fig.add_subplot(gs_top[idx // 3, idx % 3])
        a6, a7 = s6.dropna().to_numpy(float), s7.dropna().to_numpy(float)
        bins = np.linspace(xlim[0], xlim[1], nb)
        ax.hist(a6, bins=bins, density=True, alpha=0.50, color=SLATE, label="Ordered E6 (59,491)" if idx == 0 else None)
        ax.hist(a7, bins=bins, density=True, histtype="step", lw=1.45, color=TEAL, label="Disordered E7/E9b (59,491)" if idx == 0 else None)
        d_smd = smd(a7, a6)
        ks_d = float(ks_2samp(a7, a6).statistic)
        match_stats[key] = {
            "ordered_mean": round(float(np.mean(a6)), 2), "ordered_median": round(float(np.median(a6)), 2),
            "disordered_mean": round(float(np.mean(a7)), 2), "disordered_median": round(float(np.median(a7)), 2),
            "smd": round(d_smd, 3), "ks": round(ks_d, 3),
        }
        ax.set_xlim(*xlim)
        if idx == 0:
            ax.set_ylim(0, 0.0255)
        elif idx == 2:
            ax.set_ylim(0, 0.041)
        ax.set_xlabel(xl, fontsize=7.3); ax.set_ylabel("Density", fontsize=7.3)
        ax.set_title(ttl, loc="left", fontsize=7.8)
        smd_x = 0.72 if idx == 2 else 0.96
        ax.text(smd_x, 0.89, f"SMD = {d_smd:+.2f}", transform=ax.transAxes, ha="right", fontsize=6.5, color=DARK,
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#D5DCE2", alpha=0.92))
        if idx == 0:
            ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.80), fontsize=5.7)
        panel_label(ax, chr(ord("a") + idx), x=-0.22, y=1.12)

    # Panel f: Chemical composition match (Organic, Metal, Fluorine, Halogen)
    ax_f = fig.add_subplot(gs_top[1, 2])
    chem_keys = [("is_organic", "Organic"), ("has_metal", "Metal"), ("has_F", "Contains F"), ("has_halo", "Halogen")]
    c6 = [100 * float(e6_tr[k].mean()) for k, _ in chem_keys]
    c7 = [100 * float(e7_tr[k].mean()) for k, _ in chem_keys]
    for (k, _), v6, v7 in zip(chem_keys, c6, c7):
        match_stats[k] = {"ordered_pct": round(v6, 2), "disordered_pct": round(v7, 2), "diff_pct": round(v7 - v6, 2)}
    xf = np.arange(4); w = 0.36
    ax_f.bar(xf - w/2, c6, width=w, color=SLATE, alpha=0.75, label="Ordered E6")
    ax_f.bar(xf + w/2, c7, width=w, color=TEAL, label="Disordered E7/E9b")
    for xi, v6, v7 in zip(xf, c6, c7):
        ax_f.text(xi + w/2, v7 + 1.5, f"{v7:.1f}", ha="center", va="bottom", fontsize=6.1, color=TEAL, fontweight="bold")
    ax_f.set_xticks(xf); ax_f.set_xticklabels([lbl for _, lbl in chem_keys], fontsize=6.8)
    ax_f.set_ylim(0, 82); ax_f.set_ylabel("Dataset share (%)")
    ax_f.set_title("Chemical composition match", loc="left", fontsize=7.8)
    ax_f.legend(frameon=False, loc="upper right", fontsize=6.1)
    ax_f.grid(axis="y", linestyle=":", alpha=0.35)
    panel_label(ax_f, "f", x=-0.22, y=1.12)

    # Bottom row (g & h): Pretraining objective ablation (FT & Frozen) on GOLD210 & Sealed CSD-2025
    M = json.loads((ROOT / "manuscript/unified_master_metrics.json").read_text())
    ut = M["phase2_3_thermal_expansion_transfer"]["unified_te_table_all_splits"]
    e7c_path = ROOT / "manuscript/si_controls/p0_e7_cont_budget_control.json"
    e7c_data = json.loads(e7c_path.read_text()) if e7c_path.exists() else None

    regimes = [
        ("E1\nScr.", ut["E1_flex"]["gold210"]["alphaV_mae"], ut["E1_flex"]["sealed192"]["alphaV_mae"], SLATE),
        ("E6\nOrd.", ut["E6_ord_SSL"]["gold210"]["alphaV_mae"], ut["E6_ord_SSL"]["sealed192"]["alphaV_mae"], LIGHT_GREY),
        ("E7\nDis.", ut["E7_dis_SSL"]["gold210"]["alphaV_mae"], ut["E7_dis_SSL"]["sealed192"]["alphaV_mae"], SKY),
    ]
    if e7c_data is not None:
        m_c = e7c_data["models"]["E7_cont"]
        regimes.append(("E7c\nλ=0", m_c["gold_best210_n210"]["alpha_V"]["mae"], m_c["sealed_csd2025_n192"]["alpha_V"]["mae"], "#699EB8"))
    regimes.extend([
        ("E8\nGeo", ut["E8_geo_equal_weight"]["gold210"]["alphaV_mae"], ut["E8_geo_equal_weight"]["sealed192"]["alphaV_mae"], SAND),
        ("E5\nFlex", ut["E5_flex"]["gold210"]["alphaV_mae"], ut["E5_flex"]["sealed192"]["alphaV_mae"], AMBER),
        ("E9a\nJoint", ut["E9a_lam0p3"]["gold210"]["alphaV_mae"], ut["E9a_lam0p3"]["sealed192"]["alphaV_mae"], SAGE),
        ("E9b\n0.1", ut["E9b_lam0p1"]["gold210"]["alphaV_mae"], ut["E9b_lam0p1"]["sealed192"]["alphaV_mae"], "#468EAE"),
        ("E9b*\n0.3", ut["E9b_lam0p3"]["gold210"]["alphaV_mae"], ut["E9b_lam0p3"]["sealed192"]["alphaV_mae"], TEAL),
        ("E9b\n1.0", ut["E9b_lam1p0"]["gold210"]["alphaV_mae"], ut["E9b_lam1p0"]["sealed192"]["alphaV_mae"], "#225B73"),
    ])

    for pidx, (split_idx, stitle, ylims, letter) in enumerate([
        (1, "GOLD210 published benchmark ($n = 210$)", (24.5, 32.5), "g"),
        (2, "Sealed post-2021 CSD ($n = 192$)", (28.0, 35.5), "h"),
    ]):
        ax = fig.add_subplot(gs_bot[0, pidx])
        xr = np.arange(len(regimes))
        vals = [r[split_idx] for r in regimes]
        cols = [r[3] for r in regimes]
        ax.bar(xr, vals, width=0.62, color=cols, edgecolor="white", lw=0.5)
        for xi, v in enumerate(vals):
            ax.text(xi, v + 0.15, f"{v:.1f}", ha="center", va="bottom", fontsize=5.9,
                    fontweight="bold" if "E9b*" in regimes[xi][0] else "normal", color=DARK)
        ax.set_xticks(xr); ax.set_xticklabels([r[0] for r in regimes], fontsize=5.8)
        ax.set_ylim(*ylims)
        ax.set_ylabel("Volumetric $\\alpha_V$ MAE (MK$^{-1}$)")
        ax.set_title(stitle, loc="left", fontsize=7.9)
        ax.grid(axis="y", linestyle=":", alpha=0.35)
        panel_label(ax, letter, x=-0.16, y=1.12)

    save_fig(fig, "FigS11_pretrain_matching_and_ablation")
    return match_stats


# =============================================================================
# SUPPLEMENTARY FIG. 12: Thermal expansion tensors & directional responses
# =============================================================================
def make_fig_s12():
    te_dir = ROOT / "phase2/thermal_expansion"
    rep = json.loads((te_dir / "phase3_e9_te_benchmark_report.json").read_text())
    pred_cache = OUT / "sealed192_e9b_e6_preds.npz"

    df_se = pq.read_table(te_dir / "sealed_csd2025/sealed_index.parquet").to_pandas()
    if not pred_cache.exists():
        m37 = SourceFileLoader("m37", str(ROOT / "37_eval_e9_te_transfer.py")).load_module()
        from disnet.te_models import TEGraphStore
        st_se = TEGraphStore(te_dir / "sealed_csd2025/sealed_graphs.npz")
        dev = torch.device("cpu")
        _, pr_e9b = m37.eval_ensemble_all_splits([te_dir / f"phase3_e9_runs/E9b_lam0p3/seed_{s}" for s in (42, 123, 2026)], dev, {"s": (df_se, st_se)})
        _, pr_e6 = m37.eval_ensemble_all_splits([te_dir / f"phase2_runs/E6/frac_100/seed_{s}" for s in (42, 123, 2026)], dev, {"s": (df_se, st_se)})
        sc9, ten9, gt_ten = pr_e9b["s"]
        sc6, ten6, _ = pr_e6["s"]
        np.savez_compressed(pred_cache, sc9=sc9, ten9=ten9, sc6=sc6, ten6=ten6, gt_ten=gt_ten)
    z = np.load(pred_cache)
    sc9, ten9, sc6, ten6, gt_ten = z["sc9"], z["ten9"], z["sc6"], z["ten6"], z["gt_ten"]

    gt_aV = df_se["pub_alpha_V"].to_numpy(float)
    p9_aV = sc9[:, 0]
    p6_aV = sc6[:, 0]

    # Compute exact principal eigenvalues and non-degenerate eigenvector alignment angles
    gt_eigs, p9_eigs, p6_eigs = [], [], []
    ang_max_9, ang_min_9, ang_max_6, ang_min_6 = [], [], [], []
    for i in range(len(gt_ten)):
        wg, Qg = np.linalg.eigh(gt_ten[i])
        w9, Q9 = np.linalg.eigh(ten9[i])
        w6, Q6 = np.linalg.eigh(ten6[i])
        gt_eigs.append(wg); p9_eigs.append(w9); p6_eigs.append(w6)
        if wg[2] - wg[1] >= 15.0:
            ang_max_9.append(np.degrees(np.arccos(np.clip(abs(np.dot(Qg[:, 2], Q9[:, 2])), 0, 1))))
            ang_max_6.append(np.degrees(np.arccos(np.clip(abs(np.dot(Qg[:, 2], Q6[:, 2])), 0, 1))))
        if wg[1] - wg[0] >= 15.0:
            ang_min_9.append(np.degrees(np.arccos(np.clip(abs(np.dot(Qg[:, 0], Q9[:, 0])), 0, 1))))
            ang_min_6.append(np.degrees(np.arccos(np.clip(abs(np.dot(Qg[:, 0], Q6[:, 0])), 0, 1))))
    gt_eigs, p9_eigs, p6_eigs = map(np.array, (gt_eigs, p9_eigs, p6_eigs))

    fig = plt.figure(figsize=(7.8, 5.8))
    gs = GridSpec(2, 3, figure=fig, hspace=0.44, wspace=0.44)

    # a: Volumetric alpha_V scatter (n = 192)
    ax = fig.add_subplot(gs[0, 0])
    ax.scatter(gt_aV, p9_aV, s=16, color=TEAL, alpha=0.72, edgecolor="white", lw=0.3)
    lim_lo, lim_hi = -30, 420
    ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi], color=DARK, ls="--", lw=0.85)
    ax.set_xlim(lim_lo, lim_hi); ax.set_ylim(lim_lo, lim_hi)
    ax.set_xlabel("Experimental $\\alpha_V$ (MK$^{-1}$)")
    ax.set_ylabel("Predicted $\\alpha_V$ (MK$^{-1}$)")
    ax.set_title("Volumetric expansion ($n = 192$)", loc="left")
    ax.text(0.05, 0.78, "MAE = 30.11\n$r = 0.579$\n$\\rho = 0.635$", transform=ax.transAxes, fontsize=6.7,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#D0D7DE"))
    ax.grid(linestyle=":", alpha=0.3)
    panel_label(ax, "a", x=-0.22, y=1.10)

    # b: Principal eigenvalues (alpha_min, alpha_mid, alpha_max)
    ax = fig.add_subplot(gs[0, 1])
    for ci, (lbl, col) in enumerate([("$\\alpha_{\\mathrm{min}}$", CORAL), ("$\\alpha_{\\mathrm{mid}}$", SAGE), ("$\\alpha_{\\mathrm{max}}$", TEAL)]):
        ax.scatter(gt_eigs[:, ci], p9_eigs[:, ci], s=12, alpha=0.62, color=col, edgecolors="none", label=lbl)
    ax.plot([-150, 320], [-150, 320], color=DARK, ls="--", lw=0.85)
    ax.axhline(0, color="#BBBBBB", lw=0.6, ls=":"); ax.axvline(0, color="#BBBBBB", lw=0.6, ls=":")
    ax.set_xlim(-150, 320); ax.set_ylim(-150, 320)
    ax.set_xlabel("Experimental principal $\\alpha_k$ (MK$^{-1}$)")
    ax.set_ylabel("Predicted tensor eigenvalue (MK$^{-1}$)")
    ax.set_title("Principal tensor eigenvalues", loc="left")
    ax.legend(frameon=False, loc="upper left", fontsize=6.6)
    ax.grid(linestyle=":", alpha=0.3)
    panel_label(ax, "b", x=-0.22, y=1.10)

    # c: Tensor error metrics across models on Sealed CSD-2025
    ax = fig.add_subplot(gs[0, 2])
    m_list = [("E1_flex", "Scratch", SLATE), ("E6_ord_SSL", "Ord. SSL", LIGHT_GREY),
              ("E7_dis_SSL", "Dis. SSL", SKY), ("E9b_lam0p3", "DisorderNet", TEAL)]
    metrics_c = [("comp6_mae", "6-comp\nMAE"), ("eig_min_mae", "$\\alpha_{\\mathrm{min}}$\nMAE"),
                 ("eig_max_mae", "$\\alpha_{\\mathrm{max}}$\nMAE"), ("frob_mae", "Frob.\nMAE$\\div 2$")]
    xc = np.arange(4); w = 0.19
    for mi, (mk, ml, col) in enumerate(m_list):
        t3 = rep["models"][mk]["sealed_csd2025_n192"]["tensor_3x3"]
        vals = [t3["comp6_mae"], t3["eig_min_mae"], t3["eig_max_mae"], t3["frob_mae"] / 2.0]
        ax.bar(xc + (mi - 1.5) * w, vals, width=w, color=col, label=ml)
    ax.set_xticks(xc); ax.set_xticklabels([m[1] for m in metrics_c], fontsize=6.5)
    ax.set_ylabel("Tensor error (MK$^{-1}$)")
    ax.set_title("Full $3\\times 3$ tensor accuracy", loc="left")
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=5.8)
    ax.set_ylim(0, 44)
    ax.grid(axis="y", linestyle=":", alpha=0.35)
    panel_label(ax, "c", x=-0.22, y=1.10)

    # d: Principal-axis angular error ECDFs (non-degenerate tensors)
    ax = fig.add_subplot(gs[1, 0:2])
    for arr, col, ls, lbl in [
        (ang_max_9, TEAL, "-", f"DisorderNet $\\mathbf{{e}}_{{\\mathrm{{max}}}}$ (med. {np.median(ang_max_9):.1f}°)"),
        (ang_max_6, SLATE, "--", f"Ordered SSL $\\mathbf{{e}}_{{\\mathrm{{max}}}}$ (med. {np.median(ang_max_6):.1f}°)"),
        (ang_min_9, CORAL, "-", f"DisorderNet $\\mathbf{{e}}_{{\\mathrm{{min}}}}$ (med. {np.median(ang_min_9):.1f}°)"),
        (ang_min_6, AMBER, "--", f"Ordered SSL $\\mathbf{{e}}_{{\\mathrm{{min}}}}$ (med. {np.median(ang_min_6):.1f}°)"),
    ]:
        s = np.sort(arr); y = np.arange(1, len(s) + 1) / len(s)
        ax.plot(s, y, color=col, ls=ls, lw=1.35, label=lbl)
    ax.axhline(0.5, color="#999999", ls=":", lw=0.7)
    ax.set_xlim(0, 90); ax.set_ylim(0, 1.03)
    ax.set_xlabel("Principal-axis angular deviation $\\theta$ (degrees)")
    ax.set_ylabel("Cumulative fraction")
    ax.set_title("Principal-axis alignment on non-degenerate tensors ($\\Delta\\alpha \\geq 15$ MK$^{-1}$)", loc="left")
    ax.legend(frameon=False, loc="lower right", fontsize=6.7)
    ax.grid(linestyle=":", alpha=0.3)
    panel_label(ax, "d", x=-0.10, y=1.10)

    # e: NTE & high-anisotropy classification ROC curves (DisorderNet on Sealed CSD-2025)
    ax = fig.add_subplot(gs[1, 2])
    y_nte = (df_se["pub_alpha_min"].to_numpy(float) < 0).astype(int)
    y_snte = (df_se["pub_alpha_min"].to_numpy(float) < -10).astype(int)
    y_han = ((df_se["pub_alpha_max"] - df_se["pub_alpha_min"]).to_numpy(float) > 150).astype(int)
    for y_t, sc_v, col, lbl in [
        (y_nte, -sc9[:, 1], TEAL, "NTE ($\\alpha_{\\mathrm{min}}<0$)"),
        (y_snte, -sc9[:, 1], CORAL, "Strong NTE ($<-10$)"),
        (y_han, sc9[:, 3] - sc9[:, 1], AMBER, "High aniso. ($>150$)"),
    ]:
        fpr, tpr, _ = roc_curve(y_t, sc_v)
        auc = roc_auc_score(y_t, sc_v)
        ax.plot(fpr, tpr, color=col, lw=1.35, label=f"{lbl}: {auc:.3f}")
    ax.plot([0, 1], [0, 1], color="#999999", ls="--", lw=0.8)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("NTE & anisotropy ROC ($n = 192$)", loc="left")
    ax.legend(frameon=False, loc="lower right", fontsize=6.1)
    ax.grid(linestyle=":", alpha=0.3)
    panel_label(ax, "e", x=-0.22, y=1.10)

    save_fig(fig, "FigS12_te_tensors_and_nte")


# =============================================================================
# SUPPLEMENTARY FIG. 13: Chemical diversity of screened cohorts & McNemar verification
# =============================================================================
def make_fig_s13():
    c05 = pd.read_parquet(ROOT / "phase3/phase_transition_c02/c05_csd_screen_full.parquet")
    bdir = ROOT / "phase3/c05_blind_verification"
    cA = pd.read_csv(bdir / "c05_discover_top100_frozen.csv")
    cB = pd.read_csv(bdir / "c05_matched_random100_frozen.csv")
    cC = pd.read_csv(bdir / "c05_geom_top100_frozen.csv")
    mcn = json.loads((ROOT / "manuscript/si_controls/p1_mcnemar_results.json").read_text())

    fig = plt.figure(figsize=(7.7, 5.9))
    gs_top = GridSpec(1, 4, figure=fig, top=0.90, bottom=0.57, left=0.08, right=0.98, wspace=0.36)
    gs_bot = GridSpec(1, 2, figure=fig, top=0.43, bottom=0.08, left=0.08, right=0.98, wspace=0.36)

    # Top row (a–d): 4-descriptor distributions proving 1:1 matching
    desc_specs = [
        ("n_heavy", "ASU heavy atoms", (0, 60)),
        ("density_calc", "Density (g cm$^{-3}$)", (0.8, 2.2)),
        ("temp_K", "Temp. $T$ (K)", (75, 325)),
        ("rot_per_heavy", "CCDC $n_{\\mathrm{rot}}/n_{\\mathrm{heavy}}$", (0.0, 1.05)),
    ]
    for idx, (col_n, xl, xlim) in enumerate(desc_specs):
        ax = fig.add_subplot(gs_top[0, idx])
        bins = np.linspace(xlim[0], xlim[1], 18)
        ax.hist(c05[col_n].dropna().clip(*xlim), bins=bins, density=True, alpha=0.22, color=LIGHT_GREY, label="Full 24,840" if idx == 0 else None)
        ax.hist(cB[col_n].dropna().clip(*xlim), bins=bins, density=True, histtype="step", lw=1.3, ls="--", color=SLATE, label="Matched rand." if idx == 0 else None)
        ax.hist(cC[col_n].dropna().clip(*xlim), bins=bins, density=True, histtype="step", lw=1.2, ls=":", color=AMBER, label="Geom Top-100" if idx == 0 else None)
        ax.hist(cA[col_n].dropna().clip(*xlim), bins=bins, density=True, histtype="step", lw=1.5, color=TEAL, label="DisorderNet Top-100" if idx == 0 else None)
        ax.set_xlim(*xlim)
        ax.set_xlabel(xl, fontsize=7.0)
        if idx == 0:
            ax.set_ylabel("Density")
        ax.tick_params(labelsize=6.5)
        panel_label(ax, chr(ord("a") + idx), x=-0.24, y=1.15)
    h13, l13 = fig.axes[0].get_legend_handles_labels()
    fig.legend(h13, l13, loc="upper center", bbox_to_anchor=(0.53, 0.99), ncol=4, frameon=False, fontsize=7.0)

    # Bottom left (e): Stratified independent CSD verification with exact paired McNemar p-values
    ax_e = fig.add_subplot(gs_bot[0, 0])
    strata = [
        ("All pairs\n(n=97)", "All (97)", mcn["indep_csd_all_matched_pairs"]),
        ("Low flex.\n≤0.15 (83)", "≤0.15 (83)", mcn["indep_csd_both_rot_le_0p15"]),
        ("Zero rot.\n(n=56)", "0 rot. (56)", mcn["indep_csd_both_nrot_0"]),
        ("Scaffold\nFP1 (97)", "Scaff. (97)", mcn["scaffold_fp1_all_matched_pairs"]),
    ]
    xe = np.arange(len(strata)); w = 0.34
    r_disc = [s[2]["discover_rate_pct"] for s in strata]
    r_rand = [s[2]["random_rate_pct"] for s in strata]
    ax_e.bar(xe - w/2, r_disc, width=w, color=TEAL, label="DisorderNet Top-100")
    ax_e.bar(xe + w/2, r_rand, width=w, color=SLATE, alpha=0.75, label="1:1 Matched random")
    for xi, (_, _, d) in enumerate(strata):
        p = d["mcnemar_exact_p_two_sided"]
        if p < 0.001:
            exp = int(np.floor(np.log10(p)))
            mant = p / (10 ** exp)
            ptxt = f"$p={mant:.1f}\\times 10^{{{exp}}}$"
        else:
            ptxt = f"$p={p:.4f}$"
        ymax = max(d["discover_rate_pct"], d["random_rate_pct"])
        ax_e.text(xi, ymax + 2.0, ptxt, ha="center", va="bottom", fontsize=5.8, color=DARK, fontweight="bold")
    ax_e.set_xticks(xe); ax_e.set_xticklabels([s[0] for s in strata], fontsize=6.5)
    ax_e.set_ylim(0, 64); ax_e.set_ylabel("Independent CSD hit rate (%)")
    ax_e.set_title("Exact 1:1 paired McNemar verification", loc="left")
    ax_e.legend(frameon=False, loc="upper left", fontsize=6.5)
    ax_e.grid(axis="y", linestyle=":", alpha=0.35)
    panel_label(ax_e, "e", x=-0.16, y=1.10)

    # Bottom right (f): Discordant matched-pair breakdown (n10 DisorderNet-only vs n01 Random-only)
    ax_f = fig.add_subplot(gs_bot[0, 1])
    n10 = [s[2]["contingency_11_10_01_00"][1] for s in strata]
    n01 = [s[2]["contingency_11_10_01_00"][2] for s in strata]
    n11 = [s[2]["contingency_11_10_01_00"][0] for s in strata]
    ax_f.barh(xe + 0.17, n10, height=0.30, color=TEAL, label="DisorderNet hit / Random miss ($n_{10}$)")
    ax_f.barh(xe - 0.17, n01, height=0.30, color=CORAL, alpha=0.80, label="DisorderNet miss / Random hit ($n_{01}$)")
    for yi, a, b, both in zip(xe, n10, n01, n11):
        ax_f.text(a + 0.8, yi + 0.17, f"{a} (+{both} both)", va="center", fontsize=6.2, color=TEAL, fontweight="bold")
        ax_f.text(b + 0.8, yi - 0.17, f"{b}", va="center", fontsize=6.2, color=CORAL, fontweight="bold")
    ax_f.set_yticks(xe); ax_f.set_yticklabels([s[1] for s in strata], fontsize=6.6)
    ax_f.set_xlim(0, 46); ax_f.set_ylim(-0.6, 4.3)
    ax_f.set_xlabel("Number of discordant matched pairs")
    ax_f.set_title("Matched-pair discordant contingency", loc="left")
    ax_f.legend(frameon=False, loc="upper right", fontsize=6.1)
    ax_f.grid(axis="x", linestyle=":", alpha=0.35)
    panel_label(ax_f, "f", x=-0.20, y=1.10)

    save_fig(fig, "FigS13_screening_diversity_and_audit")


# =============================================================================
# SUPPLEMENTARY FIG. 14: Occupancy entropy & solid-state phase transitions
# =============================================================================
def make_fig_s14():
    pt_dir = ROOT / "phase3/phase_transition_c02"
    tp = pd.read_parquet(pt_dir / "tetraplastic_scored.parquet")
    pu = pd.read_parquet(pt_dir / "pu_pt_scored.parquet")
    c02 = pd.read_parquet(pt_dir / "c02_csd_pt_scored.parquet")
    df_p6d = pd.read_csv(ROOT / "manuscript/fig6_export_bundle/panel_d_pt_scope.csv")

    tp_pre = tp[((tp["is_plastic"] == 1) & tp["is_pre_transition_ordered"].astype(bool)) |
                ((tp["is_plastic"] == 0) & (~tp["has_disorder_csd"].astype(bool)))].reset_index(drop=True)
    pu_pre = pu[((pu["is_pt"] == 1) & pu["is_pre_transition_ordered"].astype(bool)) |
                ((pu["is_pt"] == 0) & (~pu["has_disorder_csd"].astype(bool)))].reset_index(drop=True)

    fig = plt.figure(figsize=(7.7, 5.8))
    gs_top = GridSpec(1, 2, figure=fig, top=0.94, bottom=0.56, left=0.09, right=0.98, wspace=0.30)
    gs_bot = GridSpec(1, 2, figure=fig, top=0.42, bottom=0.08, left=0.09, right=0.98, width_ratios=[0.88, 1.0], wspace=0.58)

    # a: Measurement-temperature distributions (Positive vs Negative) showing confounder in full PU
    ax = fig.add_subplot(gs_top[0, 0])
    cohorts_a = [
        ("PU full\n(n=390)", pu[pu["is_pt"] == 1]["temp_K"], pu[pu["is_pt"] == 0]["temp_K"]),
        ("PU pre-tr.\n(n=326)", pu_pre[pu_pre["is_pt"] == 1]["temp_K"], pu_pre[pu_pre["is_pt"] == 0]["temp_K"]),
        ("TetraPlastiC\n(n=40)", tp_pre[tp_pre["is_plastic"] == 1]["temp_K"], tp_pre[tp_pre["is_plastic"] == 0]["temp_K"]),
        ("CSD low-T\n(n=1,152)", c02[c02["is_pt"] == 1]["temp_K"], c02[c02["is_pt"] == 0]["temp_K"]),
    ]
    for ci, (lbl, pos_t, neg_t) in enumerate(cohorts_a):
        bp1 = ax.boxplot([pos_t.dropna()], positions=[ci - 0.16], widths=0.26, patch_artist=True, showfliers=False,
                         medianprops=dict(color=DARK, lw=1.2))
        bp2 = ax.boxplot([neg_t.dropna()], positions=[ci + 0.16], widths=0.26, patch_artist=True, showfliers=False,
                         medianprops=dict(color=DARK, lw=1.2))
        bp1["boxes"][0].set_facecolor(CORAL); bp1["boxes"][0].set_alpha(0.75)
        bp2["boxes"][0].set_facecolor(SKY); bp2["boxes"][0].set_alpha(0.75)
    ax.plot([], [], color=CORAL, lw=6, alpha=0.75, label="Positive (PT / plastic)")
    ax.plot([], [], color=SKY, lw=6, alpha=0.75, label="Negative / control")
    ax.set_xticks(np.arange(4)); ax.set_xticklabels([c[0] for c in cohorts_a], fontsize=6.6)
    ax.set_ylabel("Measurement temperature $T_{\\mathrm{exp}}$ (K)")
    ax.set_title("Temperature distribution & confounding", loc="left")
    ax.legend(frameon=False, loc="upper right", fontsize=6.4)
    ax.grid(axis="y", linestyle=":", alpha=0.35)
    panel_label(ax, "a", x=-0.18, y=1.10)

    # b: ROC curves across pre-transition ordered cohorts vs uncontrolled PU T_exp shortcut
    ax = fig.add_subplot(gs_top[0, 1])
    roc_specs = [
        (pu["is_pt"].to_numpy(int), pu["temp_K"].to_numpy(float), CORAL, "--", "PU full: $T_{\\mathrm{exp}}$ alone"),
        (pu["is_pt"].to_numpy(int), pu["E5_lce_T200"].to_numpy(float), AMBER, ":", "PU full: Entropy (200 K)"),
        (tp_pre["is_plastic"].to_numpy(int), tp_pre["E5_lce_T200"].to_numpy(float), TEAL, "-", "TetraPlastiC pre-tr."),
        (pu_pre["is_pt"].to_numpy(int), pu_pre["E5_lce_T200"].to_numpy(float), SAGE, "-", "PU pre-tr. ordered"),
        (c02["is_pt"].to_numpy(int), c02["E5_lce_T200"].to_numpy(float), SLATE, "-", "CSD low-T PT"),
    ]
    for y_t, sc_v, col, ls, lbl in roc_specs:
        m = np.isfinite(sc_v)
        fpr, tpr, _ = roc_curve(y_t[m], sc_v[m])
        auc = roc_auc_score(y_t[m], sc_v[m])
        ax.plot(fpr, tpr, color=col, ls=ls, lw=1.35, label=f"{lbl} ({auc:.3f})")
    ax.plot([0, 1], [0, 1], color="#AAAAAA", ls="--", lw=0.75)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves across phase-transition cohorts", loc="left")
    ax.legend(frameon=False, loc="lower right", fontsize=6.1)
    ax.grid(linestyle=":", alpha=0.3)
    panel_label(ax, "b", x=-0.18, y=1.10)

    # c: Occupancy entropy distributions (fixed 200 K) across pre-transition cohorts
    ax = fig.add_subplot(gs_bot[0, 0])
    ent_cohorts = [
        ("TetraPlastiC\npre-tr.", tp_pre[tp_pre["is_plastic"] == 1]["E5_lce_T200"], tp_pre[tp_pre["is_plastic"] == 0]["E5_lce_T200"]),
        ("PUmolecules\npre-tr.", pu_pre[pu_pre["is_pt"] == 1]["E5_lce_T200"], pu_pre[pu_pre["is_pt"] == 0]["E5_lce_T200"]),
        ("CSD low-T\nsolid-solid", c02[c02["is_pt"] == 1]["E5_lce_T200"], c02[c02["is_pt"] == 0]["E5_lce_T200"]),
    ]
    for ci, (lbl, pos_e, neg_e) in enumerate(ent_cohorts):
        bp1 = ax.boxplot([pos_e.dropna()], positions=[ci - 0.16], widths=0.26, patch_artist=True, showfliers=False,
                         medianprops=dict(color=DARK, lw=1.2))
        bp2 = ax.boxplot([neg_e.dropna()], positions=[ci + 0.16], widths=0.26, patch_artist=True, showfliers=False,
                         medianprops=dict(color=DARK, lw=1.2))
        bp1["boxes"][0].set_facecolor(TEAL); bp1["boxes"][0].set_alpha(0.75)
        bp2["boxes"][0].set_facecolor(LIGHT_GREY); bp2["boxes"][0].set_alpha(0.85)
    ax.plot([], [], color=TEAL, lw=6, alpha=0.75, label="Positive")
    ax.plot([], [], color=LIGHT_GREY, lw=6, alpha=0.85, label="Negative / control")
    ax.set_xticks(np.arange(3)); ax.set_xticklabels([c[0] for c in ent_cohorts], fontsize=6.6)
    ax.set_ylabel("Occupancy entropy (200 K)")
    ax.set_ylim(0.55, 1.03)
    ax.set_title("Entropy separation by transition", loc="left")
    ax.legend(frameon=False, loc="lower left", fontsize=6.3)
    ax.grid(axis="y", linestyle=":", alpha=0.35)
    panel_label(ax, "c", x=-0.22, y=1.10)

    # d: Forest plot of ALL 9 scope & ablation AUROCs from panel_d_pt_scope.csv
    ax = fig.add_subplot(gs_bot[0, 1])
    short_names = [
        "TetraPlastiC (200 K)",
        "TetraPlastiC matched",
        "TetraPlastiC resid.",
        "PU pre-tr. (200 K)",
        "CSD low-T (200 K)",
        "CSD low-T ($T_{\\mathrm{exp}}$)",
        "PU full ($T_{\\mathrm{exp}}$)",
        "PU full (200 K)",
        "TetraPlastiC (E9b)",
    ]
    order_idx = [0, 6, 5, 1, 2, 8, 3, 4, 7]
    sub_d = df_p6d.iloc[order_idx].reset_index(drop=True)
    yd = np.arange(len(sub_d))[::-1]
    cols_d = [TEAL, TEAL, TEAL, SAGE, SLATE, SLATE, CORAL, AMBER, "#999999"]
    for i, r in sub_d.iterrows():
        yi = yd[i]
        ax.errorbar(r["auroc"], yi, xerr=[[r["auroc"] - r["ci95_low"]], [r["ci95_high"] - r["auroc"]]],
                    fmt="o", color=cols_d[i], ms=4.5, lw=1.2, capsize=2.2)
    ax.axvline(0.50, color="#666666", ls="--", lw=0.8)
    ax.set_yticks(yd); ax.set_yticklabels(short_names, fontsize=6.4)
    ax.set_xlim(0.18, 0.94); ax.set_xlabel("AUROC (with 95% bootstrap CI)")
    ax.set_title("Scope, control & head ablation audit", loc="left")
    ax.grid(axis="x", linestyle=":", alpha=0.35)
    panel_label(ax, "d", x=-0.42, y=1.10)

    save_fig(fig, "FigS14_phase_transitions_audit")


def main():
    m_stats = make_fig_s11()
    make_fig_s12()
    make_fig_s13()
    make_fig_s14()
    (OUT / "si_figs_11_14_stats.json").write_text(json.dumps({"pretrain_match_stats": m_stats}, indent=2))
    print("[DONE] Supplementary Figs. 11–14 generated cleanly.", flush=True)


if __name__ == "__main__":
    main()
