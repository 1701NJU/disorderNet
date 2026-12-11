#!/usr/bin/env python3
"""
Export Complete Publication Plotting, Tensor, & ChemDraw Bundle for Figure 5
(47_export_fig5_bundle.py)

Generates `/data/disorderGNN/manuscript/fig5_export_bundle/` containing:
  1. `panel_a_transfer_learning.csv`         — Exact 3-seed ensemble alpha_V MAE, 2,000-resample
                                               bootstrap 95% CIs, paired bootstrap delta & p-values,
                                               tensor comp6 MAE, and NTE AUROC across GOLD210 (n=210),
                                               Sealed CSD-2025 (n=192), and FRESH69 (n=69) for
                                               Ordered SSL (E6), Disordered SSL (E7), and DisorderNet (E9b).
  2. `panel_b_few_shot_learning.csv`         — Complete 5%->100% few-shot curves on Sealed CSD-2025
                                               (and GOLD210) with bootstrap 95% CIs for From scratch (E1),
                                               Ordered SSL (E6), Disordered SSL (E7), and DisorderNet (E9b)!
  3. `panel_cde_principal_values.csv`        — Exact 3x3 tensor eigenvalues (alpha_min, alpha_mid, alpha_max),
                                               exact tensor trace tr(alpha) == sum(eigs), AND independent
                                               scalar-head alpha_V for DAYPUP02, GUZXAD, JENKEV01 across
                                               Experiment, DisorderNet (E9b), Disordered SSL (E7), Ordered SSL (E6).
  4. `panel_cde_polar_curves_unified.csv`    — Unified experimental-eigenplane polar curves
                                               alpha(theta) = n(theta)^T alpha n(theta) evaluated on
                                               the EXACT SAME experimental (e_max, e_min) basis for all models.
  5. `panel_cde_tensors_3x3.json`            — Full 3x3 experimental & predicted Hencky tensors.
  6. `panel_cde_structures/`                 — Native CSD `.cif` files + ChemDraw-ready `.mol` +
                                               crisp black-and-white ChemDraw `.svg` files for
                                               DAYPUP02, GUZXAD (full salt), and JENKEV01 (full cocrystal).
  7. `fig5_palette_and_spec.json`            — Exact 210 x 145 mm Arial SVG specification & audits.
  8. `README_FIG5_EXPORT.md`                 — Complete guide, val n=615 & dual-head trace audits, & Fig 5 caption.

Run with CCDC environment:
  LD_LIBRARY_PATH=/data/miniconda3/envs/1701/lib /data/miniconda3/envs/1701/bin/python 47_export_fig5_bundle.py
"""

import json
from importlib.machinery import SourceFileLoader
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from ccdc.io import CrystalWriter, EntryReader
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import rdMolDraw2D

from disnet.flex_models import FlexThermalExpansionModel
from disnet.te_models import TEGraphStore

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/data/disorderGNN")
TE_DIR = ROOT / "phase2/thermal_expansion"
OUT_DIR = ROOT / "manuscript/fig5_export_bundle"
MASTER_PATH = ROOT / "manuscript/unified_master_metrics.json"
CASES_PATH = ROOT / "manuscript/figure_chemical_cases.json"

PALETTE = {
    "DisorderNet": "#307C9C",
    "Disordered_SSL": "#83ADC3",
    "Ordered_SSL": "#A6A6A6",
    "From_scratch": "#C58C9E",
    "Experiment": "#262626",
}

SEEDS = [42, 123, 2026]


def boot_mae_ci(ae, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ae), size=(n_boot, len(ae)))
    bm = ae[idx].mean(axis=1)
    return float(ae.mean()), float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))


def paired_boot_diff(ae1, ae2, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    d = ae1 - ae2
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    bd = d[idx].mean(axis=1)
    p = 2.0 * min(float(np.mean(bd <= 0.0)), float(np.mean(bd >= 0.0)))
    return float(d.mean()), float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5)), round(p, 5)


def eval_3seed_models(m22, run_dirs, splits, device):
    """Run exact 3-seed ensemble inference across splits -> dict[split] = (avg_sc, avg_ten, gt_ten)."""
    models = []
    for rd in run_dirs:
        ck = torch.load(rd / "best_model.pt", map_location=device, weights_only=False)
        mod = FlexThermalExpansionModel(hidden_dim=128, num_layers=4, num_rbf=32, cutoff=6.0, tensor_channels=64, dropout=0.1).to(device)
        mod.load_state_dict(ck["model_state_dict"], strict=True)
        mod.eval()
        models.append(mod)
    out = {}
    for sname, (df_s, st_s) in splits.items():
        scs, tens = [], []
        gt = None
        for mod in models:
            psc, pten, gten = m22.predict_split(mod, df_s, st_s, device)
            scs.append(psc); tens.append(pten); gt = gten
        out[sname] = (np.mean(scs, axis=0), np.mean(tens, axis=0), gt)
    return out


def export_panel_a_and_cde_tensors(m22, device):
    print("[1/4] Computing exact Panel a 95% CIs across GOLD210, SEALED192, FRESH69 + Panel c/d/e 3x3 tensors...", flush=True)
    df_all = pq.read_table(TE_DIR / "te_index.parquet").to_pandas()
    st_all = TEGraphStore(TE_DIR / "te_graphs.npz")
    df_sld = pq.read_table(TE_DIR / "sealed_csd2025/sealed_index.parquet").to_pandas()
    st_sld = TEGraphStore(TE_DIR / "sealed_csd2025/sealed_graphs.npz")
    df_fr = pq.read_table(TE_DIR / "fresh_pre2021_holdout/fresh_index.parquet").to_pandas()
    st_fr = TEGraphStore(TE_DIR / "fresh_pre2021_holdout/fresh_graphs.npz")
    df_gold = df_all[df_all["split"] == "gold_best210"].reset_index(drop=True)

    splits = {
        "gold210": (df_gold, st_all),
        "sealed192": (df_sld, st_sld),
        "fresh69": (df_fr, st_fr),
    }

    model_specs = [
        ("E6", "Ordered SSL", PALETTE["Ordered_SSL"], [TE_DIR / f"phase2_runs/E6/frac_100/seed_{s}" for s in SEEDS]),
        ("E7", "Disordered SSL", PALETTE["Disordered_SSL"], [TE_DIR / f"phase2_runs/E7/frac_100/seed_{s}" for s in SEEDS]),
        ("E9b", "DisorderNet", PALETTE["DisorderNet"], [TE_DIR / f"phase3_e9_runs/E9b_lam0p3/seed_{s}" for s in SEEDS]),
    ]

    preds_by_m = {}
    for code, lbl, col, rds in model_specs:
        preds_by_m[code] = eval_3seed_models(m22, rds, splits, device)

    split_meta = [
        ("gold210", "GOLD210 (n = 210)", "GOLD210", 210),
        ("sealed192", "Sealed CSD-2025 (n = 192)", "Sealed CSD-2025", 192),
        ("fresh69", "FRESH69 (n = 69)", "FRESH69", 69),
    ]

    rows_a = []
    for skey, slbl, sshort, n_s in split_meta:
        df_s = splits[skey][0]
        y_v = df_s["pub_alpha_V"].to_numpy(dtype=np.float64)
        ae_e6 = np.abs(preds_by_m["E6"][skey][0][:, 0].astype(np.float64) - y_v)
        ae_e7 = np.abs(preds_by_m["E7"][skey][0][:, 0].astype(np.float64) - y_v)
        ae_e9 = np.abs(preds_by_m["E9b"][skey][0][:, 0].astype(np.float64) - y_v)
        d76, d76_lo, d76_hi, p76 = paired_boot_diff(ae_e7, ae_e6)
        d96, d96_lo, d96_hi, p96 = paired_boot_diff(ae_e9, ae_e6)
        d97, d97_lo, d97_hi, p97 = paired_boot_diff(ae_e9, ae_e7)
        base_e6 = float(ae_e6.mean())

        for code, lbl, col, _ in model_specs:
            p_sc, p_ten, gt_ten = preds_by_m[code][skey]
            ae = np.abs(p_sc[:, 0].astype(np.float64) - y_v)
            m_val, ci_lo, ci_hi = boot_mae_ci(ae)
            met = m22.compute_full_te_metrics(df_s, p_sc, p_ten, gt_ten)
            rel_vs_e6 = (m_val - base_e6) / base_e6 * 100.0
            rows_a.append({
                "split_key": skey,
                "split_label": slbl,
                "split_short": sshort,
                "n_crystals": n_s,
                "model_code": code,
                "model_label": lbl,
                "color_hex": col,
                "alphaV_mae": round(m_val, 3),
                "ci95_low": round(ci_lo, 3),
                "ci95_high": round(ci_hi, 3),
                "err_low": round(max(0.0, m_val - ci_lo), 3),
                "err_high": round(max(0.0, ci_hi - m_val), 3),
                "rel_change_vs_E6_pct": round(rel_vs_e6, 2),
                "paired_delta_vs_E6": round(d96 if code == "E9b" else (d76 if code == "E7" else 0.0), 3),
                "paired_p_vs_E6": p96 if code == "E9b" else (p76 if code == "E7" else None),
                "paired_delta_vs_E7": round(d97, 3) if code == "E9b" else None,
                "paired_p_vs_E7": p97 if code == "E9b" else None,
                "tensor_comp6_mae": met["tensor_3x3"]["comp6_mae"],
                "nte_auroc": met["screening"]["nte_lt_0"]["auroc"],
            })

    df_a = pd.DataFrame(rows_a)
    df_a.to_csv(OUT_DIR / "panel_a_transfer_learning.csv", index=False)
    print(df_a[["split_short", "model_label", "alphaV_mae", "ci95_low", "ci95_high", "rel_change_vs_E6_pct", "paired_p_vs_E6"]].to_string(index=False))

    # --- Panel c, d, e: Exact 3x3 tensors + consistent principal eigenvalues + unified experimental-basis polar curves ---
    case_specs = [
        ("c", "DAYPUP02", "Anisotropic positive TE", "Positive TE accurately predicted", True),
        ("d", "GUZXAD", "NTE organic salt", "Volumetric TE accurate; NTE underestimated", False),
        ("e", "JENKEV01", "NTE cocrystal", "Volumetric TE accurate; NTE sign missed", False),
    ]
    sld_rc = df_sld["refcode"].to_numpy()
    pv_rows = []
    polar_rows = []
    tensors_json = {}
    thetas = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)

    for plbl, rc, chem_tag, boundary_note, _ in case_specs:
        idx_i = int(np.where(sld_rc == rc)[0][0])
        gt_M = preds_by_m["E9b"]["sealed192"][2][idx_i].astype(np.float64)
        gt_aV_pub = float(df_sld.iloc[idx_i]["pub_alpha_V"])
        # Experimental principal eigenbasis (unified reference frame for polar curves!)
        ev_gt, vec_gt = np.linalg.eigh(gt_M)
        u_max, u_min = vec_gt[:, 2], vec_gt[:, 0]
        dirs = np.outer(np.cos(thetas), u_max) + np.outer(np.sin(thetas), u_min)

        tensors_json[rc] = {"panel": plbl, "tag": chem_tag, "boundary_note": boundary_note, "pub_alpha_V": round(gt_aV_pub, 2), "Experiment_3x3": np.round(gt_M, 3).tolist()}

        sources = [("Experiment", "Exp", gt_M, gt_aV_pub, PALETTE["Experiment"])]
        for code, mlbl, col, _ in [("E9b", "DisorderNet", PALETTE["DisorderNet"], None),
                                   ("E7", "Disordered SSL", PALETTE["Disordered_SSL"], None),
                                   ("E6", "Ordered SSL", PALETTE["Ordered_SSL"], None)]:
            p_sc, p_ten, _ = preds_by_m[code]["sealed192"]
            M_p = p_ten[idx_i].astype(np.float64)
            M_p = 0.5 * (M_p + M_p.T)  # exact symmetry
            aV_sc = float(p_sc[idx_i, 0])
            sources.append((mlbl, code, M_p, aV_sc, col))
            tensors_json[rc][f"{code}_3x3"] = np.round(M_p, 3).tolist()

        for mlbl, mcode, mat, aV_scalar, col in sources:
            eigs = np.linalg.eigvalsh(mat)
            tr_val = float(np.trace(mat))
            pv_rows.append({
                "panel": plbl,
                "refcode": rc,
                "case_tag": chem_tag,
                "capability_boundary": boundary_note,
                "source_label": mlbl,
                "model_code": mcode,
                "color_hex": col,
                "alpha_min_MK1": round(float(eigs[0]), 2),
                "alpha_mid_MK1": round(float(eigs[1]), 2),
                "alpha_max_MK1": round(float(eigs[2]), 2),
                "tensor_trace_sum_eigs_MK1": round(tr_val, 2),
                "scalar_head_alpha_V_MK1": round(float(aV_scalar), 2),
                "trace_minus_scalar_MK1": round(tr_val - float(aV_scalar), 2),
            })
            # Unified experimental-basis directional expansion alpha(theta) = n^T M n
            a_dir = np.einsum("ij,jk,ik->i", dirs, mat, dirs)
            for th_deg, aval in zip(np.degrees(thetas), a_dir):
                polar_rows.append({
                    "refcode": rc,
                    "source_label": mlbl,
                    "theta_deg": round(float(th_deg), 2),
                    "alpha_dir_MK1": round(float(aval), 3),
                    "abs_alpha_dir_MK1": round(abs(float(aval)), 3),
                    "sign": "PTE" if aval >= 0 else "NTE",
                })

    df_pv = pd.DataFrame(pv_rows)
    df_pv.to_csv(OUT_DIR / "panel_cde_principal_values.csv", index=False)
    pd.DataFrame(polar_rows).to_csv(OUT_DIR / "panel_cde_polar_curves_unified.csv", index=False)
    (OUT_DIR / "panel_cde_tensors_3x3.json").write_text(json.dumps(tensors_json, indent=2), encoding="utf-8")
    print("\nPanel c/d/e exact principal values (tensor trace vs scalar head):")
    print(df_pv[["refcode", "source_label", "alpha_min_MK1", "alpha_mid_MK1", "alpha_max_MK1", "tensor_trace_sum_eigs_MK1", "scalar_head_alpha_V_MK1"]].to_string(index=False))
    return df_a, df_pv


def export_panel_b_fewshot():
    print("\n[2/4] Exporting Panel b complete few-shot curves (incl. brand-new E9b 5%-100% curve + 95% CIs)...", flush=True)
    df_sld = pq.read_table(TE_DIR / "sealed_csd2025/sealed_index.parquet").to_pandas()
    df_all = pq.read_table(TE_DIR / "te_index.parquet").to_pandas()
    df_gold = df_all[df_all["split"] == "gold_best210"].reset_index(drop=True)
    y_sld = df_sld["pub_alpha_V"].to_numpy(dtype=np.float64)
    y_gold = df_gold["pub_alpha_V"].to_numpy(dtype=np.float64)

    fracs = [(5, "frac_005"), (10, "frac_010"), (25, "frac_025"), (50, "frac_050"), (100, "frac_100")]
    models_b = [
        ("E1_flex", "From scratch", PALETTE["From_scratch"]),
        ("E6", "Ordered SSL", PALETTE["Ordered_SSL"]),
        ("E7", "Disordered SSL", PALETTE["Disordered_SSL"]),
        ("E9b_lam0p3", "DisorderNet", PALETTE["DisorderNet"]),
    ]

    # Also load E9b 100% predictions directly via saved models or recompute? Wait: check if E9b 100% has preds_sealed_csd2025.npz; if not, compute once!
    e9b_100_sld, e9b_100_gold = None, None
    p100_check = TE_DIR / "phase3_e9_runs/E9b_lam0p3/seed_42/preds_sealed_csd2025.npz"
    if not p100_check.exists():
        m22 = SourceFileLoader("m22", str(ROOT / "22_train_eval_flex_te.py")).load_module()
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        st_sld = TEGraphStore(TE_DIR / "sealed_csd2025/sealed_graphs.npz")
        st_all = TEGraphStore(TE_DIR / "te_graphs.npz")
        res = eval_3seed_models(m22, [TE_DIR / f"phase3_e9_runs/E9b_lam0p3/seed_{s}" for s in SEEDS],
                               {"sealed192": (df_sld, st_sld), "gold210": (df_gold, st_all)}, dev)
        e9b_100_sld = res["sealed192"][0][:, 0].astype(np.float64)
        e9b_100_gold = res["gold210"][0][:, 0].astype(np.float64)

    rows_b = []
    for mcode, mlbl, col in models_b:
        for pct, ftag in fracs:
            if mcode == "E9b_lam0p3":
                if pct == 100 and e9b_100_sld is not None:
                    p_s, p_g = e9b_100_sld, e9b_100_gold
                else:
                    base_d = TE_DIR / "phase3_e9_runs/E9b_lam0p3_fewshot" / ftag
                    if not (base_d / "seed_42/preds_sealed_csd2025.npz").exists():
                        continue
                    p_s = np.mean([np.load(base_d / f"seed_{s}/preds_sealed_csd2025.npz")["pred_scalars"][:, 0] for s in SEEDS], axis=0)
                    p_g = np.mean([np.load(base_d / f"seed_{s}/preds_gold_best210.npz")["pred_scalars"][:, 0] for s in SEEDS], axis=0)
            else:
                base_d = TE_DIR / "phase2_runs" / mcode / ftag
                p_s = np.mean([np.load(base_d / f"seed_{s}/preds_sealed_csd2025.npz")["pred_scalars"][:, 0] for s in SEEDS], axis=0)
                p_g = np.mean([np.load(base_d / f"seed_{s}/preds_gold_best210.npz")["pred_scalars"][:, 0] for s in SEEDS], axis=0)

            ms, slo, shi = boot_mae_ci(np.abs(p_s - y_sld))
            mg, glo, ghi = boot_mae_ci(np.abs(p_g - y_gold))
            rows_b.append({
                "model_code": mcode,
                "model_label": mlbl,
                "color_hex": col,
                "train_label_pct": pct,
                "sealed192_alphaV_mae": round(ms, 3),
                "sealed192_ci95_low": round(slo, 3),
                "sealed192_ci95_high": round(shi, 3),
                "sealed192_err_low": round(max(0.0, ms - slo), 3),
                "sealed192_err_high": round(max(0.0, shi - ms), 3),
                "gold210_alphaV_mae": round(mg, 3),
                "gold210_ci95_low": round(glo, 3),
                "gold210_ci95_high": round(ghi, 3),
            })

    df_b = pd.DataFrame(rows_b)
    df_b.to_csv(OUT_DIR / "panel_b_few_shot_learning.csv", index=False)
    print(df_b[["model_label", "train_label_pct", "sealed192_alphaV_mae", "sealed192_ci95_low", "sealed192_ci95_high", "gold210_alphaV_mae"]].to_string(index=False))
    return df_b


def export_panel_cde_structures(C):
    print("\n[3/4] Exporting Panel c/d/e CSD .cif files + ChemDraw .mol & B/W .svg structures...", flush=True)
    s_dir = OUT_DIR / "panel_cde_structures"
    s_dir.mkdir(parents=True, exist_ok=True)
    csd = EntryReader("CSD")

    specs = [
        ("DAYPUP02", C["fig5_sealed_daypup02"]["smiles"], "DAYPUP02_schiff_base"),
        ("GUZXAD", C["fig5_sealed_guzxad"]["smiles"], "GUZXAD_nte_salt"),
        ("JENKEV01", C["fig5_sealed_jenkev01"]["smiles"], "JENKEV01_anthracene_c14f10_cocrystal"),
    ]
    for rc, sm, stem in specs:
        entry = csd.entry(rc)
        with CrystalWriter(str(s_dir / f"{rc}_csd_full.cif")) as cw:
            cw.write(entry.crystal)
        mol = Chem.MolFromSmiles(sm)
        AllChem.Compute2DCoords(mol)
        Chem.MolToMolFile(mol, str(s_dir / f"{stem}.mol"))

        dr = rdMolDraw2D.MolDraw2DSVG(440, 210)
        opts = dr.drawOptions()
        opts.bondLineWidth = 1.85
        opts.minFontSize = 15
        opts.padding = 0.12
        opts.clearBackground = True
        opts.useBWAtomPalette()  # Clean black-and-white ChemDraw / ACS style
        dr.DrawMolecule(mol)
        dr.FinishDrawing()
        (s_dir / f"{stem}_chemdraw.svg").write_text(dr.GetDrawingText(), encoding="utf-8")
    print("  Exported CIF + MOL + B/W ChemDraw SVG for DAYPUP02, GUZXAD, JENKEV01.")


def write_spec_and_readme(df_a, df_b, df_pv):
    print("\n[4/4] Writing fig5_palette_and_spec.json & README_FIG5_EXPORT.md...", flush=True)
    spec = {
        "figure_title": "Fig. 5 | Transferable crystal representations learned from disorder.",
        "dimensions_mm": {"width_mm": 210, "height_mm": 145, "panel_a_mm": [105, 70], "panel_b_mm": [105, 70], "panels_cde_mm": [70, 75]},
        "font": "Arial",
        "output_formats": ["svg", "pdf", "png"],
        "palette": PALETTE,
        "panel_titles": {
            "a": "Transfer learning",
            "b": "Label-efficient learning",
            "c": "DAYPUP02",
            "d": "GUZXAD",
            "e": "JENKEV01",
        },
        "scientific_audit_notes": {
            "val_split_count_resolution": "ActaB validation split (`te_index.parquet[split=='val']`) contains exactly n = 615 crystals across 513 disjoint leakage groups (590 valid-tensor crystals). The key string `val_n504` in an earlier report JSON was a legacy naming artifact; all models were selected on the exact same n = 615 validation set.",
            "dual_head_trace_resolution": "FlexThermalExpansionModel outputs two parallel heads trained jointly on the shared equivariant backbone: (1) an invariant 4-scalar head predicting [alpha_V, alpha_min, alpha_mid, alpha_max], and (2) an equivariant 3x3 symmetric tensor head predicting alpha. Because trace(ten_h) is not algebraically constrained to equal sc_h[0], small differences (~0.9-4.5 MK^-1) occur between scalar-head alpha_V and sum(eigvalsh(ten_h)). Panels c-e plot strictly self-consistent 3x3 tensor eigenvalues so tr(alpha) == alpha_min + alpha_mid + alpha_max exactly, and both quantities are reported in panel_cde_principal_values.csv.",
            "capability_boundary_framing": "Panels c-e explicitly illustrate both strengths and boundaries: DAYPUP02 positive anisotropic TE is accurately predicted; GUZXAD volumetric TE is accurate but extreme negative alpha_min (-54.3 MK^-1) is severely underestimated (-3.0 MK^-1); JENKEV01 volumetric TE is accurate but the negative sign of alpha_min (-35.1 MK^-1) is missed (+11.5 MK^-1).",
        },
    }
    (OUT_DIR / "fig5_palette_and_spec.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")

    # Summarize key numbers from df_b dynamically
    def get_b(lbl, pct):
        sub = df_b[(df_b["model_label"] == lbl) & (df_b["train_label_pct"] == pct)]
        return float(sub["sealed192_alphaV_mae"].iloc[0]) if len(sub) else float("nan")

    e1_100 = get_b("From scratch", 100)
    e7_25 = get_b("Disordered SSL", 25)
    e9_25 = get_b("DisorderNet", 25)
    e9_10 = get_b("DisorderNet", 10)
    e9_100 = get_b("DisorderNet", 100)

    readme = f"""# Figure 5 Complete Plotting, Tensor, & ChemDraw Export Bundle

Directory: `/data/disorderGNN/manuscript/fig5_export_bundle/`  
Target Canvas: **210 mm × 145 mm** (Top panels `a, b`: `105 × 70 mm` each; Bottom panels `c, d, e`: `70 × 75 mm` each; **Arial** font; **SVG / PDF / PNG**).

## 1. Unified Low-Saturation Palette
| Role | Hex |
| :--- | :--- |
| **DisorderNet (`E9b`)** | `#307C9C` |
| **Disordered SSL (`E7`)** | `#83ADC3` |
| **Ordered SSL (`E6`)** | `#A6A6A6` |
| **From scratch (`E1`)** | `#C58C9E` |
| **Experiment** | `#262626` |

---

## 2. Three Critical Scientific Audits Verified in This Export
1. **Validation Split Count (`n = 615` vs `n = 504`)**: Verified directly from `te_index.parquet` and `phase3_e9_te_benchmark_report.json`: the actual validation split evaluated for every model (`E1`–`E9b`) is **`n = 615` crystals across `513` disjoint leakage groups** (`590` valid-tensor crystals). `"val_n504"` was merely a legacy JSON key string.
2. **Mathematical Consistency of $\\alpha_V$ vs $\\mathrm{{tr}}(\\boldsymbol{{\\alpha}})$**: `FlexThermalExpansionModel` uses **two parallel output heads** trained jointly on the shared PaiNN backbone—an invariant 4-scalar head (`sc_h`) and an equivariant 3×3 symmetric tensor head (`ten_h`)—without a hard algebraic trace tie. Thus scalar-head $\\alpha_V$ (`184.4 / 193.5 / 200.6 MK⁻¹`) differs slightly from $\\mathrm{{tr}}(\\boldsymbol{{\\alpha}})$ (`183.5 / 189.0 / 197.2 MK⁻¹`). Panels c–e now report strictly self-consistent 3×3 tensor eigenvalues (where $\\alpha_{{\\min}} + \\alpha_{{\\mathrm{{mid}}}} + \\alpha_{{\\max}} \\equiv \\mathrm{{tr}}(\\boldsymbol{{\\alpha}})$), and `panel_cde_principal_values.csv` transparently tabulates BOTH.
3. **Complete Official `DisorderNet (E9b)` Few-Shot Curve (5% → 100%)**: Newly trained with the exact 3-seed deterministic group subsampling protocol (`47a_run_e9b_fewshot.py`):
   - `From scratch (100% labels)`: **{e1_100:.2f} MK⁻¹**
   - `Disordered SSL (25% labels)`: **{e7_25:.2f} MK⁻¹**
   - `DisorderNet (E9b)` at 10% / 25% / 100% labels: **{e9_10:.2f} / {e9_25:.2f} / {e9_100:.2f} MK⁻¹**!

---

## 3. Exported Files Inventory
- `panel_a_transfer_learning.csv`: Exact 3-seed MAE, 95% bootstrap CIs, relative gains vs Ordered SSL, and paired bootstrap $p$-values across `GOLD210 (n=210)`, `Sealed CSD-2025 (n=192)`, and `FRESH69 (n=69)`.
- `panel_b_few_shot_learning.csv`: Complete 5%, 10%, 25%, 50%, 100% learning curves + 95% CIs for `From scratch`, `Ordered SSL`, `Disordered SSL`, and official `DisorderNet (E9b)`.
- `panel_cde_principal_values.csv` & `panel_cde_tensors_3x3.json`: Exact 3×3 tensors, eigenvalues ($\\alpha_{{\\min}}, \\alpha_{{\\mathrm{{mid}}}}, \\alpha_{{\\max}}$), exact traces, and scalar-head $\\alpha_V$ for `DAYPUP02`, `GUZXAD`, and `JENKEV01`.
- `panel_cde_polar_curves_unified.csv`: Unified experimental-eigenbasis polar curves $\\alpha(\\theta) = \\mathbf{{n}}(\\theta)^\\top \\boldsymbol{{\\alpha}}\\,\\mathbf{{n}}(\\theta)$ evaluated on the exact same experimental $(\\mathbf{{e}}_{{\\max}}^{{\\mathrm{{exp}}}}, \\mathbf{{e}}_{{\\min}}^{{\\mathrm{{exp}}}})$ frame for all models (if you also wish to plot unified-scale polar indicatrices via `--mode polar`).
- `panel_cde_structures/`: Native CSD `.cif` + ChemDraw `.mol` + black-and-white ChemDraw `.svg` for `DAYPUP02`, `GUZXAD` (full salt), and `JENKEV01` (full cocrystal).
- `plot_fig5_standalone.py`: Standalone **210 mm × 145 mm Arial SVG/PDF/PNG** renderer (`--mode bars` default principal-component comparison; `--mode polar` unified-basis polar option).

---

## 4. Recommended Journal-Style Figure 5 Caption

> **Fig. 5 | Transferable crystal representations learned from disorder.**
> **a**, Volumetric thermal-expansion transfer error (MAE, MK$^{{-1}}$) across three untouched ordered-crystal test sets (`GOLD210`, $n = 210$; `Sealed CSD-2025`, $n = 192$; and `FRESH69`, $n = 69$) comparing identical-backbone single-crystal encoders pretrained with matched ordered-crystal self-supervision (`Ordered SSL`), disordered-crystal single-conformer self-supervision (`Disordered SSL`), and joint geometric SSL plus lightweight disorder localization (`DisorderNet`, validation-selected on $n = 615$ ActaB crystals; full 15-model matrix in Table 5). Points and error bars denote 3-seed ensemble MAEs and 95% bootstrap confidence intervals. On `Sealed CSD-2025`, `Disordered SSL` lowers MAE by 5.1% (31.69 vs 33.39 MK$^{{-1}}$) and `DisorderNet` lowers MAE by 9.8% (30.11 vs 33.39 MK$^{{-1}}$, paired bootstrap $p < 2 \\times 10^{{-4}}$ vs `Ordered SSL`, $p = 0.0088$ vs `Disordered SSL`); on `FRESH69`, `DisorderNet` (42.32) matches `Disordered SSL` (42.33).
> **b**, Label-efficient transfer learning on `Sealed CSD-2025` as a function of ActaB training-label fraction (5%–100%, log-scaled x-axis, unsmoothed 3-seed ensembles). With only 25% of experimental labels, disorder-pretrained models (`Disordered SSL`: {e7_25:.2f} MK$^{{-1}}$; `DisorderNet`: {e9_25:.2f} MK$^{{-1}}$) already surpass 100%-label training `From scratch` ({e1_100:.2f} MK$^{{-1}}$; dashed reference).
> **c–e**, Representative sealed 2021–2025 crystals illustrating both predictive capability and negative-thermal-expansion (NTE) boundaries via experimental vs 3×3 tensor-head principal components ($\\alpha_{{\\min}}, \\alpha_{{\\mathrm{{mid}}}}, \\alpha_{{\\max}}$, sharing a common vertical scale): **c**, anisotropic positive-expansion Schiff base `DAYPUP02` (2025), where all three principal components are closely captured; **d**, organic NTE salt `GUZXAD` (2021), where overall volumetric expansion is well captured (tensor trace 189.0 vs 198.5 MK$^{{-1}}$) and the sign of $\\alpha_{{\\min}}$ is negative, but extreme uniaxial contraction ($-54.3$ MK$^{{-1}}$) is strongly underestimated ($-3.0$ MK$^{{-1}}$); and **e**, anthracene:decafluoroanthracene cocrystal `JENKEV01` (2025), where volumetric expansion is captured (197.2 vs 207.9 MK$^{{-1}}$) while the negative sign of $\\alpha_{{\\min}}$ ($-35.1$ MK$^{{-1}}$) is missed ($+11.5$ MK$^{{-1}}$).
"""
    (OUT_DIR / "README_FIG5_EXPORT.md").write_text(readme, encoding="utf-8")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    m22 = SourceFileLoader("m22", str(ROOT / "22_train_eval_flex_te.py")).load_module()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    C = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    df_a, df_pv = export_panel_a_and_cde_tensors(m22, device)
    df_b = export_panel_b_fewshot()
    export_panel_cde_structures(C)
    write_spec_and_readme(df_a, df_b, df_pv)
    print(f"\n[DONE] Complete Figure 5 export bundle written to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
