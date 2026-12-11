#!/usr/bin/env python3
"""
Export ALL plotting data, CSD .cif files, ChemDraw .mol / B&W .svg structures,
3D o-carborane cage vector SVG/JSON, and scientific audit tables for Figure 6:
  "Fig. 6 | Screening ordered crystals for hidden conformational diversity."

Output directory: /data/disorderGNN/manuscript/fig6_export_bundle/
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from sklearn.metrics import roc_auc_score
from ccdc.io import EntryReader, CrystalWriter, MoleculeWriter
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/data/disorderGNN")
MASTER_PATH = ROOT / "manuscript/unified_master_metrics.json"
CASES_PATH = ROOT / "manuscript/figure_chemical_cases.json"
C05_PARQUET = ROOT / "phase3/phase_transition_c02/c05_csd_screen_full.parquet"
AUDIT300_CSV = ROOT / "phase3/c05_blind_verification/c05_unblinded300_csd_audit.csv"
PU_SCORED_PQ = ROOT / "phase3/phase_transition_c02/pu_pt_scored.parquet"

OUT_DIR = ROOT / "manuscript/fig6_export_bundle"
STRUCT_DIR = OUT_DIR / "panel_e_structures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
STRUCT_DIR.mkdir(parents=True, exist_ok=True)

PALETTE = {
    "DisorderNet": "#307C9C",
    "Occupancy entropy": "#83ADC3",
    "Matched random": "#A6A6A6",
    "Geometric baseline": "#B9A07D",
    "All crystals density": "#D5DCE2",
    "Confounder audit": "#C58C9E",
    "Text dark": "#222222",
}


def wilson_ci95(k: int, n: int):
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = k / n
    den = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / den
    h = z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / den
    return (max(0.0, c - h), min(1.0, c + h))


def write_bw_chemdraw_svg(mol: Chem.Mol, out_svg: Path, size=(420, 220)):
    AllChem.Compute2DCoords(mol)
    dr = rdMolDraw2D.MolDraw2DSVG(size[0], size[1])
    opts = dr.drawOptions()
    opts.bondLineWidth = 1.8
    opts.minFontSize = 14
    opts.padding = 0.08
    opts.clearBackground = True
    opts.useBWAtomPalette()
    dr.DrawMolecule(mol)
    dr.FinishDrawing()
    out_svg.write_text(dr.GetDrawingText(), encoding="utf-8")


def write_3d_cage_svg(pos3d, z3d, bonds3d, out_svg: Path):
    """Export clean low-saturation vector SVG of the 3D icosahedral B10C2 o-carborane cage."""
    pts = np.asarray(pos3d, dtype=float)
    z = np.asarray(z3d, dtype=int)
    X = pts - pts.mean(axis=0)
    rx, ry = np.deg2rad(24.0), np.deg2rad(32.0)
    Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    P = X @ (Ry @ Rx).T
    zmin, zmax = P[:, 2].min(), P[:, 2].max()
    zspan = max(zmax - zmin, 1e-6)

    fig, ax = plt.subplots(figsize=(2.4, 2.0), facecolor="white")
    bond_items = sorted([(0.5 * (P[u, 2] + P[v, 2]), u, v) for u, v in bonds3d], key=lambda t: t[0])
    for zm, u, v in bond_items:
        dep = (zm - zmin) / zspan
        ax.plot([P[u, 0], P[v, 0]], [P[u, 1], P[v, 1]],
                color="#7B8691", lw=0.95 + 0.85 * dep, alpha=0.35 + 0.55 * dep, zorder=2 + dep)
    for i in np.argsort(P[:, 2]):
        dep = (P[i, 2] - zmin) / zspan
        col = "#C58C9E" if z[i] == 5 else "#343D46"
        lbl = "B" if z[i] == 5 else "C"
        sz = 130 + 90 * dep
        ax.scatter(P[i, 0], P[i, 1], s=sz, color=col, edgecolor="white", lw=0.75,
                   alpha=0.86 + 0.14 * dep, zorder=5 + dep)
        ax.text(P[i, 0], P[i, 1], lbl, ha="center", va="center", fontsize=6.0,
                fontweight="bold", color="white", zorder=7 + dep)
    rad = max(np.max(np.abs(P[:, :2])), 1.2) * 1.28
    ax.set_xlim(-rad, rad)
    ax.set_ylim(-rad * 0.92, rad * 0.92)
    ax.set_aspect("equal")
    ax.axis("off")
    plt.rcParams["svg.fonttype"] = "none"
    fig.savefig(out_svg, format="svg", bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close(fig)


def main():
    M = json.loads(MASTER_PATH.read_text(encoding="utf-8"))
    C = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    dd = M["phase3_4_disorder_discovery_and_phase_transitions"]
    bv = dd["c05_frozen_top100_csd_verification"]
    lit = dd["c05_blind90_literature_and_neat_audit"]
    lce = dd["lce_c02_c04_tetraplastic_audit"]

    df_c05 = pd.read_parquet(
        C05_PARQUET,
        columns=["refcode", "refcode_family", "temp_K", "n_heavy", "n_rot",
                 "rot_per_heavy", "E5_loc_mean", "E5_lce", "has_disordered_sibling_in_csd"],
    )
    df300 = pd.read_csv(AUDIT300_CSV)
    N_all = len(df_c05)
    n_pos_all = int(df_c05["has_disordered_sibling_in_csd"].sum())
    base_rate = float(n_pos_all / N_all)

    # =========================================================================
    # 1. PANEL a: Exact 24,840-crystal enrichment curves (milestone + dense)
    # =========================================================================
    print("[1/5] Exporting Panel a exact C05 enrichment curves (24,840 ordered crystals)...", flush=True)
    score_specs = [
        ("E5_loc_mean", "DisorderNet"),
        ("E5_lce", "Occupancy entropy"),
        ("rot_per_heavy", "Geometric baseline"),
    ]
    pcts_mile = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]
    pcts_dense = sorted(set(pcts_mile + list(np.round(np.geomspace(0.25, 100.0, 60), 4))))

    for fname, pct_list in [("panel_a_enrichment_curve.csv", pcts_mile),
                            ("panel_a_enrichment_curve_dense.csv", pcts_dense)]:
        rows = []
        for col, mlbl in score_specs:
            srt = df_c05.sort_values(col, ascending=False)["has_disordered_sibling_in_csd"].to_numpy(float)
            for p in pct_list:
                k = max(1, int(round(N_all * p / 100.0)))
                hits = int(srt[:k].sum())
                ef = float((hits / k) / base_rate)
                rows.append({
                    "method_label": mlbl,
                    "score_column": col,
                    "top_pct": float(p),
                    "top_k": k,
                    "n_pool": N_all,
                    "n_pool_positives": n_pos_all,
                    "base_rate": round(base_rate, 6),
                    "hits_in_top_k": hits,
                    "enrichment_factor": round(ef, 5),
                })
        pd.DataFrame(rows).to_csv(OUT_DIR / fname, index=False)

    # =========================================================================
    # 2. PANEL b: Independent Verification (All 4 Tiers) + Low-Flexibility Audit
    # =========================================================================
    print("[2/5] Exporting Panel b independent verification & low-rotatable-bond stratified audit...", flush=True)
    ex = bv["strictly_excl_c05_label_hits"]
    neat = lit["full300_exact_neat_single_comp_disordered_csd"]["neat_any_dis"]
    bl90 = lit["blind90_external_literature_only"]

    tiers_meta = [
        ("indep_csd_disorder_poly", "Indep. CSD\ndisorder/poly", "Database verification",
         ex["indep_disorder_or_poly_excl_c05"], "rate",
         ex["indep_disorder_or_poly_excl_c05"]["EF_vs_MatchedRandom"],
         ex["indep_disorder_or_poly_excl_c05"]["p_vs_MatchedRandom"],
         ex["indep_disorder_or_poly_excl_c05"]["p_vs_GeomTop100"]),
        ("scaffold_fp1_disordered", "Scaffold match\ndisordered CSD", "Database verification",
         ex["same_mol_other_disordered_flag"], "rate",
         ex["same_mol_other_disordered_flag"]["EF_vs_MatchedRandom"],
         ex["same_mol_other_disordered_flag"]["p_vs_MatchedRandom"],
         ex["same_mol_other_disordered_flag"]["p_vs_GeomTop100"]),
        ("blind90_external_lit", "Blind literature\n(Prec@30)", "Stricter verification",
         bl90["cohorts"], "precision_at_30",
         2.0, bl90["p_fisher_vs_MatchedRandom"], bl90["p_fisher_vs_GeomTop30"]),
        ("exact_neat_disordered", "Neat disordered\nCSD (Prec@100)", "Stricter verification",
         neat, "precision_at_100",
         np.nan, neat["p_vs_MatchedRandom"], neat["p_vs_GeomTop100"]),
    ]
    cohort_map = [
        ("DisorderNet_Discover_Top100", "DisorderNet"),
        ("Matched_Random_100", "Matched random"),
        ("Geom_Baseline_RotPerHeavy_Top100", "Geometric baseline"),
    ]
    rows_b = []
    for t_key, t_lbl, t_grp, src, rkey, ef_r, p_r, p_g in tiers_meta:
        for ck, clbl in cohort_map:
            rec = src[ck]
            rate = float(rec[rkey]) * 100.0
            ci_lo = float(rec["wilson_ci95"][0]) * 100.0
            ci_hi = float(rec["wilson_ci95"][1]) * 100.0
            rows_b.append({
                "tier_key": t_key,
                "tier_label": t_lbl.replace("\n", " "),
                "tier_group": t_grp,
                "cohort_key": ck,
                "cohort_label": clbl,
                "hits": int(rec["hits"]),
                "n_valid": int(rec["n"]),
                "hit_rate_pct": round(rate, 2),
                "wilson_ci95_low_pct": round(ci_lo, 2),
                "wilson_ci95_high_pct": round(ci_hi, 2),
                "err_low_pct": round(max(0.0, rate - ci_lo), 2),
                "err_high_pct": round(max(0.0, ci_hi - rate), 2),
                "ef_vs_matched_random": round(float(ef_r), 3) if pd.notna(ef_r) else np.nan,
                "p_fisher_vs_matched_random": float(p_r),
                "p_fisher_vs_geom": float(p_g),
            })
    df_b = pd.DataFrame(rows_b)
    df_b.to_csv(OUT_DIR / "panel_b_independent_verification.csv", index=False)
    print(df_b[["tier_key", "cohort_label", "hits", "n_valid", "hit_rate_pct", "wilson_ci95_low_pct", "wilson_ci95_high_pct"]].to_string(index=False))

    # Stratified low-rotatable-bond audit (strictly excluding C05 screening-label reuse)
    df_ex = df300[~df300["has_disordered_sibling_in_csd"]].copy()
    rows_low = []
    for stratum_name, mask_fn in [
        ("all_excl_c05", lambda d: d["rot_per_heavy"] >= 0.0),
        ("low_flex_rot_le_0p15", lambda d: d["rot_per_heavy"] <= 0.15),
        ("strictly_rigid_rot_eq_0", lambda d: d["rot_per_heavy"] == 0.0),
    ]:
        a = df_ex[(df_ex["cohort"] == "DisorderNet_Discover_Top100") & mask_fn(df_ex)]
        b = df_ex[(df_ex["cohort"] == "Matched_Random_100") & mask_fn(df_ex)]
        ka, na = int(a["indep_disorder_or_poly_excl_c05"].sum()), len(a)
        kb, nb = int(b["indep_disorder_or_poly_excl_c05"].sum()), len(b)
        _, p_fish = fisher_exact([[ka, na - ka], [kb, nb - kb]], alternative="greater")
        ef = (ka / na) / (kb / nb) if (na > 0 and nb > 0 and kb > 0) else np.nan
        for clbl, k, n in [("DisorderNet", ka, na), ("Matched random", kb, nb)]:
            lo, hi = wilson_ci95(k, n)
            rows_low.append({
                "stratum": stratum_name,
                "cohort_label": clbl,
                "hits_indep_csd_excl_c05": k,
                "n_valid": n,
                "hit_rate_pct": round(100.0 * k / max(n, 1), 2),
                "wilson_ci95_low_pct": round(100.0 * lo, 2),
                "wilson_ci95_high_pct": round(100.0 * hi, 2),
                "ef_discover_vs_random": round(float(ef), 3) if pd.notna(ef) else np.nan,
                "p_fisher_one_sided": float(p_fish),
            })
    pd.DataFrame(rows_low).to_csv(OUT_DIR / "panel_b_low_flex_stratified_audit.csv", index=False)

    # =========================================================================
    # 3. PANEL c: Full 24,840-crystal scores + Top-100 cohorts & 5 Cases
    # =========================================================================
    print("[3/5] Exporting Panel c full 24,840 scores, Top-100 cohorts, and CCDC vs RDKit rot_per_heavy audit...", flush=True)
    disc_set = set(df300[df300["cohort"] == "DisorderNet_Discover_Top100"]["refcode"])
    geom_set = set(df300[df300["cohort"] == "Geom_Baseline_RotPerHeavy_Top100"]["refcode"])
    rand_set = set(df300[df300["cohort"] == "Matched_Random_100"]["refcode"])

    def assign_tag(rc):
        tags = []
        if rc in disc_set: tags.append("DisorderNet_Top100")
        if rc in geom_set: tags.append("Geometry_Top100")
        if rc in rand_set: tags.append("Matched_Random_100")
        return ";".join(tags) if tags else "Background"

    df_c = df_c05[["refcode", "n_heavy", "n_rot", "rot_per_heavy", "E5_loc_mean",
                   "E5_lce", "temp_K", "has_disordered_sibling_in_csd"]].copy()
    df_c["cohort_tag"] = [assign_tag(r) for r in df_c["refcode"]]
    df_c.to_csv(OUT_DIR / "panel_c_flexibility_all_24840.csv", index=False)

    rep_meta = [
        ("FEWNUT", "DisorderNet Top-100", "Nateglinide", "Drug polymorphism", "Discover #4",
         "Forms B/H/S, DSC/mechanochemical B->H transition, and 2024 50:50 disordered polymorph QIFYOX01 (retrospective CSD verification)"),
        ("XOSLUP", "DisorderNet Top-100", "Dibenzo[cde,opq]rubicene", "Rigid aromatic polymorphism", "Discover #5",
         "Fully fused rigid PAH (0 rotatable bonds) with verified dimorphism (Chem. Eur. J. 2019)"),
        ("TETBBZ02", "DisorderNet Top-100", "1,2,4,5-Tetrabromobenzene", "Thermosalient crystal", "Discover #78",
         "Rigid jumping thermosalient crystal (2007 ordered entry; disordered phase TETBBZ23 in CSD 2025, retrospective verification)"),
        ("SEGRAB", "Matched random control", "o-Carborane", "Plastic crystal", "Matched random #11",
         "Globular icosahedral B10C2 cage with DSC/ssNMR-verified ordered -> plastic rotator phase transitions (control benchmark)"),
        ("DIVKIC03", "Geometric baseline", "Hexa-t-butyldisilane", "Solid-state phase transition", "Geometry #12",
         "Reversible Ibca <-> Pbca phase transition at 179 K; CCDC is_rotatable=25/26 (incl. 18 terminal C-CH3 bonds) vs RDKit strict=1"),
    ]

    reader = EntryReader("CSD")
    rows_e = []
    for rc, grp, short_name, phenom, rank_tag, detail in rep_meta:
        r_c05 = df_c[df_c["refcode"] == rc].iloc[0]
        entry = reader.entry(rc)
        mol = entry.molecule
        n_heavy_csd = sum(1 for a in mol.atoms if a.atomic_number > 1)
        rot_ccdc = [b for b in mol.bonds if b.is_rotatable]
        rot_term = [b for b in rot_ccdc if (
            sum(1 for nb in b.atoms[0].neighbours if nb.atomic_number > 1) <= 1 or
            sum(1 for nb in b.atoms[1].neighbours if nb.atomic_number > 1) <= 1
        )]
        rdm = Chem.MolFromSmiles(mol.smiles) if mol.smiles else None
        rd_strict = int(rdMolDescriptors.CalcNumRotatableBonds(rdm)) if rdm is not None else -1
        rd_nonstrict = int(rdMolDescriptors.CalcNumRotatableBonds(rdm, strict=False)) if rdm is not None else -1

        # Export native CSD .cif
        cif_p = STRUCT_DIR / f"{rc}_csd_full.cif"
        with CrystalWriter(str(cif_p)) as cw:
            cw.write(entry.crystal)

        # Export .mol & crisp B/W ChemDraw .svg (or 3D vector cage SVG for SEGRAB)
        if rc == "SEGRAB":
            mol_p = STRUCT_DIR / f"{rc}_o_carborane.mol"
            with MoleculeWriter(str(mol_p)) as mw:
                mw.write(mol.components[0])
            cage_data = {
                "refcode": "SEGRAB",
                "formula": "C2H12B10",
                "pos3d": C["fig6_verified_mols"]["SEGRAB"]["pos3d"],
                "z3d": C["fig6_verified_mols"]["SEGRAB"]["z3d"],
                "bonds3d": C["fig6_verified_mols"]["SEGRAB"]["bonds3d"],
            }
            (STRUCT_DIR / "SEGRAB_3d_cage.json").write_text(json.dumps(cage_data, indent=2), encoding="utf-8")
            svg_p = STRUCT_DIR / f"{rc}_o_carborane_3d_cage.svg"
            write_3d_cage_svg(cage_data["pos3d"], cage_data["z3d"], cage_data["bonds3d"], svg_p)
        else:
            smi = str(mol.smiles)
            if "." in smi:
                smi = max(smi.split("."), key=len)
            m2d = Chem.MolFromSmiles(smi)
            AllChem.Compute2DCoords(m2d)
            mol_p = STRUCT_DIR / f"{rc}.mol"
            Chem.MolToMolFile(m2d, str(mol_p))
            svg_p = STRUCT_DIR / f"{rc}_chemdraw.svg"
            write_bw_chemdraw_svg(m2d, svg_p, size=(420, 210))

        rows_e.append({
            "refcode": rc,
            "gallery_group": grp,
            "cohort_rank": rank_tag,
            "short_name": short_name,
            "phenomenon_label": phenom,
            "csd_year": int(entry.publication.year) if entry.publication else -1,
            "temp_K": float(r_c05["temp_K"]),
            "formula": str(entry.formula),
            "n_heavy": int(r_c05["n_heavy"]),
            "n_rot_ccdc": int(r_c05["n_rot"]),
            "n_rot_ccdc_terminal_heavy": len(rot_term),
            "rot_per_heavy_ccdc": round(float(r_c05["rot_per_heavy"]), 5),
            "n_rot_rdkit_strict": rd_strict,
            "n_rot_rdkit_nonstrict": rd_nonstrict,
            "rot_per_heavy_rdkit_strict": round(rd_strict / max(n_heavy_csd, 1), 5) if rd_strict >= 0 else np.nan,
            "E5_loc_mean": round(float(r_c05["E5_loc_mean"]), 5),
            "E5_lce": round(float(r_c05["E5_lce"]), 5),
            "cif_file": cif_p.name,
            "mol_file": mol_p.name,
            "svg_file": svg_p.name,
            "evidence_note": detail,
        })
    df_e = pd.DataFrame(rows_e)
    df_e.to_csv(OUT_DIR / "panel_e_cases.csv", index=False)

    # Also save compact Top-100 + 5-cases table for Panel c plotting
    df_c_top = df_c[(df_c["cohort_tag"] != "Background") | (df_c["refcode"].isin(df_e["refcode"]))].copy()
    df_c_top.to_csv(OUT_DIR / "panel_c_top100_and_cases.csv", index=False)

    # =========================================================================
    # 4. PANEL d: Phase-Transition Scope Audit (Clean Non-Jargon + Confounder)
    # =========================================================================
    print("[4/5] Exporting Panel d phase-transition scope & temperature confounder audit...", flush=True)
    df_pu = pd.read_parquet(PU_SCORED_PQ)
    y_pu = df_pu["is_pt"].to_numpy(int)
    t_pu = df_pu["temp_K"].to_numpy(float)
    rng = np.random.default_rng(42)
    boot_t = []
    for _ in range(2000):
        idx = rng.integers(0, len(y_pu), len(y_pu))
        if len(np.unique(y_pu[idx])) == 2:
            boot_t.append(roc_auc_score(y_pu[idx], t_pu[idx]))
    pu_t_auc = float(roc_auc_score(y_pu, t_pu))
    pu_t_ci = [float(np.percentile(boot_t, 2.5)), float(np.percentile(boot_t, 97.5))]

    tp_c04 = lce["benchmark_3_TetraPlastiC"]["strict_C04_pre_transition_ordered"]
    tp_cf = lce["benchmark_3_TetraPlastiC"]["confounder_audits"]["E5"]
    pu_c04 = lce["benchmark_2_PUmolecules_PU_setting"]["strict_C04_pre_transition_ordered"]
    pu_full = lce["benchmark_2_PUmolecules_PU_setting"]["full_PU_78_vs_312_unlabeled"]["E5"]
    c02_m = lce["benchmark_1_C02_CSD_PT_true_negatives_and_C04_lowT"]["models"]

    rows_d = [
        {
            "row_key": "plastic_crystals_pre_tr",
            "plot_in_main": True,
            "panel_group": "Pre-transition ordered (fixed 200 K)",
            "display_label": "Plastic crystals\n(n = 40)",
            "benchmark_name": "TetraPlastiC pre-transition ordered",
            "scoring_feature": "Occupancy entropy (fixed 200 K)",
            "n_total": 40, "n_pos": 19, "n_neg_or_unlab": 21,
            "auroc": round(tp_c04["E5"]["LCE_T200"]["auroc"], 4),
            "ci95_low": round(tp_c04["E5"]["LCE_T200"]["auroc_ci95"][0], 4),
            "ci95_high": round(tp_c04["E5"]["LCE_T200"]["auroc_ci95"][1], 4),
            "note": "Primary valid scope: orientational / plastic-crystal instability",
        },
        {
            "row_key": "organic_pt_pre_tr",
            "plot_in_main": True,
            "panel_group": "Pre-transition ordered (fixed 200 K)",
            "display_label": "Organic PT (pre-T_tr)\n(n = 326)",
            "benchmark_name": "PUmolecules pre-transition ordered",
            "scoring_feature": "Occupancy entropy (fixed 200 K)",
            "n_total": 326, "n_pos": 32, "n_neg_or_unlab": 294,
            "auroc": round(pu_c04["E5"]["LCE_T200"]["auroc"], 4),
            "ci95_low": round(pu_c04["E5"]["LCE_T200"]["auroc_ci95"][0], 4),
            "ci95_high": round(pu_c04["E5"]["LCE_T200"]["auroc_ci95"][1], 4),
            "note": "Modest signal after restricting to pre-transition ordered crystals",
        },
        {
            "row_key": "general_solid_solid_pt",
            "plot_in_main": True,
            "panel_group": "Pre-transition ordered (fixed 200 K)",
            "display_label": "General solid–solid\n(n = 1,152)",
            "benchmark_name": "CSD low-T ordered solid-solid PT vs VT negatives",
            "scoring_feature": "Occupancy entropy (fixed 200 K)",
            "n_total": 1152, "n_pos": 970, "n_neg_or_unlab": 182,
            "auroc": round(c02_m["E5"]["LCE_T200_pure_struct"]["auroc"], 4),
            "ci95_low": round(c02_m["E5"]["LCE_T200_pure_struct"]["auroc_ci95"][0], 4),
            "ci95_high": round(c02_m["E5"]["LCE_T200_pure_struct"]["auroc_ci95"][1], 4),
            "note": "Near-chance: occupancy entropy is NOT a universal displacive PT predictor",
        },
        {
            "row_key": "pu_full_temp_confounder",
            "plot_in_main": True,
            "panel_group": "Temperature confounder (full PUmolecules, n = 390)",
            "display_label": "Measurement temp. alone\n(full set, n = 390)",
            "benchmark_name": "PUmolecules full uncontrolled dataset (separate cohort)",
            "scoring_feature": "Experimental measurement temperature (T_exp)",
            "n_total": 390, "n_pos": 78, "n_neg_or_unlab": 312,
            "auroc": round(pu_t_auc, 4),
            "ci95_low": round(pu_t_ci[0], 4),
            "ci95_high": round(pu_t_ci[1], 4),
            "note": "Exposes strong measurement-temperature confounding in full PUmolecules; not paired with pre-transition subsets",
        },
        # Supplementary / Table 6 reference rows (archived in CSV)
        {
            "row_key": "pu_full_lce_fixed200",
            "plot_in_main": False,
            "panel_group": "Supplementary audit",
            "display_label": "Organic PT full set (fixed 200 K)",
            "benchmark_name": "PUmolecules full dataset (n = 390)",
            "scoring_feature": "Occupancy entropy (fixed 200 K)",
            "n_total": 390, "n_pos": 78, "n_neg_or_unlab": 312,
            "auroc": round(pu_full["LCE_T200_pure_struct"]["auroc"], 4),
            "ci95_low": round(pu_full["LCE_T200_pure_struct"]["auroc_ci95"][0], 4),
            "ci95_high": round(pu_full["LCE_T200_pure_struct"]["auroc_ci95"][1], 4),
            "note": "Shows fixed 200 K input cannot fully eliminate thermal-expansion temperature cues encoded in crystal coordinates",
        },
        {
            "row_key": "plastic_crystals_4conf_resid",
            "plot_in_main": False,
            "panel_group": "Supplementary audit",
            "display_label": "Plastic crystals (4-confounder resid.)",
            "benchmark_name": "TetraPlastiC residualized (n_heavy, T, V, rho)",
            "scoring_feature": "Residualized occupancy entropy",
            "n_total": 47, "n_pos": 27, "n_neg_or_unlab": 20,
            "auroc": round(tp_cf["residualized_score"]["auroc"], 4),
            "ci95_low": round(tp_cf["residualized_score"]["auroc_ci95"][0], 4),
            "ci95_high": round(tp_cf["residualized_score"]["auroc_ci95"][1], 4),
            "note": "Confirms signal survives regressing out n_heavy, temp_K, cell_volume, density",
        },
        {
            "row_key": "plastic_crystals_nn_matched",
            "plot_in_main": False,
            "panel_group": "Supplementary audit",
            "display_label": "Plastic crystals (NN-matched)",
            "benchmark_name": "TetraPlastiC 1:1 covariate-matched",
            "scoring_feature": "Occupancy entropy",
            "n_total": 40, "n_pos": 20, "n_neg_or_unlab": 20,
            "auroc": round(tp_cf["nn_matched_cohort"]["auroc"], 4),
            "ci95_low": round(tp_cf["nn_matched_cohort"]["auroc_ci95"][0], 4),
            "ci95_high": round(tp_cf["nn_matched_cohort"]["auroc_ci95"][1], 4),
            "note": "Confirms signal survives 1:1 nearest-neighbor covariate matching",
        },
        {
            "row_key": "plastic_crystals_e9b_control",
            "plot_in_main": False,
            "panel_group": "Supplementary audit",
            "display_label": "Plastic crystals (DisorderNet-Encode E9b)",
            "benchmark_name": "TetraPlastiC pre-transition ordered",
            "scoring_feature": "E9b entropy head (fixed 200 K)",
            "n_total": 40, "n_pos": 19, "n_neg_or_unlab": 21,
            "auroc": round(tp_c04["E9b_lam0p3"]["LCE_T200"]["auroc"], 4),
            "ci95_low": round(tp_c04["E9b_lam0p3"]["LCE_T200"]["auroc_ci95"][0], 4),
            "ci95_high": round(tp_c04["E9b_lam0p3"]["LCE_T200"]["auroc_ci95"][1], 4),
            "note": "Confirms full multi-task disorder model uniquely retains plastic-crystal entropy sensitivity",
        },
        {
            "row_key": "general_solid_solid_Texp",
            "plot_in_main": False,
            "panel_group": "Supplementary audit",
            "display_label": "General solid–solid (experimental T)",
            "benchmark_name": "CSD low-T ordered solid-solid PT vs VT negatives",
            "scoring_feature": "Occupancy entropy (T_exp)",
            "n_total": 1152, "n_pos": 970, "n_neg_or_unlab": 182,
            "auroc": round(c02_m["E5"]["LCE"]["auroc"], 4),
            "ci95_low": round(c02_m["E5"]["LCE"]["auroc_ci95"][0], 4),
            "ci95_high": round(c02_m["E5"]["LCE"]["auroc_ci95"][1], 4),
            "note": "Even with experimental T, general solid-solid PT remains near chance",
        },
    ]
    df_d = pd.DataFrame(rows_d)
    df_d["err_low"] = (df_d["auroc"] - df_d["ci95_low"]).clip(lower=0.0).round(4)
    df_d["err_high"] = (df_d["ci95_high"] - df_d["auroc"]).clip(lower=0.0).round(4)
    df_d.to_csv(OUT_DIR / "panel_d_pt_scope.csv", index=False)

    # =========================================================================
    # 5. Palette JSON + README
    # =========================================================================
    print("[5/5] Writing fig6_palette_and_spec.json & README_FIG6_EXPORT.md...", flush=True)
    spec = {
        "figure_title": "Fig. 6 | Screening ordered crystals for hidden conformational diversity.",
        "canvas_mm": {"width": 210, "height": 160},
        "panel_dimensions_mm": {
            "panel_a": {"width": 105, "height": 60, "title": "Screening ordered crystals"},
            "panel_b": {"width": 105, "height": 60, "title": "Independent verification"},
            "panel_c": {"width": 105, "height": 60, "title": "Beyond molecular flexibility"},
            "panel_d": {"width": 105, "height": 60, "title": "Scope of phase-transition screening"},
            "panel_e": {"width": 210, "height": 40, "title": "Representative screened molecules"},
        },
        "font": "Arial",
        "palette": PALETTE,
        "rot_per_heavy_audit": {
            "definition": "CCDC Python API count of `bond.is_rotatable` divided by `n_heavy` (`13_build_thermal_expansion_dataset.py` L259).",
            "key_difference_vs_rdkit": "Unlike RDKit strict `CalcNumRotatableBonds` (which excludes terminal bonds such as C-CH3, C-OH, and symmetrical t-Bu methyls), CCDC `bond.is_rotatable` includes all acyclic heavy-heavy single bonds including terminal bonds. Thus hexa-t-butyldisilane (DIVKIC03, 26 heavy atoms) has CCDC n_rot = 25 (incl. 18 terminal C-CH3 bonds; rot/heavy = 0.962) vs RDKit strict = 1 (nonstrict = 7), explaining Geometry Top-100 mean = 0.893.",
            "low_flexibility_hit_rates_excl_c05": {
                "rot_le_0p15": "DisorderNet 35/83 (42.2% [32.1, 52.9]) vs Matched random 11/86 (12.8% [7.3, 21.5]), EF = 3.30x, Fisher p = 1.45e-5",
                "rot_eq_0": "DisorderNet 26/56 (46.4% [34.0, 59.3]) vs Matched random 11/57 (19.3% [11.1, 31.3]), EF = 2.41x, Fisher p = 1.89e-3",
            },
        },
    }
    (OUT_DIR / "fig6_palette_and_spec.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")

    readme = """# Figure 6 Complete Plotting, Screening, & ChemDraw Export Bundle

Directory: `/data/disorderGNN/manuscript/fig6_export_bundle/`  
Target Canvas: **210 mm × 160 mm** (`a, b`: `105 × 60 mm` each; `c, d`: `105 × 60 mm` each; `e`: `210 × 40 mm`; **Arial** font; pure white background, no gridlines; **SVG / PDF / PNG**).

## 1. Unified Low-Saturation Palette
| Role | Hex |
| :--- | :--- |
| **DisorderNet** | `#307C9C` |
| **Occupancy entropy** | `#83ADC3` |
| **Matched random / Random** | `#A6A6A6` |
| **Geometric baseline / Geometry Top-100** | `#B9A07D` |
| **All 24,840 crystals (2D density)** | `#D5DCE2` |
| **Temperature confounder audit** | `#C58C9E` |

---

## 2. Key Scientific Audits Documented in This Bundle
1. **Exact Definition of `rot_per_heavy` (Explaining `0.893` in `Geometry Top-100`)**:
   - Computed in `13_build_thermal_expansion_dataset.py` (line 259) as **CCDC `sum(b.is_rotatable) / n_heavy`**.
   - Unlike RDKit's strict `CalcNumRotatableBonds` (which excludes terminal single bonds such as `C–CH3`, `C–OH`, `C–NH2`), CCDC `bond.is_rotatable` counts **all acyclic heavy–heavy single bonds including terminal bonds**.
   - Example: `DIVKIC03` (hexa-*t*-butyldisilane, $\\mathrm{C}_{24}\\mathrm{H}_{54}\\mathrm{Si}_2$, 26 heavy atoms) has **25** CCDC rotatable bonds (1 Si–Si + 6 Si–C + **18 terminal C–CH3 bonds**, `25/26 = 0.962`) vs RDKit strict = **1** (non-strict = **7**). Both CCDC and RDKit counts are tabulated in `panel_e_cases.csv`.
2. **Low-Rotatable-Bond Verification Hit Rate (Beyond Definition-Driven X-Axis Separation)**:
   - Because `Geometry Top-100` is selected by `rot_per_heavy`, horizontal separation along x partly reflects selection criteria. What establishes genuine physical value is `DisorderNet`'s verification hit rate *within the rigid / low-flexibility regime* against `Matched random` (identical mean `rot_per_heavy = 0.061`, strictly excluding C05 screening-label reuse):
     - **`rot_per_heavy <= 0.15`**: `DisorderNet` **35/83 (`42.2%`, 95% CI `[32.1%, 52.9%]`)** vs `Matched random` **11/86 (`12.8%`, `[7.3%, 21.5%]`)**, **EF = 3.30×**, Fisher $p = 1.45 \\times 10^{-5}$.
     - **Strictly rigid (`rot_per_heavy = 0`, zero rotatable bonds under both CCDC & RDKit)**: `DisorderNet` **26/56 (`46.4%`, `[34.0%, 59.3%]`)** vs `Matched random` **11/57 (`19.3%`, `[11.1%, 31.3%]`)**, **EF = 2.41×**, Fisher $p = 1.89 \\times 10^{-3}$.
3. **Retrospective CSD Verification vs Prospective Discovery & Honest Negative Controls**:
   - **Panel a (`5.64×` / `3.10×`)**: Enrichment measures retrieval of ordered crystals possessing a *hidden disordered sibling* elsewhere in CSD (`71 / 24,840`, base rate `0.286%`), NOT prospective experimental discovery success rate.
   - **Panel b**: All 4 verification tiers are retained, explicitly displaying the non-significant external literature blind audit (`2/30 = 6.7%` vs `1/30 = 3.3%` random, `2/30 = 6.7%` geometric baseline; $p = 0.50$) alongside significant independent CSD verification (`36/97 = 37.1%` vs `12/100 = 12.0%`, $p = 3 \\times 10^{-5}$).
   - **Panel d**: `Measurement temp. alone (0.748)` comes from the full uncontrolled `PUmolecules` cohort ($n = 390$) and is visually separated from the three independent pre-transition ordered benchmarks (`Plastic crystals`, `Organic PT`, `General solid–solid`). Furthermore, evaluating `Occupancy entropy` at fixed $T = 200\\text{ K}$ on full `PUmolecules` still yields `0.665` (vs `0.550` pre-transition), confirming that fixing scalar $T$ input cannot completely remove measurement-temperature cues encoded in crystal coordinates/thermal expansion.
   - **Panel e**: `FEWNUT` (`2017 → 2024 QIFYOX01`) and `TETBBZ02` (`2007 → 2025 TETBBZ23`) are explicitly documented as **retrospective CSD verifications** (since CSD 2025.3 already contains those later entries); `SEGRAB` is explicitly grouped under **Controls (Matched random)** rather than `DisorderNet Top-100`.

---

## 3. Exported Files Inventory
- `panel_a_enrichment_curve.csv` & `panel_a_enrichment_curve_dense.csv`: Exact enrichment curves across all 24,840 ordered crystals.
- `panel_b_independent_verification.csv` & `panel_b_low_flex_stratified_audit.csv`: All 4 verification tiers (exact numerators, valid denominators, Wilson 95% CIs, Fisher $p$-values) + stratified rigid/low-flexibility hit rates.
- `panel_c_flexibility_all_24840.csv` & `panel_c_top100_and_cases.csv`: Complete 24,840-crystal coordinates `(rot_per_heavy, E5_loc_mean)` + frozen Top-100 cohorts & 5 representative cases.
- `panel_d_pt_scope.csv`: All 3 independent pre-transition benchmarks + full-`PUmolecules` temperature confounder audit + supplementary control rows.
- `panel_e_cases.csv` & `panel_e_structures/`: Native CSD `.cif`, ChemDraw `.mol`, B&W ChemDraw `.svg` (`FEWNUT`, `XOSLUP`, `TETBBZ02`, `DIVKIC03`), and 3D icosahedral cage `.cif` / `.mol` / `.json` / `.svg` (`SEGRAB`).
- `plot_fig6_standalone.py`: Standalone **210 × 160 mm Arial SVG/PDF/PNG** renderer.

---

## 4. Recommended Journal-Style Figure 6 Caption

> **Fig. 6 | Screening ordered crystals for hidden conformational diversity.**
> **a**, Zero-shot enrichment curves across 24,840 unseen ordered organic CSD crystals (log-scaled x-axis; positive label defined as possessing a hidden disordered sibling elsewhere in the CSD, base rate 71/24,840 = 0.29%). `DisorderNet` (disorder-localization score) achieves 5.64× Top-1% and 3.10× Top-5% enrichment, outperforming its `Occupancy entropy` head and a `Geometric baseline` (CCDC acyclic single-bond ratio, `rot/heavy`).
> **b**, Independent verification of frozen Top-100 cohorts (strictly excluding screening-label reuse; points and error bars denote hit rates and 95% Wilson confidence intervals), split into database verification (left: independent CSD disorder/polymorphism, `DisorderNet` 36/97 = 37.1% vs `Matched random` 12/100 = 12.0%, EF = 3.09×, Fisher $p = 3 \\times 10^{-5}$, and `Geometric baseline` 22/99 = 22.2%; scaffold-matched disordered CSD entries, 35/97 = 36.1% vs 11/100 = 11.0%, EF = 3.28×, $p = 2 \\times 10^{-5}$) and stricter verification tasks (right: blinded external-literature audit of Top-30 per cohort, 2/30 = 6.7% vs 1/30 = 3.3% random and 2/30 = 6.7% geometric baseline, $p = 0.50$, n.s.; exact neat single-component disordered CSD entries, 3/100 = 3.0% vs 0/100 random and 1/100 geometric baseline).
> **c**, Complementarity beyond molecular flexibility across all 24,840 crystals (light-grey 2D density), comparing `DisorderNet Top-100` (blue; mean CCDC `rot/heavy` = 0.061) and `Geometry Top-100` (tan; mean 0.893; CCDC `bond.is_rotatable` includes terminal acyclic heavy–heavy single bonds). Crucially, within strictly rigid molecules (`rot/heavy = 0`), `DisorderNet` achieves 46.4% (26/56) independent CSD verification vs 19.3% (11/57) for covariate-matched random controls (EF = 2.41×, $p = 1.9 \\times 10^{-3}$; `rot/heavy` $\\le 0.15$: 42.2% vs 12.8%, EF = 3.30×, $p = 1.5 \\times 10^{-5}$). Hollow markers denote the five representative crystals in **e**.
> **d**, Scope of zero-shot phase-transition screening using `Occupancy entropy` at fixed scalar input $T = 200\\text{ K}$ across three independent pre-transition ordered benchmarks (top, not paired comparisons; points and bars show AUROC and 95% bootstrap CIs): modest predictive value for plastic crystals (`TetraPlastiC`, $n = 40$, AUROC = 0.714 [0.550, 0.877]) but limited generalization to pre-transition organic phase transitions (`PUmolecules`, $n = 326$, 0.550 [0.432, 0.657]) and general solid–solid transitions (`CSD`, $n = 1{,}152$, 0.517 [0.467, 0.564]). Bottom row (separated cohort): experimental measurement temperature alone yields AUROC = 0.748 [0.677, 0.821] on the full uncontrolled `PUmolecules` dataset ($n = 390$), illustrating strong temperature confounding (fixing scalar $T$ input to 200 K does not eliminate thermal-expansion cues encoded in crystal coordinates).
> **e**, Representative screened molecules grouped into `DisorderNet Top-100` hits (`FEWNUT`, Nateglinide, drug polymorphism with retrospective CSD 2024 disordered polymorph `QIFYOX01`; `XOSLUP`, dibenzo[cde,opq]rubicene, rigid aromatic dimorphism; `TETBBZ02`, 1,2,4,5-tetrabromobenzene, thermosalient crystal with retrospective CSD 2025 disordered phase `TETBBZ23`) and `Controls` (`SEGRAB`, *o*-carborane 3D $\\mathrm{B}_{10}\\mathrm{C}_2$ plastic crystal from `Matched random`; `DIVKIC03`, hexa-*t*-butyldisilane solid-state phase transition at 179 K from `Geometric baseline`).
"""
    (OUT_DIR / "README_FIG6_EXPORT.md").write_text(readme, encoding="utf-8")
    print(f"\n[DONE] Complete Figure 6 export bundle written to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
