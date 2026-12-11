#!/usr/bin/env python3
"""
Package 6 CCDC-license-compliant, machine-readable Supplementary Data archives
plus Source Data index for Nature Communications submission.
(54_package_supplementary_data.py)

Strictly excludes raw redistributable CSD atomic coordinates while releasing full
refcode/CCDC/DOI indices, derived descriptors, splits, benchmark labels, and
model predictions so every figure and table is 100% independently reproducible.

Outputs in /data/disorderGNN/manuscript/Supplementary_Data/:
  - Supplementary_Data_1_Disorder_Dataset_Index.zip
  - Supplementary_Data_2_Occupancy_Benchmarks_and_VT.zip
  - Supplementary_Data_3_CrystalSwitch_Bench.zip
  - Supplementary_Data_4_Contacts_Packing_and_CS4.zip
  - Supplementary_Data_5_Thermal_Expansion_and_Pretraining.zip
  - Supplementary_Data_6_Crystal_Screening_and_Phase_Transitions.zip
  - README_SUPPLEMENTARY_DATA.md
"""

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/data/disorderGNN")
OUT = ROOT / "manuscript/Supplementary_Data"
OUT.mkdir(parents=True, exist_ok=True)


def add_df_to_zip(zf: zipfile.ZipFile, name: str, df: pd.DataFrame):
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    zf.writestr(name, buf.getvalue().encode("utf-8"))


def add_json_to_zip(zf: zipfile.ZipFile, name: str, obj):
    zf.writestr(name, json.dumps(obj, indent=2).encode("utf-8"))


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_sd1():
    p = OUT / "Supplementary_Data_1_Disorder_Dataset_Index.zip"
    v1 = pd.read_parquet(ROOT / "dataset_v1/v1_assemblies_index.parquet")
    core = pd.read_parquet(ROOT / "phase1/phase1_core_index.parquet")
    core_ids = set(core["sample_id"])
    keep_cols = [
        "sample_id", "refcode", "refcode_family", "assembly_id", "ccdc_number", "formula", "doi",
        "is_organic", "is_organometallic", "temperature_K", "r_factor", "spacegroup", "spacegroup_number",
        "z_value", "z_prime", "cell_volume", "n_conformers", "occ_major", "occ_minor", "occ_spread",
        "is_non_degenerate_occ", "delta_G_kcal", "n_heavy_total", "n_heavy_disordered", "n_heavy_moved",
        "dis_rmsd_heavy_A", "dis_max_disp_heavy_A", "alignment_mode", "motif",
        "is_solvent_or_counterion_only", "leakage_group_id", "split", "is_primary_dedup", "has_multi_temp_series",
    ]
    v1_out = v1[[c for c in keep_cols if c in v1.columns]].copy()
    v1_out["in_phase1_binary_core_74567"] = v1_out["sample_id"].isin(core_ids)

    core_cols = [
        "sample_id", "refcode", "refcode_family", "ccdc_number", "formula", "doi",
        "is_organic", "temperature_K", "r_factor", "occ_major", "occ_minor", "p_A", "p_B",
        "eval_swap", "n_heavy_total", "n_heavy_disordered", "dis_rmsd_heavy_A",
        "alignment_mode", "motif", "leakage_group_id", "split",
    ]
    core_out = core[[c for c in core_cols if c in core.columns]].copy()

    with zipfile.ZipFile(p, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        add_df_to_zip(zf, "v1_191474_disorder_assemblies_index.csv", v1_out)
        add_df_to_zip(zf, "phase1_74567_binary_competition_core_index.csv", core_out)
        zf.writestr(
            "README.txt",
            "Supplementary Data 1: CCDC-license-compliant metadata index for all 191,474 aligned CSD 2025.3\n"
            "disorder assemblies (126,135 crystals) and the 74,567 single-assembly binary competition core.\n"
            "No raw CSD atomic coordinates are redistributed; structures can be reconstructed from CSD 2025.3\n"
            "using refcodes/CCDC numbers and scripts 04_index_full_csd.py through 08_build_phase1_graphs.py.\n",
        )
    print(f"[Saved] {p.name} ({p.stat().st_size / 1e6:.2f} MB)", flush=True)
    return p


def build_sd2():
    p = OUT / "Supplementary_Data_2_Occupancy_Benchmarks_and_VT.zip"
    core = pd.read_parquet(ROOT / "phase1/phase1_core_index.parquet")
    te = core[core["split"] == "test"].reset_index(drop=True)
    b2_feat = pd.read_parquet(ROOT / "phase1/graph_cache/phase1_b2_features.parquet")
    b2_sub = b2_feat[["sample_id", "s0_dis_bond_mean_dev", "s1_dis_bond_mean_dev"]].copy()
    b2_sub["abs_bond_dev_diff_A"] = np.abs(b2_sub["s0_dis_bond_mean_dev"] - b2_sub["s1_dis_bond_mean_dev"])

    out_te = te[["sample_id", "refcode", "refcode_family", "ccdc_number", "formula", "doi", "is_organic",
                 "temperature_K", "motif", "alignment_mode", "n_heavy_total", "n_heavy_disordered",
                 "dis_rmsd_heavy_A", "leakage_group_id", "p_A"]].merge(b2_sub[["sample_id", "abs_bond_dev_diff_A"]], on="sample_id", how="left")
    out_te["geom_matched_lt_0p015A"] = out_te["abs_bond_dev_diff_A"] < 0.015
    out_te["bond_matched_lt_0p005A"] = out_te["abs_bond_dev_diff_A"] < 0.005

    for m in ["B0", "B1", "B2", "B3", "B4", "B5", "D1", "D2", "D3"]:
        seeds = [42] if m in ("B0", "B1") else [42, 123, 2026]
        preds = [np.load(ROOT / f"phase1/runs/{m}/seed_{s}/preds_test.npz")["p_pred"] for s in seeds]
        out_te[f"pred_{m}_ens"] = np.round(np.mean(preds, axis=0), 5)
        if m == "D3":
            for s, pr in zip(seeds, preds):
                out_te[f"pred_D3_seed{s}"] = np.round(pr, 5)

    vt = pd.read_parquet(ROOT / "phase1/phase1_vt_eval_index.parquet")
    m_te = (vt["split"] == "test").to_numpy()
    vt_out = vt[m_te][["sample_id", "refcode", "refcode_family", "ccdc_number", "formula", "doi",
                       "is_organic", "temperature_K", "motif", "p_A", "occ_major"]].copy().reset_index(drop=True)
    for m in ["D3", "D2", "D1", "B2"]:
        preds = [np.load(ROOT / f"phase1/runs/{m}/seed_{s}/preds_vt.npz")["p_pred"][m_te] for s in (42, 123, 2026)]
        vt_out[f"pred_{m}_ens"] = np.round(np.mean(preds, axis=0), 5)

    with zipfile.ZipFile(p, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        add_df_to_zip(zf, "phase1_test_7428_all_9_models_predictions.csv", out_te)
        add_df_to_zip(zf, "phase1_vt_unseen_74families_248determinations.csv", vt_out)
        for jfn in ["p0_d3_isdis_zeroshot_ablation.json", "p0_d3_no_isdis_seed42.json"]:
            jp = ROOT / "manuscript/si_controls" / jfn
            if jp.exists():
                zf.write(jp, jfn)
    print(f"[Saved] {p.name} ({p.stat().st_size / 1e6:.2f} MB)", flush=True)
    return p


def build_sd3():
    p = OUT / "Supplementary_Data_3_CrystalSwitch_Bench.zip"
    cs = ROOT / "phase3/crystalswitch_bench"
    fams = pd.read_parquet(cs / "cs_ordered_families.parquet")
    scored = pd.read_parquet(cs / "cs_ordered_scored.parquet")
    mmff = pd.read_parquet(cs / "cs3b_expanded_mmff_scored.parquet")
    ns_f = pd.read_parquet(cs / "cs_nonswitching_controls_fams.parquet")
    ns_e = pd.read_parquet(cs / "cs_nonswitching_controls_envs.parquet")
    cs3b_cases = json.loads((cs / "cs3b_expanded_and_cases_report.json").read_text())

    # Flatten all 58 showcase environments into a crystal-clear CSV
    hmap = {40: "Norfloxacinium", 58: "Brucinium", 104: "Cholic_acid", 109: "Sulfaguanidine", 148: "Meloxicam", 151: "Piroxicam"}
    sc_rows = []
    for sc in cs3b_cases["showcase_case_studies"]:
        for e in sc["environments"]:
            sc_rows.append({"fam_id": sc["fam_id"], "host_name": hmap[sc["fam_id"]], "host_formula": sc["host_key"], "axis": sc["axis"], **e})
    df_sc58 = pd.DataFrame(sc_rows)

    with zipfile.ZipFile(p, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        add_df_to_zip(zf, "cs_ordered_families_297.csv", fams)
        add_df_to_zip(zf, "cs_ordered_environments_1658_scores.csv", scored)
        add_df_to_zip(zf, "cs3b_denovo_mmff94_121families_694envs.csv", mmff)
        add_df_to_zip(zf, "cs_nonswitching_controls_102families.csv", ns_f)
        add_df_to_zip(zf, "cs_nonswitching_controls_447envs.csv", ns_e)
        add_df_to_zip(zf, "six_host_showcases_58environments.csv", df_sc58)
    print(f"[Saved] {p.name} ({p.stat().st_size / 1e6:.2f} MB)", flush=True)
    return p


def build_sd4():
    p = OUT / "Supplementary_Data_4_Contacts_Packing_and_CS4.zip"
    cs = ROOT / "phase3/crystalswitch_bench"
    f4 = ROOT / "manuscript/fig4_export_bundle"
    ab = pd.read_parquet(cs / "cs_ablation_controls.parquet")
    with zipfile.ZipFile(p, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        add_df_to_zip(zf, "contact_sensitivity_ablations_1620envs.csv", ab)
        zf.write(f4 / "panel_a_crystal_contact_sensitivity.csv", "contact_hierarchy_summary_by_axis.csv")
        zf.write(f4 / "panel_d_288families_chamfer_ecdf.csv", "packing_chamfer_288families.csv")
        zf.write(f4 / "panel_b_packing_error_sensitivity.csv", "gaussian_packing_perturbation_curve.csv")
        zf.write(f4 / "panel_b_cs4_table4_reference.csv", "sealed_cs4_fixed_host_recommendation.csv")
    print(f"[Saved] {p.name} ({p.stat().st_size / 1e6:.2f} MB)", flush=True)
    return p


def build_sd5():
    p = OUT / "Supplementary_Data_5_Thermal_Expansion_and_Pretraining.zip"
    pre = ROOT / "phase2/pretrain_data"
    te = ROOT / "phase2/thermal_expansion"
    e6 = pd.read_parquet(pre / "e6_ordered_index.parquet")
    e7 = pd.read_parquet(pre / "flex_disordered_index.parquet")
    e7_keep = [c for c in ["sample_id", "refcode", "refcode_family", "ccdc_number", "formula", "doi",
                           "is_organic", "has_metal", "has_F", "has_halo", "temperature_K", "r_factor",
                           "n_heavy_total", "n_heavy_disordered", "cell_volume", "split"] if c in e7.columns]
    te_idx = pd.read_parquet(te / "te_index.parquet")
    se_idx = pd.read_parquet(te / "sealed_csd2025/sealed_index.parquet")
    fr_idx = pd.read_parquet(te / "fresh_pre2021_holdout/fresh_index.parquet")

    # Add per-crystal E9b & E6 predictions onto sealed192 if cached!
    pred_cache = ROOT / "manuscript/si_figures/sealed192_e9b_e6_preds.npz"
    if pred_cache.exists():
        z = np.load(pred_cache)
        se_idx = se_idx.copy()
        se_idx["pred_E9b_alphaV_scalar"] = np.round(z["sc9"][:, 0], 3)
        se_idx["pred_E6_alphaV_scalar"] = np.round(z["sc6"][:, 0], 3)
        se_idx["pred_E9b_tensor_trace"] = np.round(np.trace(z["ten9"], axis1=1, axis2=2), 3)
        se_idx["pred_E6_tensor_trace"] = np.round(np.trace(z["ten6"], axis1=1, axis2=2), 3)

    with zipfile.ZipFile(p, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        add_df_to_zip(zf, "matched_pretrain_ordered_66971_index.csv", e6)
        add_df_to_zip(zf, "matched_pretrain_disordered_66971_index.csv", e7[e7_keep])
        zf.write(pre / "pretrain_distribution_match_audit.json", "pretrain_distribution_match_audit.json")
        add_df_to_zip(zf, "te_actab_6243_index.csv", te_idx)
        add_df_to_zip(zf, "te_sealed_post2021_192_index_and_preds.csv", se_idx)
        add_df_to_zip(zf, "te_pre2021_holdout_69_index.csv", fr_idx)
        zf.write(te / "phase3_e9_te_benchmark_report.json", "te_full_tensor_benchmark_report.json")
        zf.write(ROOT / "manuscript/fig5_export_bundle/panel_b_few_shot_learning.csv", "te_few_shot_learning_curves.csv")
        e7c = ROOT / "manuscript/si_controls/p0_e7_cont_budget_control.json"
        if e7c.exists():
            zf.write(e7c, "p0_e7_cont_equal_budget_control.json")
    print(f"[Saved] {p.name} ({p.stat().st_size / 1e6:.2f} MB)", flush=True)
    return p


def build_sd6():
    p = OUT / "Supplementary_Data_6_Crystal_Screening_and_Phase_Transitions.zip"
    pt_dir = ROOT / "phase3/phase_transition_c02"
    bdir = ROOT / "phase3/c05_blind_verification"
    c05 = pd.read_parquet(pt_dir / "c05_csd_screen_full.parquet")
    tp = pd.read_parquet(pt_dir / "tetraplastic_scored.parquet")
    pu = pd.read_parquet(pt_dir / "pu_pt_scored.parquet")
    c02 = pd.read_parquet(pt_dir / "c02_csd_pt_scored.parquet")

    pt_keep_tp = [c for c in ["refcode", "refcode_family", "name", "formula_pub", "is_plastic", "is_pre_transition_ordered",
                              "T_tr_K", "temp_K", "n_heavy", "n_rot", "density_calc", "E5_lce", "E5_lce_T200", "E5_loc_mean"] if c in tp.columns]
    pt_keep_pu = [c for c in ["refcode", "refcode_family", "smiles", "is_pt", "is_pre_transition_ordered",
                              "T_tr_K", "temp_K", "n_heavy", "n_rot", "density_calc", "E5_lce", "E5_lce_T200", "E5_loc_mean"] if c in pu.columns]
    pt_keep_c02 = [c for c in ["refcode", "refcode_family", "hi_refcode", "doi", "is_pt", "pt_subtype",
                               "T_low_K", "T_high_K", "temp_K", "n_heavy", "n_rot", "E5_lce", "E5_lce_T200", "E5_loc_mean"] if c in c02.columns]

    with zipfile.ZipFile(p, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        add_df_to_zip(zf, "c05_24840_ordered_organic_screening_scores.csv", c05)
        zf.write(bdir / "c05_unblinded300_csd_audit.csv", "c05_frozen_300_cohorts_csd_audit.csv")
        zf.write(bdir / "c05_unblinded300_deep_phys_audit.csv", "c05_frozen_300_cohorts_deep_audit.csv")
        zf.write(bdir / "c05_blind90_lit_unblinded.csv", "c05_blind90_external_literature_audit.csv")
        p1m = ROOT / "manuscript/si_controls/p1_matched_100pairs_table.csv"
        if p1m.exists():
            zf.write(p1m, "c05_1to1_matched_100pairs_mcnemar.csv")
        add_df_to_zip(zf, "pt_tetraplastic_51_scored.csv", tp[pt_keep_tp])
        add_df_to_zip(zf, "pt_pumolecules_390_scored.csv", pu[pt_keep_pu])
        add_df_to_zip(zf, "pt_csd_lowT_1152_scored.csv", c02[pt_keep_c02])
    print(f"[Saved] {p.name} ({p.stat().st_size / 1e6:.2f} MB)", flush=True)
    return p


def main():
    files = [build_sd1(), build_sd2(), build_sd3(), build_sd4(), build_sd5(), build_sd6()]
    lines = [
        "# Supplementary Data Inventory (CCDC-License-Compliant)",
        "",
        "All six machine-readable archives contain CSD refcodes, CCDC numbers, DOIs, derived chemical/crystallographic descriptors, split assignments, benchmark labels, and model predictions, **without redistributing raw CSD atomic coordinates**. Full 3D crystal structures can be reconstructed locally from CSD 2025.3 using the provided refcode indices and open-source pipeline scripts.",
        "",
        "| Archive | Size (MB) | SHA-256 (first 16 hex) | Contents |",
        "| :--- | :---: | :---: | :--- |",
    ]
    descs = [
        "191,474 aligned disorder assemblies & 74,567 binary competition core indices, motifs, alignment modes, and disjoint splits",
        "All 7,428 held-out test pairs (all 9 models + 3 seeds of D3 + restraint flags), 74 unseen VT families (248 dets), and is_dis ablation",
        "CrystalSwitch-Bench (288 switching + 102 non-switching families, 1,658/447 envs, 694 MMFF94 envs, and 58-crystal 6-host showcase table)",
        "Controlled contact-sensitivity ablations (1,620 envs), 288-family Kabsch Chamfer distances, packing-noise curve, and CS-4a/4b",
        "Matched 66,971 ordered vs disordered pretraining indices, ActaB (6,243) / sealed post-2021 (192) / pre-2021 (69) thermal expansion, full tensor benchmarks, few-shot curves, and E7_cont equal-budget control",
        "All 24,840 screened organic crystals, frozen 300-entry Top-100 & 1:1 matched pairs (McNemar), Blind-90 literature audit, and TetraPlastiC / PUmolecules / CSD low-T phase-transition tables",
    ]
    for fp, desc in zip(files, descs):
        lines.append(f"| `{fp.name}` | {fp.stat().st_size / 1e6:.2f} | `{sha256(fp)[:16]}` | {desc} |")
    lines.extend([
        "",
        "## Source Data Mapping for Main Figures",
        "- **Fig. 2 Source Data**: `fig2_export_bundle/` (`panel_a_conformer_selection.csv`, `panel_b_occupancy_calibration.csv`, `panel_c_occupancy_bars.csv`, `panel_d_cevpok_vt.csv`)",
        "- **Fig. 3 Source Data**: `fig3_export_bundle/` (`panel_a_conformational_selection.csv`, `panel_b_nonswitching_controls.csv`, `panel_b_threshold_tradeoff.csv`, `panel_c_norfloxacin_scores.csv`, `panel_d_piroxicam_scores.csv`)",
        "- **Fig. 4 Source Data**: `fig4_export_bundle/` (`panel_a_crystal_contact_sensitivity.csv`, `panel_b_packing_error_sensitivity.csv`, `panel_c_direct_vs_packing_bars.csv`, `panel_d_288families_chamfer_ecdf.csv`)",
        "- **Fig. 5 Source Data**: `fig5_export_bundle/` (`panel_a_transfer_learning.csv`, `panel_b_few_shot_learning.csv`, `panel_cde_principal_values.csv`, `panel_cde_polar_curves_unified.csv`)",
        "- **Fig. 6 Source Data**: `fig6_export_bundle/` (`panel_a_enrichment_curve.csv`, `panel_b_independent_verification.csv`, `panel_b_low_flex_stratified_audit.csv`, `panel_c_flexibility_all_24840.csv`, `panel_d_pt_scope.csv`, `panel_e_cases.csv`)",
    ])
    (OUT / "README_SUPPLEMENTARY_DATA.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[Saved] {OUT / 'README_SUPPLEMENTARY_DATA.md'}", flush=True)


if __name__ == "__main__":
    main()
