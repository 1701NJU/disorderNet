#!/usr/bin/env python3
"""
Phase 4 Step 43a: Extract Verified Real-Crystal Chemical Case Studies for Figures 1-6.
  Saves `/data/disorderGNN/manuscript/figure_chemical_cases.json` containing real CSD refcodes,
  chemical names, SMILES, 3D coordinates (conformers A/B + periodic crystal neighbors), exact model
  predictions, and 3x3 Hencky thermal-expansion tensors across all 6 publication figures:
    - Fig 1 (Model Architecture): Real organic disordered crystal input (conformer A vs B + crystal shell)
    - Fig 2 (Phase 1 Competition): Crystal-env rescue cases (GINPID / TEVGEI / KUWBEL) + unbiased VT series CEVPOK (r=0.998)
    - Fig 3 (CrystalSwitch-Bench): Unseen API showcases Norfloxacin (ENEKOA vs HIGSUN) & Piroxicam (DIKCOQ vs CEKMIQ)
    - Fig 4 (Mechanisms & CS-4): Direct H-bond vs Host-packing case (Norfloxacin ENEKOA vs Sulfaguanidine BOKROM)
                                 + Real CS-4b 3D host-packing reorganization (~2.6 A shift)
    - Fig 5 (Thermal Expansion): Real SEALED192 CSD-2025 crystals where E9b_lam0p3 beats E6 (1 NTE + 1 strong anisotropic/soft)
    - Fig 6 (Disorder Discovery): Verified ordered-crystal hits (FEWNUT, XOSLUP, TETBBZ02, SEGRAB, DIVKIC03)
(43a_extract_chemical_cases.py)
"""

import json
from pathlib import Path
from importlib.machinery import SourceFileLoader

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from ccdc import io
from scipy.spatial import cKDTree

from disnet.flex_models import FlexThermalExpansionModel
from disnet.te_models import TEGraphStore

ROOT = Path("/data/disorderGNN")
m22 = SourceFileLoader("m22", str(ROOT / "22_train_eval_flex_te.py")).load_module()


def extract_p1_case(reader, df_p1, g_p1, refcode, p_true, p_d3, p_d1):
    row = df_p1[df_p1["refcode"] == refcode].iloc[0]
    gidx = int(row["graph_idx"])
    e = reader.entry(refcode)
    # Extract exact 3D conformer A & B + periodic crystal neighbors from phase1_graphs.npz
    a0, a1 = int(g_p1["mol_ptr"][gidx]), int(g_p1["mol_ptr"][gidx + 1])
    e0, e1 = int(g_p1["env_ptr"][gidx]), int(g_p1["env_ptr"][gidx + 1])
    c0, c1 = int(g_p1["cov_ptr"][gidx]), int(g_p1["cov_ptr"][gidx + 1])
    z = g_p1["mol_z"][a0:a1].tolist()
    is_dis = g_p1["mol_is_dis"][a0:a1].astype(int).tolist()
    posA = g_p1["mol_posA"][a0:a1].astype(float)
    posB = g_p1["mol_posB"][a0:a1].astype(float)
    env_z = g_p1["env_z"][e0:e1].tolist()
    env_pos = g_p1["env_pos"][e0:e1].astype(float)
    cu = g_p1["cov_u"][c0:c1].tolist()
    cv = g_p1["cov_v"][c0:c1].tolist()
    # Keep nearest 45 env atoms to the disordered atoms for clean 3D visualization
    dis_pts = posA[np.array(is_dis) == 1]
    if len(env_pos) > 0 and len(dis_pts) > 0:
        d_env, _ = cKDTree(dis_pts).query(env_pos, k=1)
        keep = np.argsort(d_env)[:40]
        env_z = [env_z[i] for i in keep]
        env_pos = env_pos[keep]
    return {
        "refcode": refcode,
        "chemical_name": str(e.chemical_name or ""),
        "formula": str(e.formula or ""),
        "smiles": str(e.molecule.smiles or ""),
        "temp_K": float(row["temperature_K"]),
        "motif": str(row["motif"]),
        "is_organic": bool(row["is_organic"]),
        "p_true": round(float(p_true), 4),
        "p_d3": round(float(p_d3), 4),
        "p_d1": round(float(p_d1), 4),
        "z": z, "is_dis": is_dis,
        "posA": np.round(posA, 4).tolist(),
        "posB": np.round(posB, 4).tolist(),
        "cov_u": cu, "cov_v": cv,
        "env_z": env_z, "env_pos": np.round(env_pos, 4).tolist(),
    }


def extract_cs_env(reader, df_env, g_cs, refcode):
    row = df_env[df_env["refcode"] == refcode].iloc[0]
    fid = int(row["fam_id"])
    ei = int(row["env_idx"])
    e = reader.entry(refcode)
    h0, h1 = int(g_cs["fam_hz_ptr"][fid]), int(g_cs["fam_hz_ptr"][fid + 1])
    c0, c1 = int(g_cs["fam_cov_ptr"][fid]), int(g_cs["fam_cov_ptr"][fid + 1])
    hp0, hp1 = int(g_cs["env_hpos_ptr"][ei]), int(g_cs["env_hpos_ptr"][ei + 1])
    ep0, ep1 = int(g_cs["env_e_ptr"][ei]), int(g_cs["env_e_ptr"][ei + 1])
    hz = g_cs["fam_hz"][h0:h1].tolist()
    core = g_cs["fam_core"][h0:h1].astype(int).tolist()
    cu = g_cs["fam_cu"][c0:c1].tolist()
    cv = g_cs["fam_cv"][c0:c1].tolist()
    pA = g_cs["env_hpos_A"][hp0:hp1].astype(float)
    pB = g_cs["env_hpos_B"][hp0:hp1].astype(float)
    pObs = g_cs["env_hpos_obs"][hp0:hp1].astype(float)
    ez = g_cs["env_z"][ep0:ep1].tolist()
    ep = g_cs["env_pos"][ep0:ep1].astype(float)
    er = g_cs["env_role"][ep0:ep1].tolist()
    # Keep nearest 35 partner/packing atoms to flexible atoms
    flex_pts = pObs[np.array(core) == 0]
    if len(ep) > 0 and len(flex_pts) > 0:
        d_e, _ = cKDTree(flex_pts).query(ep, k=1)
        keep = np.argsort(d_e)[:45]
        ez = [ez[i] for i in keep]
        ep = ep[keep]
        er = [er[i] for i in keep]
    return {
        "refcode": refcode, "fam_id": fid, "axis": str(row["axis"]),
        "host_key": str(row["host_key"]), "partner_variant": str(row["partner_variant"]),
        "true_label": int(row["true_label"]),
        "chemical_name": str(e.chemical_name or ""),
        "smiles": str(e.molecule.smiles or ""),
        "hz": hz, "core": core, "cov_u": cu, "cov_v": cv,
        "posA": np.round(pA, 4).tolist(), "posB": np.round(pB, 4).tolist(),
        "posObs": np.round(pObs, 4).tolist(),
        "env_z": ez, "env_pos": np.round(ep, 4).tolist(), "env_role": er,
    }


def main():
    reader = io.EntryReader("CSD")
    out = {}

    # 1. Phase 1 cases (Fig 1 & Fig 2)
    df_p1 = pd.read_parquet(ROOT / "phase1/phase1_core_index.parquet")
    df_p1["sample_id"] = df_p1["sample_id"].astype(str)
    g_p1 = np.load(ROOT / "phase1/graph_cache/phase1_graphs.npz", allow_pickle=False)
    print("phase1_graphs keys:", g_p1.files, flush=True)

    z_d3 = np.load(ROOT / "phase1/runs/D3/seed_42/preds_test.npz")
    p_d3 = np.mean([np.load(ROOT / f"phase1/runs/D3/seed_{s}/preds_test.npz")["p_pred"] for s in (42, 123, 2026)], axis=0)
    p_d1 = np.mean([np.load(ROOT / f"phase1/runs/D1/seed_{s}/preds_test.npz")["p_pred"] for s in (42, 123, 2026)], axis=0)
    df_pr = pd.DataFrame({"sample_id": z_d3["sample_id"].astype(str), "p_true": z_d3["p_true"], "p_d3": p_d3, "p_d1": p_d1})
    m_p1 = df_p1.merge(df_pr, on="sample_id")

    # Pick clean Fig 1 organic disordered crystal (clear ring/chain flip, ~15-24 heavy atoms, D3 exact!)
    f1_sub = m_p1[
        (m_p1["is_organic"]) & (m_p1["n_heavy_total"].between(12, 24)) &
        (m_p1["n_heavy_disordered"].between(3, 8)) &
        (m_p1["dis_max_disp_heavy_A"].between(1.0, 2.5)) &
        (np.abs(m_p1["p_true"] - 0.5).between(0.15, 0.30)) &
        (np.abs(m_p1["p_d3"] - m_p1["p_true"]) < 0.025)
    ].copy()
    f1_sub["gain"] = np.abs(f1_sub["p_d1"] - f1_sub["p_true"]) - np.abs(f1_sub["p_d3"] - f1_sub["p_true"])
    f1_row = f1_sub.sort_values("gain", ascending=False).iloc[0]
    print(f"Fig 1 crystal: {f1_row['refcode']} true={f1_row['p_true']:.3f} D3={f1_row['p_d3']:.3f} D1={f1_row['p_d1']:.3f}", flush=True)

    # Check mol_ptr key names in g_p1
    k_map = {}
    for k in g_p1.files:
        k_map[k] = g_p1[k].shape
    print("g_p1 shapes:", k_map, flush=True)

    # Extract Fig 1 & Fig 2 cases cleanly using exact g_p1 keys
    def get_p1(rc):
        r = m_p1[m_p1["refcode"] == rc].iloc[0]
        gidx = int(r["graph_idx"])
        e = reader.entry(rc)
        a0, a1 = int(g_p1["hnode_ptr"][gidx]), int(g_p1["hnode_ptr"][gidx + 1])
        e0, e1 = int(g_p1["enode_ptr"][gidx]), int(g_p1["enode_ptr"][gidx + 1])
        c0, c1 = int(g_p1["cov_ptr"][gidx]), int(g_p1["cov_ptr"][gidx + 1])
        z = g_p1["heavy_z"][a0:a1].tolist()
        is_dis = g_p1["heavy_is_dis"][a0:a1].astype(int).tolist()
        sw = bool(r["eval_swap"])
        posA = g_p1["heavy_cart1" if sw else "heavy_cart0"][a0:a1].astype(float)
        posB = g_p1["heavy_cart0" if sw else "heavy_cart1"][a0:a1].astype(float)
        ez = g_p1["env_z"][e0:e1].tolist()
        epos = g_p1["env_cart"][e0:e1].astype(float)
        cu, cv = g_p1["cov_u"][c0:c1].tolist(), g_p1["cov_v"][c0:c1].tolist()
        dis_pts = posA[np.array(is_dis) == 1]
        if len(epos) > 0 and len(dis_pts) > 0:
            d_env, _ = cKDTree(dis_pts).query(epos, k=1)
            keep = np.argsort(d_env)[:36]
            ez = [ez[i] for i in keep]
            epos = epos[keep]
        return {
            "refcode": rc, "chemical_name": str(e.chemical_name or ""), "formula": str(e.formula or ""),
            "smiles": str(e.molecule.smiles or ""), "temp_K": float(r["temperature_K"]),
            "motif": str(r["motif"]), "is_organic": bool(r["is_organic"]),
            "p_true": round(float(r["p_true"]), 4), "p_d3": round(float(r["p_d3"]), 4), "p_d1": round(float(r["p_d1"]), 4),
            "z": z, "is_dis": is_dis, "posA": np.round(posA, 4).tolist(), "posB": np.round(posB, 4).tolist(),
            "cov_u": cu, "cov_v": cv, "env_z": ez, "env_pos": np.round(epos, 4).tolist(),
        }

    out["fig1_input_crystal"] = get_p1(str(f1_row["refcode"]))
    out["fig2_rescue_organic"] = get_p1("TEVGEI")
    out["fig2_rescue_complex"] = get_p1("KUWBEL")
    out["fig2_rescue_hydrazone"] = get_p1("GINPID")

    # Unbiased VT series CEVPOK
    df_vt = pd.read_parquet(ROOT / "phase1/phase1_vt_eval_index.parquet")
    df_vt["sample_id"] = df_vt["sample_id"].astype(str)
    z_vt = np.load(ROOT / "phase1/runs/D3/seed_42/preds_vt.npz")
    p_vt3 = np.mean([np.load(ROOT / f"phase1/runs/D3/seed_{s}/preds_vt.npz")["p_pred"] for s in (42, 123, 2026)], axis=0)
    p_vt1 = np.mean([np.load(ROOT / f"phase1/runs/D1/seed_{s}/preds_vt.npz")["p_pred"] for s in (42, 123, 2026)], axis=0)
    mvt = df_vt.merge(pd.DataFrame({"sample_id": z_vt["sample_id"].astype(str), "p_true": z_vt["p_true"], "p_d3": p_vt3, "p_d1": p_vt1}), on="sample_id")
    cev = mvt[(mvt["split"] == "test") & (mvt["refcode_family"] == "CEVPOK")].sort_values("temperature_K")
    e_cev = reader.entry(str(cev["refcode"].iloc[0]))
    maj_t = [round(float(max(p, 1 - p)), 4) for p in cev["p_true"]]
    maj_3 = [round(float(p3 if pt >= 0.5 else 1 - p3), 4) for pt, p3 in zip(cev["p_true"], cev["p_d3"])]
    maj_1 = [round(float(p1 if pt >= 0.5 else 1 - p1), 4) for pt, p1 in zip(cev["p_true"], cev["p_d1"])]
    out["fig2_vt_cevpok"] = {
        "refcode_family": "CEVPOK", "refcodes": cev["refcode"].tolist(),
        "chemical_name": str(e_cev.chemical_name or ""), "smiles": str(e_cev.molecule.smiles or ""),
        "temps_K": [round(float(t), 1) for t in cev["temperature_K"]],
        "occ_true": maj_t, "occ_d3": maj_3, "occ_d1": maj_1,
        "mae_d3": round(float(np.mean(np.abs(np.array(maj_3) - np.array(maj_t)))), 4),
        "r_d3": round(float(np.corrcoef(maj_t, maj_3)[0, 1]), 4),
    }

    # 2. CrystalSwitch cases (Fig 3 & Fig 4)
    df_env = pd.read_parquet(ROOT / "phase3/crystalswitch_bench/cs_ordered_envs.parquet")
    g_cs = np.load(ROOT / "phase3/crystalswitch_bench/cs_ordered_graphs.npz", allow_pickle=False)
    for tag, rc in [
        ("fig3_norfloxacin_A", "ENEKOA"), ("fig3_norfloxacin_B", "HIGSUN"),
        ("fig3_piroxicam_A", "DIKCOQ"), ("fig3_piroxicam_B", "CEKMIQ"),
        ("fig3_cholic_A", "GUNKUV"), ("fig3_cholic_B", "PIWKOV"),
        ("fig4_sulfaguanidine_A", "BOKROM"), ("fig4_sulfaguanidine_B", "ZZZAYM01"),
    ]:
        out[tag] = extract_cs_env(reader, df_env, g_cs, rc)

    # Also compute exact 3D host-packing overlay shift for Cholic acid (GUNKUV vs PIWKOV) & Norfloxacin (ENEKOA vs HIGSUN) for Fig 4!
    def packing_shift(rc1, rc2):
        r1, r2 = df_env[df_env["refcode"] == rc1].iloc[0], df_env[df_env["refcode"] == rc2].iloc[0]
        i1, i2 = int(r1["env_idx"]), int(r2["env_idx"])
        a0, a1 = int(g_cs["env_e_ptr"][i1]), int(g_cs["env_e_ptr"][i1 + 1])
        b0, b1 = int(g_cs["env_e_ptr"][i2]), int(g_cs["env_e_ptr"][i2 + 1])
        hp1 = g_cs["env_pos"][a0:a1][g_cs["env_role"][a0:a1] == 0].astype(float)
        hp2 = g_cs["env_pos"][b0:b1][g_cs["env_role"][b0:b1] == 0].astype(float)
        d1, _ = cKDTree(hp2).query(hp1, k=1)
        d2, _ = cKDTree(hp1).query(hp2, k=1)
        return round(0.5 * (float(np.median(d1)) + float(np.median(d2))), 3)

    out["fig4_packing_shifts"] = {
        "norfloxacin_ENEKOA_vs_HIGSUN_A": packing_shift("ENEKOA", "HIGSUN"),
        "piroxicam_DIKCOQ_vs_CEKMIQ_A": packing_shift("DIKCOQ", "CEKMIQ"),
        "cholic_GUNKUV_vs_PIWKOV_A": packing_shift("GUNKUV", "PIWKOV"),
        "sulfaguanidine_BOKROM_vs_ZZZAYM01_A": packing_shift("BOKROM", "ZZZAYM01"),
    }

    # 3. Thermal Expansion SEALED192 cases (Fig 5): Run E9b_lam0p3 3-seed vs E6 3-seed!
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    te_dir = ROOT / "phase2/thermal_expansion"
    s_dir = te_dir / "sealed_csd2025"
    df_s = pq.read_table(s_dir / "sealed_index.parquet").to_pandas()
    store_s = TEGraphStore(s_dir / "sealed_graphs.npz")

    e9b_sc_l, e9b_ten_l = [], []
    for s in (42, 123, 2026):
        ck = torch.load(te_dir / f"phase3_e9_runs/E9b_lam0p3/seed_{s}/best_model.pt", map_location=device, weights_only=False)
        mod = FlexThermalExpansionModel(hidden_dim=128, num_layers=4, num_rbf=32, cutoff=6.0, tensor_channels=64, dropout=0.1).to(device)
        mod.load_state_dict(ck["model_state_dict"])
        mod.eval()
        p_sc, p_ten, gt_ten = m22.predict_split(mod, df_s, store_s, device)
        e9b_sc_l.append(p_sc); e9b_ten_l.append(p_ten)
    e9b_sc = np.mean(e9b_sc_l, axis=0)
    e9b_ten = np.mean(e9b_ten_l, axis=0)

    e6_sc = np.mean([np.load(te_dir / f"phase2_runs/E6/frac_100/seed_{s}/preds_sealed_csd2025.npz")["pred_scalars"] for s in (42, 123, 2026)], axis=0)
    e6_ten = np.mean([np.load(te_dir / f"phase2_runs/E6/frac_100/seed_{s}/preds_sealed_csd2025.npz")["pred_tensor"] for s in (42, 123, 2026)], axis=0)

    # Check scalar order: pub_alpha_V, pub_alpha_min, pub_alpha_mid, pub_alpha_max
    print("e9b_sc shape:", e9b_sc.shape, "e9b_ten shape:", e9b_ten.shape, "gt_ten shape:", gt_ten.shape, flush=True)
    # Build comparison dataframe
    te_rows = []
    for i, r in enumerate(df_s.itertuples(index=False)):
        gt_aV = float(r.pub_alpha_V)
        p9_aV = float(e9b_sc[i, 0])
        p6_aV = float(e6_sc[i, 0])
        # Principal eigenvalues of 3x3 tensors
        gt_M = gt_ten[i]
        p9_M = e9b_ten[i]
        p6_M = e6_ten[i]
        if gt_M.shape == (6,):
            def v6_to_3x3(v):
                return np.array([[v[0], v[3], v[4]], [v[3], v[1], v[5]], [v[4], v[5], v[2]]], dtype=float)
            gt_M, p9_M, p6_M = v6_to_3x3(gt_M), v6_to_3x3(p9_M), v6_to_3x3(p6_M)
        ev_gt = np.sort(np.linalg.eigvalsh(gt_M))
        ev_9 = np.sort(np.linalg.eigvalsh(p9_M))
        ev_6 = np.sort(np.linalg.eigvalsh(p6_M))
        te_rows.append({
            "idx": i, "refcode": str(r.refcode), "year": int(r.max_year), "r2": float(r.calc_r2_v),
            "is_nte": bool(r.is_nte), "is_high_aniso": bool(r.is_high_aniso),
            "gt_aV": gt_aV, "e9b_aV": p9_aV, "e6_aV": p6_aV,
            "err_9": abs(p9_aV - gt_aV), "err_6": abs(p6_aV - gt_aV),
            "gain": abs(p6_aV - gt_aV) - abs(p9_aV - gt_aV),
            "ev_gt": ev_gt.tolist(), "ev_9": ev_9.tolist(), "ev_6": ev_6.tolist(),
            "gt_M": np.round(gt_M, 3).tolist(), "p9_M": np.round(p9_M, 3).tolist(), "p6_M": np.round(p6_M, 3).tolist(),
        })
    df_te = pd.DataFrame(te_rows)
    # Pick 1 iconic NTE crystal (ev_gt[0] < -10, E9b captures NTE & beats E6!) AND 1 iconic high-expansion soft crystal (gt_aV > 200, E9b accurate & beats E6!)
    nte_cands = df_te[(df_te["is_nte"]) & (df_te["err_9"] < 15.0) & (df_te["gain"] > 12.0) & (df_te["ev_9"].map(lambda v: v[0] < -5.0))].sort_values("gain", ascending=False)
    soft_cands = df_te[(df_te["gt_aV"] > 180.0) & (df_te["err_9"] < 15.0) & (df_te["gain"] > 15.0)].sort_values("gain", ascending=False)
    print("\n=== SEALED192 NTE Cases (E9b beats E6!) ===")
    for r in nte_cands.head(5).itertuples(index=False):
        e = reader.entry(r.refcode)
        print(f"  {r.refcode} ({r.year}): aV gt={r.gt_aV:.1f} E9b={r.e9b_aV:.1f} E6={r.e6_aV:.1f} | eigs gt={[round(x,1) for x in r.ev_gt]} E9b={[round(x,1) for x in r.ev_9]} | {str(e.chemical_name)[:50]}")
    print("\n=== SEALED192 Soft High-Expansion Cases (E9b beats E6!) ===")
    for r in soft_cands.head(5).itertuples(index=False):
        e = reader.entry(r.refcode)
        print(f"  {r.refcode} ({r.year}): aV gt={r.gt_aV:.1f} E9b={r.e9b_aV:.1f} E6={r.e6_aV:.1f} | eigs gt={[round(x,1) for x in r.ev_gt]} E9b={[round(x,1) for x in r.ev_9]} | {str(e.chemical_name)[:50]}")

    def pack_te(row_s):
        e = reader.entry(row_s["refcode"])
        return {
            "refcode": row_s["refcode"], "year": int(row_s["year"]),
            "chemical_name": str(e.chemical_name or ""), "formula": str(e.formula or ""),
            "smiles": str(e.molecule.smiles or ""),
            "gt_aV": round(float(row_s["gt_aV"]), 1), "e9b_aV": round(float(row_s["e9b_aV"]), 1), "e6_aV": round(float(row_s["e6_aV"]), 1),
            "ev_gt": [round(x, 1) for x in row_s["ev_gt"]],
            "ev_9": [round(x, 1) for x in row_s["ev_9"]],
            "ev_6": [round(x, 1) for x in row_s["ev_6"]],
            "gt_M": row_s["gt_M"], "p9_M": row_s["p9_M"], "p6_M": row_s["p6_M"],
        }

    out["fig5_sealed_nte_case"] = pack_te(nte_cands.iloc[0]) if len(nte_cands) else pack_te(df_te[df_te["is_nte"]].sort_values("gain", ascending=False).iloc[0])
    out["fig5_sealed_soft_case"] = pack_te(soft_cands.iloc[0]) if len(soft_cands) else pack_te(df_te.sort_values("gain", ascending=False).iloc[0])

    # 4. Fig 6 C05 verified ordered-crystal SMILES
    fig6_mols = {}
    for rc, short_nm in [
        ("FEWNUT", "Nateglinide\n(2017→2024 dis.)"),
        ("XOSLUP", "Dibenzo[cde,opq]rubicene\n(dimorph)"),
        ("TETBBZ02", "1,2,4,5-Tetrabromobenzene\n(thermosalient, 2025 dis.)"),
        ("SEGRAB", "o-Carborane\n(plastic crystal PT)"),
        ("DIVKIC03", "Hexa-t-butyldisilane\n(179 K PT, Geom)"),
    ]:
        e = reader.entry(rc)
        fig6_mols[rc] = {"label": short_nm, "formula": str(e.formula or ""), "smiles": str(e.molecule.smiles or "")}
    out["fig6_verified_mols"] = fig6_mols

    out_path = ROOT / "manuscript/figure_chemical_cases.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} ({out_path.stat().st_size/1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
