#!/usr/bin/env python3
"""
Phase 4 Step 39 (P0 Control Expansion): Expand Non-Switching Multi-Environment Control Families
to 100+ Families (450+ Environments) Across All 4 Crystal-Engineering Axes & Audit False-Reversal Rate
(39_expand_nonswitching_controls.py)

Mines strictly D3-unseen (refcode_family, doi, canonical_graph_hash zero overlap) M >= 3 ordered
host families where ALL M environments adopt the SAME conformer (max_pair_flex_rmsd < 0.45 A),
generates the lowest-MMFF94-energy realistic competing conformer B_alt strictly from CCDC 2D SMILES
across 24 CPU workers, scores all M environments with 3-seed D3, D1, Steric_minDist & Steric_VdW,
and reports:
  - Per-environment consistency & Family False-Reversal Rate (with 95% cluster-bootstrap CIs)
  - Breakdown across all 4 axes (counterion, solvate, cocrystal, metal-partner)
  - Joint Switching (n=288) vs Non-Switching (n=100+) Calibration AUROC!
"""

import json
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from ccdc import io
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score

from importlib.machinery import SourceFileLoader

RDLogger.DisableLog("rdApp.*")

m23 = SourceFileLoader("m23", "/data/disorderGNN/23_routeB_align_and_eval_switching.py").load_module()
m32 = SourceFileLoader("m32", "/data/disorderGNN/32_build_crystalswitch_bench.py").load_module()
m33 = SourceFileLoader("m33", "/data/disorderGNN/33_eval_crystalswitch_bench.py").load_module()

METAL_Z = m32.METAL_Z


def _gen_best_alt_conformer_task(task):
    """Generate the LOWEST-MMFF94-ENERGY realistic competing conformer B_alt from pure 2D SMILES."""
    key, smi, hz, cu, cv, posA_ref = task
    if not smi or len(hz) > 55 or any(int(z) in METAL_Z for z in hz):
        return (key, None)
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None or mol.GetNumHeavyAtoms() != len(hz):
            return (key, None)
        G_fam = nx.Graph()
        for i, z in enumerate(hz):
            G_fam.add_node(i, z=int(z))
        for u, v in zip(cu, cv):
            G_fam.add_edge(int(u), int(v))
        G_rd = nx.Graph()
        for i in range(mol.GetNumAtoms()):
            G_rd.add_node(i, z=int(mol.GetAtomWithIdx(i).GetAtomicNum()))
        for b in mol.GetBonds():
            G_rd.add_edge(b.GetBeginAtomIdx(), b.GetEndAtomIdx())
        if G_fam.number_of_edges() != G_rd.number_of_edges():
            return (key, None)

        nh_f = nx.weisfeiler_lehman_subgraph_hashes(G_fam, node_attr="z", iterations=3)
        nh_r = nx.weisfeiler_lehman_subgraph_hashes(G_rd, node_attr="z", iterations=3)
        for ni, hl in nh_f.items(): G_fam.nodes[ni]["col"] = hl[-1]
        for ni, hl in nh_r.items(): G_rd.nodes[ni]["col"] = hl[-1]
        if max(Counter(nx.get_node_attributes(G_fam, "col").values()).values()) > 10:
            return (key, None)

        GM = nx.algorithms.isomorphism.GraphMatcher(G_fam, G_rd, node_match=lambda a, b: a["col"] == b["col"])
        maps = []
        for mp in GM.isomorphisms_iter():
            maps.append(np.array([mp[i] for i in range(len(hz))], dtype=np.int64))
            if len(maps) >= 12:
                break
        if not maps:
            return (key, None)

        mol_h = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = 2026
        params.numThreads = 1
        params.pruneRmsThresh = 0.25
        params.maxIterations = 250
        cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=48, params=params))
        if not cids:
            return (key, None)
        energies = {}
        try:
            res_opt = AllChem.MMFFOptimizeMoleculeConfs(mol_h, numThreads=1, maxIters=150)
            for cid, (conv, en) in zip(cids, res_opt):
                energies[cid] = float(en) if np.isfinite(en) else 1e6
        except Exception:
            for cid in cids:
                energies[cid] = 0.0

        # Sort conformers by ascending MMFF94 energy so we choose the MOST physically realistic alternative!
        nh = len(hz)
        for cid in sorted(cids, key=lambda c: energies[c]):
            cf = mol_h.GetConformer(cid)
            pts_raw = np.array([[cf.GetAtomPosition(i).x, cf.GetAtomPosition(i).y, cf.GetAtomPosition(i).z] for i in range(nh)], dtype=np.float64)
            best_m = None
            for perm in maps:
                pts = pts_raw[perm]
                # Iteratively reweighted rigid core alignment
                R, t, _, _ = m23.kabsch_transform(pts, posA_ref, allow_reflection=True)
                for _ in range(3):
                    d = np.linalg.norm((pts @ R.T + t) - posA_ref, axis=-1)
                    thr = max(0.35, float(np.percentile(d, 60)))
                    cm = d <= thr
                    if int(cm.sum()) < max(6, int(0.45 * nh)):
                        cm = np.zeros(nh, dtype=bool); cm[np.argsort(d)[: max(6, int(0.55 * nh))]] = True
                    R, t, _, _ = m23.kabsch_transform(pts[cm], posA_ref[cm], allow_reflection=True)
                pts_r = pts @ R.T + t
                d = np.linalg.norm(pts_r - posA_ref, axis=-1)
                cm = d <= 0.35
                fm = ~cm
                if int(cm.sum()) >= max(6, int(0.45 * nh)) and int(fm.sum()) >= 2:
                    R2, t2, crm, _ = m23.kabsch_transform(pts[cm], posA_ref[cm], allow_reflection=True)
                    if crm <= 0.30:
                        pts_r2 = pts @ R2.T + t2
                        d2 = np.linalg.norm(pts_r2 - posA_ref, axis=-1)
                        frm = float(np.sqrt(np.mean(d2[fm] ** 2)))
                        msh = float(np.max(d2))
                        if 0.75 <= frm <= 5.0 and msh >= 1.0:
                            if best_m is None or frm < best_m[2]:
                                best_m = (pts_r2.astype(np.float32), cm.astype(np.bool_), frm, msh, crm)
            if best_m is not None:
                return (key, best_m)
        return (key, None)
    except Exception:
        return (key, None)


def main():
    t0 = time.time()
    cs_dir = Path("/data/disorderGNN/phase3/crystalswitch_bench")
    p1_df = pq.read_table("/data/disorderGNN/phase1/phase1_core_index.parquet").to_pandas()
    p1_tr = p1_df[p1_df["split"] == "train"]
    d3_train_fams = set(p1_tr["refcode_family"].astype(str))
    d3_train_dois = set(str(x).strip().lower() for x in p1_tr["doi"].dropna() if str(x).strip())
    d3_train_hashes = set(p1_tr["canonical_graph_hash"].dropna().astype(str))

    # Exclude WL hashes already in switching families
    df_sw_fam = pq.read_table(cs_dir / "cs_ordered_families.parquet").to_pandas()
    sw_wls = set(df_sw_fam[df_sw_fam["is_switching"]]["wl_hash"].astype(str))

    mc_df = pq.read_table("/data/disorderGNN/phase2/csd_scan/multicomp_and_dis_index.parquet").to_pandas()
    mc_ord = mc_df[
        (~mc_df["has_disorder"]) & (mc_df["n_comps"] >= 2) & (mc_df["r_factor"] <= 7.5)
        & (~mc_df["refcode_family"].isin(d3_train_fams))
        & (~mc_df["doi"].fillna("").str.strip().str.lower().isin(d3_train_dois))
    ].copy()

    axis_groups = {ax: defaultdict(dict) for ax in ("counterion_swap", "solvate_swap", "cocrystal_swap", "metal_partner_swap")}
    for r in mc_ord.itertuples(index=False):
        p = m32.parse_formula_v2(r.formula)
        if p is None or p["host_has_metal"]:
            continue
        hk, rc = p["host_key"], str(r.refcode)
        tk = float(r.temperature_K) if pd.notna(r.temperature_K) else 150.0
        rec = (rc, tk, p)
        if p["host_charged"] and p["ci_key"] != "NONE" and p["metal_key"] == "NONE":
            gk = (hk, p["solv_key"])
            if p["ci_key"] not in axis_groups["counterion_swap"][gk]:
                axis_groups["counterion_swap"][gk][p["ci_key"]] = rec
        if p["solv_key"] != "NONE":
            gk = (hk, p["ci_key"], p["cof_key"], p["metal_key"])
            if p["solv_key"] not in axis_groups["solvate_swap"][gk]:
                axis_groups["solvate_swap"][gk][p["solv_key"]] = rec
        if (not p["host_charged"]) and p["cof_key"] != "NONE" and p["metal_key"] == "NONE" and p["ci_key"] == "NONE":
            gk = (hk, p["solv_key"])
            if p["cof_key"] not in axis_groups["cocrystal_swap"][gk]:
                axis_groups["cocrystal_swap"][gk][p["cof_key"]] = rec
        if p["metal_key"] != "NONE":
            gk = (hk, p["solv_key"])
            if p["metal_key"] not in axis_groups["metal_partner_swap"][gk]:
                axis_groups["metal_partner_swap"][gk][p["metal_key"]] = rec

    rng = np.random.default_rng(2027)
    selected_hosts = {}
    needed_rcs = set()
    for axis in ("counterion_swap", "solvate_swap", "cocrystal_swap", "metal_partner_swap"):
        best_per_host = {}
        for gk, em in axis_groups[axis].items():
            if len(em) < 3: continue
            hk = gk[0]
            if hk not in best_per_host or len(em) > len(best_per_host[hk][1]):
                best_per_host[hk] = (gk, em)
        cands = list(best_per_host.items())
        cands.sort(key=lambda x: (-min(len(x[1][1]), 8), x[0]))
        if len(cands) > 180:
            pick = rng.choice(len(cands), size=180, replace=False)
            cands = [cands[i] for i in np.sort(pick)]
        selected_hosts[axis] = cands
        for _, (_, em) in cands:
            for _, (rc, _, _) in list(em.items())[:8]:
                needed_rcs.add(rc)

    print(f"[39_nonswitching] Extracting {len(needed_rcs):,} CSD refcodes across 24 workers...", flush=True)
    rc_list = sorted(needed_rcs)
    chunks = [(rc_list[i : i + 250], d3_train_hashes) for i in range(0, len(rc_list), 250)]
    extracted = {}
    with ProcessPoolExecutor(max_workers=24) as ex:
        for res_d in ex.map(m32._csd_extract_chunk, chunks):
            extracted.update(res_d)
    print(f"  Extracted {len(extracted):,} valid crystals ({time.time()-t0:.1f}s)", flush=True)

    # Identify strictly non-switching M>=3 families (max pairwise flex RMSD < 0.45 A across ALL envs!)
    reader = io.EntryReader("CSD")
    cand_controls = {}
    rd_tasks = []
    seen_wl = set(sw_wls)

    for axis in ("counterion_swap", "solvate_swap", "cocrystal_swap", "metal_partner_swap"):
        n_ax = 0
        for hk, (gk, em) in selected_hosts[axis]:
            if n_ax >= 45:
                break
            valid_envs = [(pv, rc, tk, pi, extracted[rc]) for pv, (rc, tk, pi) in list(em.items())[:8] if rc in extracted]
            if len(valid_envs) < 3:
                continue
            by_wl = defaultdict(list)
            for ve in valid_envs:
                by_wl[ve[4]["wl"]].append(ve)
            top_wl, grp = max(by_wl.items(), key=lambda kv: len(kv[1]))
            if len(grp) < 3 or top_wl in seen_wl:
                continue
            if any(int(z) in METAL_Z for z in grp[0][4]["z"]) or len(grp[0][4]["z"]) > 55:
                continue

            # Check ALL pairs against anchor env 0: require max_flex < 0.45 A across EVERY member!
            h_ref = grp[0][4]
            full_mask = np.ones(len(h_ref["z"]), dtype=bool)
            aligned = [(grp[0][0], grp[0][1], grp[0][2], grp[0][4], np.eye(3), np.zeros(3), 0.0)]
            max_rmsd = 0.0
            ok = True
            for pv, rc, tk, pi, hm in grp[1:]:
                al = m32.align_onto_fixed_core(h_ref, full_mask, hm)
                if al is None or al["full_rmsd"] >= 0.45:
                    ok = False
                    break
                max_rmsd = max(max_rmsd, al["full_rmsd"])
                aligned.append((pv, rc, tk, hm, al["R_ref2tgt"], al["t_ref2tgt"], al["full_rmsd"]))
            if not ok or len(aligned) < 3:
                continue

            # Grab CCDC 2D SMILES for realistic MMFF94 competing conformer B_alt
            try:
                e = reader.entry(grp[0][1])
                comps = sorted(e.molecule.components, key=lambda m: len(m.heavy_atoms), reverse=True)
                smi = next((str(cm.smiles) for cm in comps if len(cm.heavy_atoms) == len(h_ref["z"]) and cm.smiles), None)
            except Exception:
                smi = None
            if not smi:
                continue

            key = (axis, top_wl)
            seen_wl.add(top_wl)
            ei, bt = h_ref["ei"], h_ref["bt"]
            undir = ei[0] < ei[1] if ei.shape[1] else np.zeros(0, dtype=bool)
            cu = ei[0, undir].astype(np.uint16) if ei.shape[1] else np.zeros(0, dtype=np.uint16)
            cv = ei[1, undir].astype(np.uint16) if ei.shape[1] else np.zeros(0, dtype=np.uint16)
            cand_controls[key] = (hk, top_wl, h_ref, aligned, max_rmsd)
            rd_tasks.append((key, smi, h_ref["z"], cu, cv, h_ref["pos"]))
            n_ax += 1

    print(f"[39_nonswitching] Running MMFF94 competing-conformer generation for {len(rd_tasks)} non-switching hosts across 24 workers...", flush=True)
    alt_map = {}
    with ProcessPoolExecutor(max_workers=24) as ex:
        futs = [ex.submit(_gen_best_alt_conformer_task, t) for t in rd_tasks]
        for f in futs:
            try:
                k, res = f.result(timeout=12)
                if res is not None:
                    alt_map[k] = res
            except Exception:
                continue
    print(f"  Generated realistic low-energy MMFF94 B_alt for {len(alt_map)}/{len(rd_tasks)} non-switching families ({time.time()-t0:.1f}s)!", flush=True)

    # Score ALL environments of all non-switching control families with 3-seed D3, D1, Steric_minDist & Steric_VdW!
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    d3_ens = m33.load_ensemble("D3", device)
    d1_ens = m33.load_ensemble("D1", device)

    env_rows = []
    fam_rows = []
    for fid, (key, (posB_ref, core_m, frm, msh, crm)) in enumerate(alt_map.items()):
        axis, top_wl = key
        hk, _, h_ref, aligned, max_obs_rmsd = cand_controls[key]
        hz = h_ref["z"]
        ei, bt = h_ref["ei"].astype(np.int64), h_ref["bt"].astype(np.uint8)
        flex_m = ~core_m
        posA_ref = h_ref["pos"].astype(np.float64)
        posB_ref = posB_ref.astype(np.float64)

        s_d3_l, s_d1_l, s_min_l, s_vdw_l = [], [], [], []
        for pv, rc, tk, hm, R, t, f_rmsd in aligned:
            pA = posA_ref @ R.T + t
            pB = posB_ref @ R.T + t
            ez, epos = hm["env_z"], hm["env_pos"].astype(np.float64)
            if len(ez) > 0:
                ds, _ = cKDTree(np.concatenate([pA, pB], axis=0)).query(epos, k=1)
                w6 = ds <= 6.0
                ez6, ep6 = ez[w6], epos[w6]
            else:
                ez6, ep6 = ez, epos
            b3 = m23.make_d3_single_batch(hz, ei, bt, flex_m, pA, pB, ez6, ep6, tk, use_env=True)
            b1 = m23.make_d3_single_batch(hz, ei, bt, flex_m, pA, pB, np.zeros(0, dtype=np.uint8), np.zeros((0, 3), dtype=np.float64), tk, use_env=False)
            sd3 = m33.predict_d_ens(d3_ens, b3, device)
            sd1 = m33.predict_d_ens(d1_ens, b1, device)
            mdA, mdB, smin, svdw = m33.steric_metrics(hz, pA, pB, ez, epos, flex_m)
            s_d3_l.append(sd3); s_d1_l.append(sd1); s_min_l.append(smin); s_vdw_l.append(svdw)
            env_rows.append({
                "ctrl_fam_id": fid, "axis": axis, "host_key": hk, "refcode": rc,
                "partner_variant": pv, "temp_K": tk, "obs_rmsd_vs_ref": round(f_rmsd, 4),
                "s_d3": sd3, "s_d1": sd1, "s_ster_min": smin, "s_ster_vdw": svdw,
                "min_dA": mdA, "min_dB": mdB,
            })

        arr3 = np.array(s_d3_l); arrm = np.array(s_min_l); arrv = np.array(s_vdw_l)
        fam_rows.append({
            "ctrl_fam_id": fid, "axis": axis, "host_key": hk, "wl_hash": top_wl,
            "n_envs": len(aligned), "max_obs_rmsd": round(max_obs_rmsd, 4),
            "alt_flex_rmsd": round(frm, 4), "alt_max_shift": round(msh, 4),
            "d3_all_pos": bool(np.all(arr3 > 0)),
            "d3_false_reversal": bool(np.any(arr3 > 0) and np.any(arr3 < 0)),
            "d3_false_reversal_strong": bool(np.max(arr3) > 0.3 and np.min(arr3) < -0.3),
            "d3_range": float(np.max(arr3) - np.min(arr3)),
            "d3_min_s": float(np.min(arr3)),
            "ster_min_false_reversal": bool(np.any(arrm > 0) and np.any(arrm < 0)),
            "ster_vdw_false_reversal": bool(np.any(arrv > 0) and np.any(arrv < 0)),
        })

    df_cf = pd.DataFrame(fam_rows)
    df_ce = pd.DataFrame(env_rows)
    pq.write_table(pa.Table.from_pandas(df_cf, preserve_index=False), cs_dir / "cs_nonswitching_controls_fams.parquet")
    pq.write_table(pa.Table.from_pandas(df_ce, preserve_index=False), cs_dir / "cs_nonswitching_controls_envs.parquet")

    # Compute cluster-bootstrap 95% CIs + Joint Switching (288) vs Non-Switching (n_ctrl) discrimination!
    rng = np.random.default_rng(2026)
    def summ(sub_f, sub_e):
        nf = len(sub_f)
        if nf == 0: return {"n_fams": 0}
        def ci(arr):
            b = np.array([arr[rng.integers(0, nf, size=nf)].mean() for _ in range(1000)])
            return [round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)]
        fr_d3 = sub_f["d3_false_reversal"].to_numpy(float)
        fr_st = sub_f["d3_false_reversal_strong"].to_numpy(float)
        fr_min = sub_f["ster_min_false_reversal"].to_numpy(float)
        fr_vdw = sub_f["ster_vdw_false_reversal"].to_numpy(float)
        all_p = sub_f["d3_all_pos"].to_numpy(float)
        return {
            "n_fams": int(nf), "n_envs": int(len(sub_e)),
            "D3_consistent_env_acc": round(float(np.mean(sub_e["s_d3"] > 0)), 4),
            "Steric_minDist_consistent_env_acc": round(float(np.mean(sub_e["s_ster_min"] > 0)), 4),
            "Steric_VdW_consistent_env_acc": round(float(np.mean(sub_e["s_ster_vdw"] > 0)), 4),
            "D3_all_envs_correct_fam_rate": round(float(all_p.mean()), 4),
            "D3_false_reversal_rate": round(float(fr_d3.mean()), 4), "D3_false_reversal_ci95": ci(fr_d3),
            "D3_strong_false_reversal_rate_0p3": round(float(fr_st.mean()), 4), "D3_strong_false_reversal_ci95": ci(fr_st),
            "Steric_minDist_false_reversal_rate": round(float(fr_min.mean()), 4),
            "Steric_VdW_false_reversal_rate": round(float(fr_vdw.mean()), 4),
            "D3_median_S_range": round(float(sub_f["d3_range"].median()), 3),
        }

    # Joint discrimination: 288 switching families (from cs_ordered_scored) vs expanded non-switching controls!
    df_sw = pq.read_table(cs_dir / "cs_ordered_scored.parquet").to_pandas()
    df_sw = df_sw[df_sw["is_switching_fam"]]
    sw_ranges, sw_revs = [], []
    for fid, grp in df_sw.groupby("fam_id"):
        s = grp["s_d3_cs2"].to_numpy()
        sw_ranges.append(float(np.max(s) - np.min(s)))
        sw_revs.append(bool(np.any(s > 0) and np.any(s < 0)))
    y_cal = np.concatenate([np.ones(len(sw_ranges), dtype=int), np.zeros(len(df_cf), dtype=int)])
    s_rng = np.concatenate([np.array(sw_ranges), df_cf["d3_range"].to_numpy()])
    s_min_neg = np.concatenate([np.array([-grp["s_d3_cs2"].min() for _, grp in df_sw.groupby("fam_id")]), -df_cf["d3_min_s"].to_numpy()])

    rep = {
        "overall_nonswitching_controls": summ(df_cf, df_ce),
        "by_axis": {ax: summ(df_cf[df_cf["axis"] == ax], df_ce[df_ce["axis"] == ax]) for ax in ("counterion_swap", "solvate_swap", "cocrystal_swap", "metal_partner_swap")},
        "joint_switching_vs_nonswitching_calibration": {
            "n_switching_fams": len(sw_ranges),
            "n_nonswitching_fams": len(df_cf),
            "switching_true_reversal_rate_TPR": round(float(np.mean(sw_revs)), 4),
            "nonswitching_false_reversal_rate_FPR": round(float(df_cf["d3_false_reversal"].mean()), 4),
            "switching_median_S_range": round(float(np.median(sw_ranges)), 3),
            "nonswitching_median_S_range": round(float(df_cf["d3_range"].median()), 3),
            "auroc_by_D3_S_range": round(float(roc_auc_score(y_cal, s_rng)), 4),
            "auroc_by_D3_min_S": round(float(roc_auc_score(y_cal, s_min_neg)), 4),
        },
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    with open(cs_dir / "cs_nonswitching_controls_report.json", "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    print("\n=== EXPANDED NON-SWITCHING CONTROLS COMPLETE ===", flush=True)
    print(json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
