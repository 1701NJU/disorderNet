#!/usr/bin/env python3
"""
Phase 2 Route B (Ordered-Ordered Crystal Engineering Benchmark, P2-B02/B03):
Zero-Refinement-Bias Conformational Switching across Counterion, Solvate & Cocrystal Swaps
(28_routeB_ordered_switching.py)

Mines strictly D3-unseen pairs of clean ORDERED (R <= 7.5%, has_disorder == False)
multi-component CSD 2025.3 crystals where the EXACT SAME flexible host molecule adopts:
  - Ordered conformer A in crystal environment E_1 (e.g. counterion X1 / solvent S1 / coformer C1)
  - Ordered conformer B in crystal environment E_2 (e.g. counterion X2 / solvent S2 / coformer C2)
with rigid core RMSD <= 0.30 A and flexible moiety shift RMSD >= 0.75 A (max >= 1.0 A).

Why this test is 100% leak-free and refinement-bias-free:
  1. BOTH A and B come from clean ordered R <= 7.5% crystals (NO minor-conformer scatter!).
  2. The EXACT SAME candidate pair (A, B) is evaluated in E_1 (docked on E_1's core) and in
     E_2 (docked on E_2's core) with strictly ordered surrounding environment atoms (excluding
     the host molecule itself).
  3. Any isolated-molecule model (D1) yields Delta_d = d_AB(E_2) - d_AB(E_1) == 0.000 IDENTICALLY!
     Therefore, predicting Delta_d < 0 (preference shift from A -> B) AND simultaneous reversal
     (d_AB(E_1) > 0 AND d_AB(E_2) < 0) tests PURE periodic crystal-environment conformational control!
"""

import json
import math
import signal
import time
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from ccdc import io
from scipy.spatial import cKDTree

from importlib.machinery import SourceFileLoader

m13 = SourceFileLoader("m13", "/data/disorderGNN/13_build_thermal_expansion_dataset.py").load_module()
m14 = SourceFileLoader("m14", "/data/disorderGNN/14_build_te_graphs_and_e0.py").load_module()
m21 = SourceFileLoader("m21", "/data/disorderGNN/21_routeB_census_csd.py").load_module()
m23 = SourceFileLoader("m23", "/data/disorderGNN/23_routeB_align_and_eval_switching.py").load_module()
from disnet.models import build_model

CUTOFF = 6.0


def extract_ordered_host_and_env(entry):
    """Extract the largest connected heavy-atom host component + strictly external 6 A crystal env."""
    c = entry.crystal
    cl, ca = c.cell_lengths, c.cell_angles
    H0 = m13.cell_to_H(cl.a, cl.b, cl.c, ca.alpha, ca.beta, ca.gamma)
    mdata = m13.extract_molecule_and_p1(c, H0)
    if mdata is None:
        return None
    z, pos, ei, bt = mdata["mol_z"], mdata["mol_pos"].astype(np.float64), mdata["edge_index"], mdata["bond_type"]
    G_all = m23.build_nx_graph(z, ei, bt)
    comps = sorted(nx.connected_components(G_all), key=len, reverse=True)
    if not comps or len(comps[0]) < 10 or len(comps[0]) > 75:
        return None
    host_nodes = sorted(comps[0])
    old2new = {o: n for n, o in enumerate(host_nodes)}
    hz = z[host_nodes]
    hpos = pos[host_nodes]
    su, sv, sbt = [], [], []
    for k in range(ei.shape[1]):
        u, v = int(ei[0, k]), int(ei[1, k])
        if u in old2new and v in old2new:
            su.append(old2new[u]); sv.append(old2new[v]); sbt.append(int(bt[k]))
    hei = np.array([su, sv], dtype=np.int32) if su else np.zeros((2, 0), dtype=np.int32)
    hbt = np.array(sbt, dtype=np.uint8) if sbt else np.zeros((0,), dtype=np.uint8)
    Gh = m23.build_nx_graph(hz, hei, hbt)
    wl_h = nx.weisfeiler_lehman_graph_hash(Gh, node_attr="z", edge_attr="bt", iterations=3)
    nhashes = nx.weisfeiler_lehman_subgraph_hashes(Gh, node_attr="z", edge_attr="bt", iterations=3)
    for ni, hl in nhashes.items():
        Gh.nodes[ni]["wl_col"] = hl[-1]
    if max(Counter(nx.get_node_attributes(Gh, "wl_col").values()).values()) > 10:
        return None

    # External 6 A periodic crystal environment around this host (self-atoms < 0.25 A excluded!)
    ez, epos = m14.build_periodic_env(hpos.astype(np.float32), mdata["p1_z"], mdata["p1_frac"], H0, cutoff=CUTOFF)
    if len(ez) == 0:
        return None
    return {
        "z": hz, "pos": hpos, "ei": hei, "bt": hbt, "G": Gh, "wl": wl_h,
        "env_z": ez, "env_pos": epos.astype(np.float64),
    }


def find_rigid_core_switch(h1: dict, h2: dict):
    """
    Find exact graph isomorphism + iteratively reweighted rigid-core Kabsch alignment between
    ordered conformers h1 (A) and h2 (B).
    Returns dict with core mask, flexible mask, core_rmsd, flex_rmsd, max_shift, and
    transplanted conformers A_in_2, B_in_1!
    """
    if h1["wl"] != h2["wl"] or len(h1["z"]) != len(h2["z"]) or h1["G"].number_of_edges() != h2["G"].number_of_edges():
        return None

    def _to(signum, frame):
        raise TimeoutError()
    old_h = signal.signal(signal.SIGALRM, _to)
    signal.alarm(1)
    try:
        GM = nx.algorithms.isomorphism.GraphMatcher(
            h1["G"], h2["G"],
            node_match=lambda a, b: a["wl_col"] == b["wl_col"],
            edge_match=lambda a, b: a["bt"] == b["bt"],
        )
        mappings = []
        for mp in GM.isomorphisms_iter():
            mappings.append(mp)
            if len(mappings) >= 16:
                break
    except TimeoutError:
        mappings = []
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_h)
    if not mappings:
        return None

    nh = len(h1["z"])
    best = None
    for mp in mappings:
        perm = np.array([mp[i] for i in range(nh)], dtype=np.int64)
        P = h1["pos"]
        Q = h2["pos"][perm]

        # 3-step iteratively reweighted Kabsch to lock onto the rigid core!
        core = np.ones(nh, dtype=bool)
        R, t, rmsd_all, refl = m23.kabsch_transform(P, Q, allow_reflection=True)
        for _ in range(3):
            dists = np.linalg.norm((P @ R.T + t) - Q, axis=-1)
            thr = max(0.35, float(np.percentile(dists, 60)))
            new_core = dists <= thr
            if int(new_core.sum()) < max(6, int(0.45 * nh)):
                idx_s = np.argsort(dists)[: max(6, int(0.55 * nh))]
                new_core = np.zeros(nh, dtype=bool)
                new_core[idx_s] = True
            R, t, _, refl = m23.kabsch_transform(P[new_core], Q[new_core], allow_reflection=True)
            core = new_core

        P_in_2 = P @ R.T + t
        dists = np.linalg.norm(P_in_2 - Q, axis=-1)
        # Final crisp partition: rigid core (<= 0.35 A) vs flexible switched moiety (> 0.35 A)
        core_final = dists <= 0.35
        flex_final = dists > 0.35
        n_core = int(core_final.sum())
        n_flex = int(flex_final.sum())
        if n_core < max(6, int(0.45 * nh)) or n_flex < 2:
            continue
        # Re-fit Kabsch strictly on final rigid core
        R, t, core_rmsd, refl = m23.kabsch_transform(P[core_final], Q[core_final], allow_reflection=True)
        if core_rmsd > 0.30:
            continue
        P_in_2 = P @ R.T + t
        dists = np.linalg.norm(P_in_2 - Q, axis=-1)
        flex_rmsd = float(np.sqrt(np.mean(dists[flex_final] ** 2)))
        max_shift = float(np.max(dists[flex_final]))
        # Choose mapping minimizing full-molecule RMSD (eliminates artificial symmetry flips!)
        full_rmsd = float(np.sqrt(np.mean(dists ** 2)))
        if best is None or full_rmsd < best["full_rmsd"]:
            R_inv = R.T
            t_inv = -t @ R
            Q_in_1 = Q @ R_inv.T + t_inv
            best = {
                "full_rmsd": full_rmsd,
                "core_rmsd": core_rmsd,
                "flex_rmsd": flex_rmsd,
                "max_shift": max_shift,
                "n_core": n_core,
                "n_flex": n_flex,
                "flex_mask": flex_final,
                "A_in_1": P,
                "B_in_1": Q_in_1,
                "A_in_2": P_in_2,
                "B_in_2": Q,
            }

    if best is None:
        return None
    # Require genuine conformational switch (NOT rigid near-identical conformer):
    # flex_rmsd >= 0.75 A AND max_shift >= 1.0 A (and <= 6.0 A to stay in local conformational regime)
    if best["flex_rmsd"] < 0.75 or best["max_shift"] < 1.0 or best["max_shift"] > 6.5:
        return None
    return best


def main():
    t0 = time.time()
    rb_dir = Path("/data/disorderGNN/phase2/routeB")
    mc_df = pq.read_table("/data/disorderGNN/phase2/csd_scan/multicomp_and_dis_index.parquet").to_pandas()
    p1_df = pq.read_table("/data/disorderGNN/phase1/phase1_core_index.parquet").to_pandas()
    d3_fams = set(p1_df[p1_df["split"] == "train"]["refcode_family"].astype(str))
    d3_dois = set(str(x).strip().lower() for x in p1_df[p1_df["split"] == "train"]["doi"].dropna() if str(x).strip())

    # Filter strictly D3-unseen ordered multi-component crystals (R <= 7.5%, valid T)
    mc_ord = mc_df[
        (~mc_df["has_disorder"]) & (mc_df["n_comps"] >= 2) & (mc_df["r_factor"] <= 7.5)
        & (~mc_df["refcode_family"].isin(d3_fams)) & (~mc_df["doi"].isin(d3_dois))
    ].copy()

    by_host = defaultdict(list)
    for _, r in mc_ord.iterrows():
        res = m21.parse_all_components(r["formula"])
        if res is None:
            continue
        host, partners, pinfos = res
        if not (12 <= host[3] <= 65):
            continue
        by_host[host[0]].append((str(r["refcode"]), host[1], "|".join(partners), pinfos, float(r["temperature_K"]) if pd.notna(r["temperature_K"]) else 150.0, bool(r["is_organic"])))

    # Collect diverse candidate pairs across counterion_swap_pure, solvate_swap, cocrystal_swap (max 2 pairs/host!)
    rng = np.random.default_rng(2026)
    cands_by_cat = defaultdict(list)
    for hk, items in by_host.items():
        by_p = {}
        for it in items:
            if it[2] not in by_p:
                by_p[it[2]] = it
        envs = list(by_p.values())
        if len(envs) < 2 or len(envs) > 40:
            continue
        local_pairs = defaultdict(list)
        for i in range(len(envs)):
            for j in range(i + 1, len(envs)):
                a, b = envs[i], envs[j]
                cat = m21.classify_partner_change(a[1], a[3], b[3])
                if cat in ("counterion_swap_pure", "solvate_swap", "cocrystal_swap"):
                    local_pairs[cat].append((hk, a, b))
        for cat, plist in local_pairs.items():
            if len(plist) > 2:
                idxs = rng.choice(len(plist), size=2, replace=False)
                plist = [plist[k] for k in idxs]
            cands_by_cat[cat].extend(plist)

    # Sample up to 600 candidate pairs per category for fast 3D extraction & conformational switching check
    selected = []
    for cat in ("counterion_swap_pure", "solvate_swap", "cocrystal_swap"):
        pl = cands_by_cat[cat]
        if len(pl) > 600:
            idxs = rng.choice(len(pl), size=600, replace=False)
            pl = [pl[k] for k in idxs]
        selected.extend([(cat, hk, a, b) for hk, a, b in pl])
        print(f"  Candidate ordered {cat}: {len(pl)} pairs (from {len(cands_by_cat[cat])} available)", flush=True)

    # Extract 3D hosts & environments from local CSD 2025.3
    reader = io.EntryReader("CSD")
    host_cache = {}
    def get_host(rc):
        if rc not in host_cache:
            try:
                host_cache[rc] = extract_ordered_host_and_env(reader.entry(rc))
            except Exception:
                host_cache[rc] = None
        return host_cache[rc]

    switches = []
    for idx_p, (cat, hk, a, b) in enumerate(selected):
        if (idx_p + 1) % 300 == 0:
            print(f"  checked {idx_p+1}/{len(selected)} ordered pairs -> {len(switches)} true conformational switches ({time.time()-t0:.1f}s)", flush=True)
        h1 = get_host(a[0])
        if h1 is None:
            continue
        h2 = get_host(b[0])
        if h2 is None:
            continue
        sw = find_rigid_core_switch(h1, h2)
        if sw is None:
            continue
        switches.append((cat, hk, a, b, h1, h2, sw))

    print(f"[Route B Ordered] Found {len(switches)} true strictly-unseen ordered conformational switches ({time.time()-t0:.1f}s)!", flush=True)
    if not switches:
        return

    # Evaluate 3-seed D3 ensemble vs 3-seed D1 isolated control on CPU (zero GPU contention!)
    device = torch.device("cpu")
    d3_mods, d1_mods = [], []
    for s in [42, 123, 2026]:
        ck3 = torch.load(f"/data/disorderGNN/phase1/runs/D3/seed_{s}/best_model.pt", map_location=device, weights_only=False)
        m3 = build_model("D3").to(device); m3.load_state_dict(ck3["model_state_dict"]); m3.eval(); d3_mods.append(m3)
        ck1 = torch.load(f"/data/disorderGNN/phase1/runs/D1/seed_{s}/best_model.pt", map_location=device, weights_only=False)
        m1 = build_model("D1").to(device); m1.load_state_dict(ck1["model_state_dict"]); m1.eval(); d1_mods.append(m1)

    @torch.no_grad()
    def run_ens(mods, batch):
        logits = [float(m(batch).item()) for m in mods]
        p = float(np.mean([1.0 / (1.0 + math.exp(-x)) for x in logits]))
        p_cl = float(np.clip(p, 1e-5, 1.0 - 1e-5))
        return math.log(p_cl / (1.0 - p_cl)), p

    rows = []
    for cat, hk, a, b, h1, h2, sw in switches:
        # Evaluate IDENTICAL conformers (A, B) in E_1 (A realized) AND in E_2 (B realized)!
        b_E1 = m23.make_d3_single_batch(h1["z"], h1["ei"], h1["bt"], sw["flex_mask"], sw["A_in_1"], sw["B_in_1"], h1["env_z"], h1["env_pos"], a[4], use_env=True)
        b_E2 = m23.make_d3_single_batch(h1["z"], h1["ei"], h1["bt"], sw["flex_mask"], sw["A_in_2"], sw["B_in_2"], h2["env_z"], h2["env_pos"], b[4], use_env=True)
        b_E1_iso = m23.make_d3_single_batch(h1["z"], h1["ei"], h1["bt"], sw["flex_mask"], sw["A_in_1"], sw["B_in_1"], h1["env_z"], h1["env_pos"], a[4], use_env=False)
        b_E2_iso = m23.make_d3_single_batch(h1["z"], h1["ei"], h1["bt"], sw["flex_mask"], sw["A_in_2"], sw["B_in_2"], h2["env_z"], h2["env_pos"], b[4], use_env=False)

        d3_1, p3_1 = run_ens(d3_mods, b_E1)
        d3_2, p3_2 = run_ens(d3_mods, b_E2)
        d1_1, p1_1 = run_ens(d1_mods, b_E1_iso)
        d1_2, p1_2 = run_ens(d1_mods, b_E2_iso)

        # Also check steric clash proxy: min intermolecular distance of A vs B in E1 & E2!
        def min_env_d(pos_m, epos, mask):
            if len(epos) == 0: return 6.0
            d, _ = cKDTree(epos).query(pos_m[mask], k=1)
            return float(np.min(d))

        rows.append({
            "category": cat, "host_key": hk, "is_organic": a[5],
            "refcode_1": a[0], "partners_1": a[2], "T_1": a[4],
            "refcode_2": b[0], "partners_2": b[2], "T_2": b[4],
            "core_rmsd": round(sw["core_rmsd"], 4), "flex_rmsd": round(sw["flex_rmsd"], 4), "max_shift": round(sw["max_shift"], 4),
            "n_core": sw["n_core"], "n_flex": sw["n_flex"],
            "d3_E1": round(d3_1, 4), "p3_E1": round(p3_1, 4),
            "d3_E2": round(d3_2, 4), "p3_E2": round(p3_2, 4),
            "delta_d3": round(d3_2 - d3_1, 4),
            "d1_E1": round(d1_1, 4), "d1_E2": round(d1_2, 4),
            "delta_d1": round(d1_2 - d1_1, 4),
            "min_d_A_E1": round(min_env_d(sw["A_in_1"], h1["env_pos"], sw["flex_mask"]), 3),
            "min_d_B_E1": round(min_env_d(sw["B_in_1"], h1["env_pos"], sw["flex_mask"]), 3),
            "min_d_A_E2": round(min_env_d(sw["A_in_2"], h2["env_pos"], sw["flex_mask"]), 3),
            "min_d_B_E2": round(min_env_d(sw["B_in_2"], h2["env_pos"], sw["flex_mask"]), 3),
        })

    out_df = pd.DataFrame(rows)
    pq.write_table(pa.Table.from_pandas(out_df, preserve_index=False), rb_dir / "routeB_ordered_switches.parquet")

    def summarize(sub: pd.DataFrame):
        if len(sub) == 0:
            return {"n": 0}
        # 1) Correct shift direction: Delta_d = d(E2) - d(E1) < 0 (B becomes MORE favored in E2 than in E1!)
        # 2) Per-environment selection accuracy: d(E1) > 0 (A chosen in E1) and d(E2) < 0 (B chosen in E2)
        # 3) Simultaneous full preference REVERSAL: d(E1) > 0 AND d(E2) < 0!
        d3_1, d3_2 = sub["d3_E1"].to_numpy(), sub["d3_E2"].to_numpy()
        d1_1, d1_2 = sub["d1_E1"].to_numpy(), sub["d1_E2"].to_numpy()
        # Simple steric baseline: pick conformer with larger min distance to env!
        st_1 = (sub["min_d_A_E1"] > sub["min_d_B_E1"]).to_numpy()
        st_2 = (sub["min_d_B_E2"] > sub["min_d_A_E2"]).to_numpy()
        # Non-clash subset: transplanted alternative conformer is sterically plausible (min_d >= 2.2 A in BOTH envs!)
        plaus = (sub["min_d_B_E1"] >= 2.2) & (sub["min_d_A_E2"] >= 2.2)
        return {
            "n_pairs": int(len(sub)),
            "n_hosts": int(sub["host_key"].nunique()),
            "D3_correct_shift_dir_pct": round(100.0 * float(np.mean((d3_2 - d3_1) < 0.0)), 2),
            "D3_mean_delta_d": round(float(np.mean(d3_2 - d3_1)), 4),
            "D3_per_env_selection_acc_pct": round(100.0 * 0.5 * (float(np.mean(d3_1 > 0.0)) + float(np.mean(d3_2 < 0.0))), 2),
            "D3_full_reversal_both_envs_pct": round(100.0 * float(np.mean((d3_1 > 0.0) & (d3_2 < 0.0))), 2),
            "D1_per_env_selection_acc_pct": round(100.0 * 0.5 * (float(np.mean(d1_1 > 0.0)) + float(np.mean(d1_2 < 0.0))), 2),
            "D1_full_reversal_both_envs_pct": round(100.0 * float(np.mean((d1_1 > 0.0) & (d1_2 < 0.0))), 2),
            "Steric_minDist_per_env_acc_pct": round(100.0 * 0.5 * (float(np.mean(st_1)) + float(np.mean(st_2))), 2),
            "Steric_minDist_full_reversal_pct": round(100.0 * float(np.mean(st_1 & st_2)), 2),
            "non_clash_plausible_subset": {
                "n": int(plaus.sum()),
                "D3_shift_dir_pct": round(100.0 * float(np.mean((d3_2[plaus] - d3_1[plaus]) < 0.0)), 2) if plaus.any() else None,
                "D3_per_env_acc_pct": round(100.0 * 0.5 * (float(np.mean(d3_1[plaus] > 0.0)) + float(np.mean(d3_2[plaus] < 0.0))), 2) if plaus.any() else None,
                "D3_full_reversal_pct": round(100.0 * float(np.mean((d3_1[plaus] > 0.0) & (d3_2[plaus] < 0.0))), 2) if plaus.any() else None,
                "Steric_full_reversal_pct": round(100.0 * float(np.mean(st_1[plaus] & st_2[plaus])), 2) if plaus.any() else None,
            },
        }

    rep = {
        "elapsed_seconds": round(time.time() - t0, 2),
        "all_ordered_switches": summarize(out_df),
        "by_category": {c: summarize(g) for c, g in out_df.groupby("category")},
    }
    with open(rb_dir / "routeB_ordered_switches_report.json", "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    print("\n=== ROUTE B ORDERED-ORDERED ZERO-REFINEMENT-BIAS CONFORMATIONAL SWITCHING ===")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
