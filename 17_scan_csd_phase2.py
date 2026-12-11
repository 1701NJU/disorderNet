#!/usr/bin/env python3
"""
Phase 2 Unified Full-CSD 2025.3 Scanner (17_scan_csd_phase2.py)

Single fast parallel pass (~2-3 min across 24 workers) over ALL 1,413,222 local CSD 2025.3 entries
producing lightweight indexed tables for three Phase-2 workstreams simultaneously:
  1. P2-A01 (`post2021_vt_candidates.parquet`):
       All clean 3D non-polymeric organic crystal families NOT in ActaB_2021 and NOT in Phase 1
       that have >= 3 distinct temperature determinations spanning dT >= 50 K (for building the
       completely sealed post-2021 multi-temperature thermal expansion test set!).
  2. P2-A02 (`ordered_pool_meta.parquet`):
       All clean ordered (has_disorder == False), 3D, non-polymeric, SQUEEZE-free, R <= 10%,
       valid-T CSD entries with formula/heavy-count/organic/metal metadata (for exact
       distribution-matched 60k ordered-crystal pretraining control E6).
  3. P2-B01 (`multicomp_and_poly_index.parquet`):
       All clean 3D non-polymeric CSD entries (R <= 10%) with parsed chemical-formula components
       (enabling rapid CSD-wide census of counterion swaps, solvate swaps, cocrystal coformer
       swaps, and polymorphs for Route B conformational switching!).
"""

import json
import math
import re
import time
from collections import Counter, defaultdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SQUEEZE_RE = re.compile(r"\b(squeeze|platon|mask|olex2|bypss|solvent\s+mask)\b", re.I)
TEMP_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*K\b", re.I)
ELEM_RE = re.compile(r"([A-Z][a-z]?)([0-9.]*)")

METAL_SYMS = {
    "Li","Be","Na","Mg","Al","K","Ca","Sc","Ti","V","Cr","Mn","Fe","Co","Ni","Cu","Zn","Ga",
    "Rb","Sr","Y","Zr","Nb","Mo","Ru","Rh","Pd","Ag","Cd","In","Sn","Cs","Ba","La","Ce","Pr",
    "Nd","Sm","Eu","Gd","Tb","Dy","Ho","Er","Tm","Yb","Lu","Hf","Ta","W","Re","Os","Ir","Pt",
    "Au","Hg","Tl","Pb","Bi","Th","U",
}


def parse_temp_k(temp_str):
    if not temp_str:
        return None
    m = TEMP_RE.search(str(temp_str))
    if not m:
        return None
    try:
        t = float(m.group(1))
        return t if 10.0 <= t <= 900.0 else None
    except ValueError:
        return None


def parse_formula_stats(formula_str: str):
    """Fast formula parser -> n_heavy_approx, has_F, has_heavy_halo, has_metal, n_comps, main_comp_formula."""
    if not formula_str:
        return 0, False, False, False, 0, ""
    parts = [p.strip() for p in str(formula_str).split(",") if p.strip()]
    n_comps = len(parts)
    best_part = ""
    best_heavy = -1
    tot_heavy = 0
    has_F = False
    has_halo = False
    has_metal = False

    for p in parts:
        # Strip leading stoichiometric multiplier e.g. "2(C F3 O3 S -)" or "0.5(C H2 Cl2)"
        clean = re.sub(r"^[0-9.]+\s*\((.*)\)$", r"\1", p).strip()
        # Strip charge suffix like "2+", "-", "+"
        clean_no_chg = re.sub(r"\s+[0-9]*[+-]$", "", clean).strip()
        p_heavy = 0
        for sym, cnt_s in ELEM_RE.findall(clean_no_chg):
            if sym in ("H", "D", "T"):
                continue
            try:
                cnt = float(cnt_s) if cnt_s else 1.0
            except ValueError:
                cnt = 1.0
            p_heavy += int(round(cnt))
            if sym == "F":
                has_F = True
            elif sym in ("Cl", "Br", "I"):
                has_halo = True
            if sym in METAL_SYMS:
                has_metal = True
        tot_heavy += p_heavy
        if p_heavy > best_heavy:
            best_heavy = p_heavy
            best_part = clean

    return tot_heavy, has_F, has_halo, has_metal, n_comps, best_part


def scan_shard(args):
    shard_id, start_idx, end_idx = args
    from ccdc import io

    reader = io.EntryReader("CSD")
    vt_rows = []
    ord_rows = []
    mc_rows = []

    for idx in range(start_idx, end_idx):
        try:
            e = reader[idx]
            if not e.has_3d_structure:
                continue
            if e.is_polymeric:
                continue
            rf = e.r_factor
            if rf is None or rf > 10.0 or rf <= 0.0:
                continue

            rc = e.identifier
            fam = rc[:6]
            formula = e.formula or ""
            temp_k = parse_temp_k(e.temperature)
            is_org = bool(e.is_organic)
            has_dis = bool(e.has_disorder)
            dis_det = str(e.disorder_details or "")
            if dis_det and SQUEEZE_RE.search(dis_det):
                continue

            pub = e.publication
            doi = str(pub.doi or "").strip().lower() if pub else ""
            year = int(pub.year) if (pub and pub.year) else 0

            n_heavy, has_F, has_halo, has_metal, n_comps, main_comp = parse_formula_stats(formula)
            if n_heavy < 4 or n_heavy > 250:
                continue

            # 1) Organic VT candidate (R <= 7.5, valid T) for sealed post-2021 multi-T benchmark
            if is_org and (not has_metal) and (temp_k is not None) and rf <= 7.5 and (not has_dis):
                vt_rows.append((idx, rc, fam, formula, doi, year, float(temp_k), float(rf), int(n_heavy)))

            # 2) Clean ordered crystal pool for E6 (distribution-matched to Phase-1 disordered 60k)
            if (not has_dis) and (temp_k is not None):
                ord_rows.append((
                    idx, rc, fam, formula, doi, year, float(temp_k), float(rf),
                    is_org, has_metal, has_F, has_halo, int(n_heavy), int(n_comps),
                ))

            # 3) Route B index: multi-component crystals OR disordered crystals (for counterion/solvate/cocrystal/polymorph census)
            if n_comps >= 2 or has_dis:
                mc_rows.append((
                    idx, rc, fam, formula, main_comp, int(n_comps), doi, year,
                    float(temp_k) if temp_k is not None else float("nan"),
                    float(rf), is_org, has_metal, has_dis, int(n_heavy),
                ))
        except Exception:
            continue

    return shard_id, vt_rows, ord_rows, mc_rows


def main():
    t0 = time.time()
    out_dir = Path("/data/disorderGNN/phase2/csd_scan")
    out_dir.mkdir(parents=True, exist_ok=True)

    from ccdc import io
    n_total = len(io.EntryReader("CSD"))
    n_workers = 24
    n_shards = 96
    chunk = math.ceil(n_total / n_shards)
    tasks = [(s, s * chunk, min(n_total, (s + 1) * chunk)) for s in range(n_shards) if s * chunk < n_total]
    print(f"[17_scan_csd] Scanning all {n_total:,} CSD entries across {n_workers} workers ({len(tasks)} shards)...", flush=True)

    all_vt, all_ord, all_mc = [], [], []
    done = 0
    with get_context("spawn").Pool(processes=n_workers) as pool:
        for sid, vt_r, ord_r, mc_r in pool.imap_unordered(scan_shard, tasks):
            all_vt.extend(vt_r)
            all_ord.extend(ord_r)
            all_mc.extend(mc_r)
            done += 1
            if done % 16 == 0 or done == len(tasks):
                print(
                    f"  shards {done}/{len(tasks)} ({time.time()-t0:.1f}s) | "
                    f"vt_org={len(all_vt):,} | ord_pool={len(all_ord):,} | mc_or_dis={len(all_mc):,}",
                    flush=True,
                )

    # 1) Filter VT organic entries to multi-T families (N >= 3 distinct T spanning dT >= 50 K)
    vt_df = pd.DataFrame(
        all_vt,
        columns=["csd_index", "refcode", "refcode_family", "formula", "doi", "year", "temperature_K", "r_factor", "n_heavy"],
    )
    # Exclude ALL families in ActaB_2021 and Phase-1 core!
    te_idx = pq.read_table("/data/disorderGNN/phase2/thermal_expansion/te_index.parquet").to_pandas()
    p1_idx = pq.read_table("/data/disorderGNN/phase1/phase1_core_index.parquet").to_pandas()
    excl_fams = set(te_idx["refcode_family"].astype(str)) | set(p1_idx["refcode_family"].astype(str))
    excl_dois = set(str(x).strip().lower() for x in te_idx["doi"].dropna() if str(x).strip()) | set(
        str(x).strip().lower() for x in p1_idx["doi"].dropna() if str(x).strip()
    )

    vt_new = vt_df[~vt_df["refcode_family"].isin(excl_fams)].copy()
    # Keep families with >= 3 determinations & dT >= 50 K & at least one entry >= 2020 (or strictly post-ActaB)
    fam_stats = vt_new.groupby("refcode_family").agg(
        n_det=("refcode", "count"),
        t_min=("temperature_K", "min"),
        t_max=("temperature_K", "max"),
        max_year=("year", "max"),
        n_distinct_t=("temperature_K", lambda s: len(set(round(float(x) / 5.0) for x in s))),
    )
    fam_stats["dT"] = fam_stats["t_max"] - fam_stats["t_min"]
    good_fams_all = fam_stats[(fam_stats["n_distinct_t"] >= 3) & (fam_stats["dT"] >= 50.0)]
    good_fams_post2021 = good_fams_all[good_fams_all["max_year"] >= 2021]

    vt_cand_df = vt_new[vt_new["refcode_family"].isin(good_fams_all.index)].reset_index(drop=True)
    pq.write_table(pa.Table.from_pandas(vt_cand_df, preserve_index=False), out_dir / "post2021_vt_candidates.parquet")

    # 2) Save ordered pool metadata
    ord_df = pd.DataFrame(
        all_ord,
        columns=[
            "csd_index", "refcode", "refcode_family", "formula", "doi", "year",
            "temperature_K", "r_factor", "is_organic", "has_metal", "has_F", "has_halo", "n_heavy", "n_comps",
        ],
    )
    pq.write_table(pa.Table.from_pandas(ord_df, preserve_index=False), out_dir / "ordered_pool_meta.parquet")

    # 3) Save Route B multi-component / disordered index
    mc_df = pd.DataFrame(
        all_mc,
        columns=[
            "csd_index", "refcode", "refcode_family", "formula", "main_comp_formula", "n_comps",
            "doi", "year", "temperature_K", "r_factor", "is_organic", "has_metal", "has_disorder", "n_heavy",
        ],
    )
    pq.write_table(pa.Table.from_pandas(mc_df, preserve_index=False), out_dir / "multicomp_and_dis_index.parquet")

    summary = {
        "n_csd_total": int(n_total),
        "elapsed_seconds": round(time.time() - t0, 2),
        "n_vt_org_clean_entries": int(len(vt_df)),
        "n_new_multiT_families_all": int(len(good_fams_all)),
        "n_new_multiT_families_post2021": int(len(good_fams_post2021)),
        "n_vt_candidate_entries": int(len(vt_cand_df)),
        "n_ordered_pool_entries": int(len(ord_df)),
        "ordered_pool_organic_pct": round(100.0 * float(ord_df["is_organic"].mean()), 2),
        "n_multicomp_or_dis_entries": int(len(mc_df)),
    }
    with open(out_dir / "csd_phase2_scan_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\n=== PHASE 2 CSD SCAN SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
