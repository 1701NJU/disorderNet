#!/usr/bin/env python3
"""
Phase 2 Route B Step P2-B01: CSD-Wide Census of Paired Crystal Environments
for Conformation-Selective Crystal Engineering (21_routeB_census_csd.py)

Surveys all 531,356 multi-component / disordered CSD 2025.3 entries (plus all 191,474
CSD-Disorder V1 aligned assemblies) to quantify exact candidate paired environments across:
  - P0: Counterion swap (same ionic/coordination host + different counterion)
  - P0: Solvate swap (same neutral host + different lattice solvent or unsolvated vs solvate)
  - P1: Cocrystal coformer swap (same neutral host + different organic coformer)
  - P1: Polymorphs (identical composition, different crystal packing)

Reports BOTH:
  1. Disordered-Disordered pairs (both E1 and E2 in CSD-Disorder V1 -> quantitative d_AB(E2) - d_AB(E1)!)
  2. Ordered-Ordered pairs (for conformational switching across environments with non-switched controls!)
  3. Strictly D3-unseen counts (excluding ALL Phase-1 D3 training refcode families & DOIs!)
"""

import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# Common crystallization solvents (normalized formula strings without spaces)
COMMON_SOLVENTS = {
    "H2O", "CH4O", "C2H6O", "C3H8O", "C2H3N", "CH2Cl2", "CHCl3", "CCl4",
    "C4H8O", "C4H10O", "C4H8O2", "C3H6O", "C3H7NO", "C2H6OS", "C6H6", "C7H8",
    "C8H10", "C6H14", "C5H12", "C7H16", "C6H12", "C4H9NO", "C5H5N", "C2H4Cl2",
    "C6H5Cl", "C2H4O2", "CH2O2", "C4H8O2", "C6H14O", "C2H6O2", "C3H6O2", "C5H9NO",
    "C2H3N1", "CH3NO2", "C4H10O2", "C6H15N", "C4H11N", "C2H6O1S1",
}
COMMON_COUNTERIONS = {
    "F-", "Cl-", "Br-", "I-", "BF4-", "PF6-", "ClO4-", "NO3-", "CF3O3S-",
    "C2F6NO4S2-", "C24H20B-", "C24H12F24B-", "C32H12BF24-", "SbF6-", "AsF6-",
    "HSO4-", "SO42-", "C2F3O2-", "C7H7O3S-", "CH3O3S-", "SCN-", "N3-", "CN-",
    "C6H2N3O7-", "C2H3O2-", "HCO3-", "ReO4-", "AuCl4-", "FeCl4-", "ZnCl42-",
    "CuCl42-", "PtCl62-", "PdCl42-", "I3-", "Br3-", "IO4-", "C4F9O3S-",
    "Na+", "K+", "Li+", "Cs+", "Rb+", "NH4+", "C4H12N+", "C8H20N+", "C16H36N+",
    "C24H20P+", "C18H16P+", "C36H30NP2+",
}
ELEM_RE = re.compile(r"([A-Z][a-z]?)([0-9.]*)")


def norm_comp(comp_str: str):
    """Parse a single CSD formula component -> (norm_key, is_charged, charge_sign, n_heavy)."""
    s = comp_str.strip()
    s = re.sub(r"^[0-9.]+\s*\((.*)\)$", r"\1", s).strip()
    chg_m = re.search(r"([0-9]*[+-])$", s)
    chg = chg_m.group(1) if chg_m else ""
    body = s[: chg_m.start()].strip() if chg_m else s
    n_heavy = 0
    for sym, cnt_s in ELEM_RE.findall(body):
        if sym in ("H", "D", "T"):
            continue
        try:
            n_heavy += int(round(float(cnt_s) if cnt_s else 1.0))
        except ValueError:
            n_heavy += 1
    compact = re.sub(r"\s+", "", body) + chg
    return compact, bool(chg), chg, n_heavy


def parse_all_components(formula_str: str):
    if not formula_str:
        return None
    parts = [p.strip() for p in str(formula_str).split(",") if p.strip()]
    parsed = [norm_comp(p) for p in parts]
    # Host = largest heavy-atom component (with tie-breaking on string)
    parsed.sort(key=lambda x: (-x[3], x[0]))
    host = parsed[0]
    if host[3] < 10:
        return None
    partners = tuple(sorted(p[0] for p in parsed[1:]))
    partner_infos = parsed[1:]
    return host, partners, partner_infos


def classify_partner_change(host_charged: bool, p1_infos: list, p2_infos: list):
    """Classify environment change between two crystals sharing the same host component."""
    s1 = set(p[0] for p in p1_infos)
    s2 = set(p[0] for p in p2_infos)
    if s1 == s2:
        return "polymorph"

    # Check if charged partner (counterion) differs
    ci1 = {p[0] for p in p1_infos if p[1] or p[0] in COMMON_COUNTERIONS}
    ci2 = {p[0] for p in p2_infos if p[1] or p[0] in COMMON_COUNTERIONS}
    if host_charged and ci1 != ci2 and (len(ci1) > 0 and len(ci2) > 0):
        # Pure counterion swap (ignoring optional extra solvent differences or keeping pure)
        sol1 = s1 - ci1
        sol2 = s2 - ci2
        return "counterion_swap_pure" if sol1 == sol2 else "counterion_swap_with_solv"

    # If counterions match (or neutral host), classify non-ionic partner differences
    rem1 = s1 - ci1
    rem2 = s2 - ci2
    diff = rem1.symmetric_difference(rem2)
    if not diff:
        return "other_change"

    all_solv = all(x in COMMON_SOLVENTS for x in diff)
    if all_solv:
        return "solvate_swap"

    # Check if differing neutral partners are genuine non-solvent coformers (n_heavy >= 5)
    info_map = {p[0]: p for p in (p1_infos + p2_infos)}
    has_coformer = any((x not in COMMON_SOLVENTS) and info_map[x][3] >= 5 for x in diff)
    if has_coformer and (not host_charged):
        return "cocrystal_swap"
    return "other_partner_change"


def main():
    t0 = time.time()
    out_dir = Path("/data/disorderGNN/phase2/routeB")
    out_dir.mkdir(parents=True, exist_ok=True)

    p1_df = pq.read_table("/data/disorderGNN/phase1/phase1_core_index.parquet").to_pandas()
    d3_train_fams = set(p1_df[p1_df["split"] == "train"]["refcode_family"].astype(str))
    d3_train_dois = set(str(x).strip().lower() for x in p1_df[p1_df["split"] == "train"]["doi"].dropna() if str(x).strip())

    # 1) Survey Disordered-Disordered pairs directly inside CSD-Disorder V1 (191,474 aligned assemblies!)
    v1_df = pq.read_table("/data/disorderGNN/dataset_v1/v1_assemblies_index.parquet").to_pandas()
    # Keep clean primary dedup 2-state single-assembly (or all 2-state) entries with valid T & R <= 10
    v1_clean = v1_df[
        (v1_df["n_conformers"] == 2)
        & (v1_df["is_primary_dedup"])
        & (v1_df["r_factor"].notna())
        & (v1_df["r_factor"] <= 10.0)
        & (~v1_df["is_solvent_or_counterion_only"])
    ].copy().reset_index(drop=True)

    v1_by_host = defaultdict(list)
    for idx, r in v1_clean.iterrows():
        res = parse_all_components(r["formula"])
        if res is None:
            continue
        host, partners, pinfos = res
        unseen_d3 = (str(r["refcode_family"]) not in d3_train_fams) and (str(r["doi"] or "").strip().lower() not in d3_train_dois)
        v1_by_host[host[0]].append({
            "sample_id": str(r["sample_id"]),
            "refcode": str(r["refcode"]),
            "refcode_family": str(r["refcode_family"]),
            "formula": str(r["formula"]),
            "host_key": host[0],
            "host_charged": host[1],
            "host_n_heavy": host[3],
            "partners_key": "|".join(partners),
            "pinfos": pinfos,
            "spacegroup": str(r["spacegroup"]),
            "temperature_K": float(r["temperature_K"]) if pd.notna(r["temperature_K"]) else np.nan,
            "occ_major": float(r["occ_major"]),
            "occ_minor": float(r["occ_minor"]),
            "occ_spread": float(r["occ_spread"]),
            "motif": str(r["motif"]),
            "is_organic": bool(r["is_organic"]),
            "unseen_d3": bool(unseen_d3),
        })

    dis_pair_counts = Counter()
    dis_pair_counts_unseen = Counter()
    dis_host_counts = Counter()
    dis_pair_records = []

    for hkey, items in v1_by_host.items():
        if len(items) < 2:
            continue
        # Group by distinct environment (partners_key + spacegroup) keeping best record per env
        by_env = {}
        for it in items:
            ek = (it["partners_key"], it["spacegroup"])
            if ek not in by_env or it["refcode"] < by_env[ek]["refcode"]:
                by_env[ek] = it
        envs = list(by_env.values())
        if len(envs) < 2:
            continue
        seen_cats = set()
        for i in range(len(envs)):
            for j in range(i + 1, len(envs)):
                a, b = envs[i], envs[j]
                if a["refcode_family"] == b["refcode_family"] and a["partners_key"] == b["partners_key"] and a["spacegroup"] == b["spacegroup"]:
                    continue
                cat = classify_partner_change(a["host_charged"], a["pinfos"], b["pinfos"])
                if cat == "polymorph" and a["spacegroup"] == b["spacegroup"] and a["refcode_family"] == b["refcode_family"]:
                    continue
                dis_pair_counts[cat] += 1
                seen_cats.add(cat)
                both_unseen = a["unseen_d3"] and b["unseen_d3"]
                if both_unseen:
                    dis_pair_counts_unseen[cat] += 1
                if cat in ("counterion_swap_pure", "counterion_swap_with_solv", "solvate_swap", "cocrystal_swap", "polymorph"):
                    dis_pair_records.append({
                        "category": cat,
                        "host_key": hkey,
                        "host_n_heavy": a["host_n_heavy"],
                        "is_organic": a["is_organic"],
                        "sample_id_1": a["sample_id"],
                        "refcode_1": a["refcode"],
                        "partners_1": a["partners_key"],
                        "sg_1": a["spacegroup"],
                        "occ_major_1": a["occ_major"],
                        "T_1": a["temperature_K"],
                        "sample_id_2": b["sample_id"],
                        "refcode_2": b["refcode"],
                        "partners_2": b["partners_key"],
                        "sg_2": b["spacegroup"],
                        "occ_major_2": b["occ_major"],
                        "T_2": b["temperature_K"],
                        "motif_1": a["motif"],
                        "motif_2": b["motif"],
                        "both_unseen_d3": both_unseen,
                    })
        for c in seen_cats:
            dis_host_counts[c] += 1

    # 2) Also survey Ordered-Ordered & Mixed Multi-Component CSD pairs (from 531k scan index!)
    mc_df = pq.read_table("/data/disorderGNN/phase2/csd_scan/multicomp_and_dis_index.parquet").to_pandas()
    mc_ord = mc_df[(~mc_df["has_disorder"]) & (mc_df["n_comps"] >= 2) & (mc_df["r_factor"] <= 7.5)].copy()
    ord_by_host = defaultdict(list)
    for _, r in mc_ord.iterrows():
        res = parse_all_components(r["formula"])
        if res is None:
            continue
        host, partners, pinfos = res
        unseen_d3 = (str(r["refcode_family"]) not in d3_train_fams) and (str(r["doi"] or "").strip().lower() not in d3_train_dois)
        ord_by_host[host[0]].append((
            str(r["refcode"]), str(r["refcode_family"]), host[1], host[3],
            "|".join(partners), pinfos, bool(r["is_organic"]), bool(unseen_d3),
        ))

    ord_pair_counts = Counter()
    ord_pair_counts_unseen = Counter()
    ord_host_counts = Counter()
    for hkey, items in ord_by_host.items():
        if len(items) < 2:
            continue
        by_p = {}
        for it in items:
            pk = it[4]
            if pk not in by_p:
                by_p[pk] = it
        envs = list(by_p.values())
        if len(envs) < 2 or len(envs) > 60:
            continue
        cats = set()
        for i in range(len(envs)):
            for j in range(i + 1, len(envs)):
                a, b = envs[i], envs[j]
                cat = classify_partner_change(a[2], a[5], b[5])
                if cat == "polymorph":
                    continue
                ord_pair_counts[cat] += 1
                cats.add(cat)
                if a[7] and b[7]:
                    ord_pair_counts_unseen[cat] += 1
        for c in cats:
            ord_host_counts[c] += 1

    if dis_pair_records:
        pq.write_table(
            pa.Table.from_pandas(pd.DataFrame(dis_pair_records), preserve_index=False),
            out_dir / "routeB_disordered_env_pairs_census.parquet",
        )

    summary = {
        "elapsed_seconds": round(time.time() - t0, 2),
        "disordered_v1_clean_entries": int(len(v1_clean)),
        "disordered_env_pairs_all": dict(dis_pair_counts),
        "disordered_env_pairs_both_unseen_D3": dict(dis_pair_counts_unseen),
        "disordered_unique_hosts_by_category": dict(dis_host_counts),
        "ordered_multicomp_entries_R75": int(len(mc_ord)),
        "ordered_env_pairs_all": dict(ord_pair_counts),
        "ordered_env_pairs_both_unseen_D3": dict(ord_pair_counts_unseen),
        "ordered_unique_hosts_by_category": dict(ord_host_counts),
    }
    with open(out_dir / "routeB_census_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\n=== ROUTE B (P2-B01) CSD PAIRED ENVIRONMENT CENSUS ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
