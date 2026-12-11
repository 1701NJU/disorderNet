#!/usr/bin/env python3
"""
Step 1: CSD Disorder Availability Audit (01_audit_csd.py)

Samples N_SAMPLE entries (default 10,000, SEED=42) from the local CSD database
via the CCDC Python API and classifies each entry's disorder availability:
  - no_3d
  - ordered
  - analysed_disorder
  - suppressed_disorder
  - unmodelled_disorder
  - h_only_unflagged_analysed   (entry.has_disorder=False but crystal.has_disorder=True)
  - h_only_unflagged_suppressed (entry.has_disorder=False but crystal.has_disorder=True)
  - error

Outputs:
  - csd_disorder_audit.csv
  - audit_summary.json
"""

import argparse
import csv
import json
import math
import os
import random
import re
import time
from collections import Counter
from multiprocessing import get_context
from pathlib import Path

N_SAMPLE = 10000
SEED = 42

FIELDS = [
    "refcode",
    "ccdc_number",
    "status",
    "formula",
    "temperature",
    "doi",
    "n_assemblies",
    "n_groups",
    "groups_json",
    "error",
]

SQUEEZE_RE = re.compile(r"\b(squeeze|platon|mask|olex2|bypss|solvent\s+mask)\b", re.I)


def safe_attr(fn, default=None):
    try:
        return fn()
    except Exception:
        return default


def parse_temp_kelvin(temp_str):
    if not temp_str:
        return None
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*K\b", str(temp_str), re.I)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            return None
    return None


def summarize_disorder(disorder):
    assemblies_info = []
    total_groups = 0
    for asm in disorder.assemblies:
        groups_info = []
        for grp in asm.groups:
            atoms = grp.atoms
            elem_counts = Counter(a.atomic_symbol for a in atoms)
            heavy_counts = Counter(a.atomic_symbol for a in atoms if a.atomic_symbol != "H")
            atom_occs = [
                round(float(a.occupancy), 4)
                for a in atoms
                if getattr(a, "occupancy", None) is not None
            ]
            grp_occ = safe_attr(lambda g=grp: float(g.occupancy), None)
            groups_info.append(
                {
                    "group_id": grp.id,
                    "occupancy": round(grp_occ, 5) if grp_occ is not None else None,
                    "n_atoms": len(atoms),
                    "n_heavy": sum(heavy_counts.values()),
                    "elements": dict(sorted(elem_counts.items())),
                    "heavy_elements": dict(sorted(heavy_counts.items())),
                    "atom_occ_min": min(atom_occs) if atom_occs else None,
                    "atom_occ_max": max(atom_occs) if atom_occs else None,
                    "sample_labels": [a.label for a in atoms[:8]],
                }
            )
            total_groups += 1
        occ_vals = [g["occupancy"] for g in groups_info if g["occupancy"] is not None]
        assemblies_info.append(
            {
                "assembly_id": asm.id,
                "n_groups": len(groups_info),
                "occ_sum": round(sum(occ_vals), 5) if occ_vals else None,
                "groups": groups_info,
            }
        )
    return len(assemblies_info), total_groups, assemblies_info


def audit_chunk(args):
    db_name, chunk_indices = args
    from ccdc import io

    reader = io.EntryReader(db_name)
    rows = []
    meta_records = []

    for idx in chunk_indices:
        row = {
            "refcode": "",
            "ccdc_number": "",
            "status": "error",
            "formula": "",
            "temperature": "",
            "doi": "",
            "n_assemblies": 0,
            "n_groups": 0,
            "groups_json": "",
            "error": "",
        }
        meta = {
            "idx": idx,
            "has_3d": False,
            "entry_has_disorder": False,
            "crystal_has_disorder": False,
            "is_organic": None,
            "is_organometallic": None,
            "is_polymeric": None,
            "r_factor": None,
            "temp_k": None,
            "has_squeeze_text": False,
            "disorder_details": None,
            "assemblies_info": None,
        }
        try:
            entry = reader[idx]
            refcode = entry.identifier
            row["refcode"] = refcode
            ccdc_num = safe_attr(lambda: entry.ccdc_number)
            row["ccdc_number"] = "" if ccdc_num is None else str(ccdc_num)
            row["formula"] = safe_attr(lambda: entry.formula, "") or ""
            temp_str = safe_attr(lambda: entry.temperature, "") or ""
            row["temperature"] = str(temp_str)
            meta["temp_k"] = parse_temp_kelvin(temp_str)
            pub = safe_attr(lambda: entry.publication)
            row["doi"] = (safe_attr(lambda: pub.doi, "") or "") if pub is not None else ""

            meta["is_organic"] = safe_attr(lambda: bool(entry.is_organic))
            meta["is_organometallic"] = safe_attr(lambda: bool(entry.is_organometallic))
            meta["is_polymeric"] = safe_attr(lambda: bool(entry.is_polymeric))
            meta["r_factor"] = safe_attr(lambda: entry.r_factor)
            details = safe_attr(lambda: entry.disorder_details)
            meta["disorder_details"] = details
            meta["has_squeeze_text"] = bool(details and SQUEEZE_RE.search(details))

            has_3d = bool(entry.has_3d_structure)
            meta["has_3d"] = has_3d
            ehd = bool(entry.has_disorder)
            meta["entry_has_disorder"] = ehd

            if not has_3d:
                row["status"] = "no_3d"
            else:
                crystal = entry.crystal
                chd = bool(crystal.has_disorder)
                meta["crystal_has_disorder"] = chd

                if not ehd and not chd:
                    row["status"] = "ordered"
                elif not chd:
                    # entry.has_disorder is True, but crystal has 0 disorder assemblies
                    row["status"] = "unmodelled_disorder"
                else:
                    disorder = crystal.disorder
                    n_asm, n_grp, asm_info = summarize_disorder(disorder)
                    row["n_assemblies"] = n_asm
                    row["n_groups"] = n_grp
                    row["groups_json"] = json.dumps(asm_info, separators=(",", ":"))
                    meta["assemblies_info"] = asm_info

                    if disorder.is_suppressed:
                        row["status"] = (
                            "suppressed_disorder" if ehd else "h_only_unflagged_suppressed"
                        )
                    else:
                        row["status"] = (
                            "analysed_disorder" if ehd else "h_only_unflagged_analysed"
                        )
        except Exception as exc:
            row["status"] = "error"
            row["error"] = f"{type(exc).__name__}: {exc}"

        rows.append(row)
        meta_records.append(meta)

    return rows, meta_records


def wilson_ci(k, n, z=1.959964):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return [max(0.0, center - half), min(1.0, center + half)]


def analyze_analysed_subset(rows, metas):
    """Quick structural summary of analysed_disorder entries from audit metadata."""
    stats = Counter()
    n_asm_dist = Counter()
    n_grp_per_asm_dist = Counter()
    occ_sum_buckets = Counter()
    temp_vals = []
    rfac_vals = []
    example_refcodes = {
        "heavy_stoich_exact_2site": [],
        "heavy_stoich_mismatch": [],
        "h_only": [],
        "multi_group_3plus": [],
        "with_squeeze_text": [],
    }

    for row, meta in zip(rows, metas):
        if row["status"] != "analysed_disorder":
            continue
        stats["total_analysed"] += 1
        if meta["is_organic"]:
            stats["organic"] += 1
        if meta["is_organometallic"]:
            stats["organometallic"] += 1
        if meta["is_polymeric"]:
            stats["polymeric"] += 1
        else:
            stats["non_polymeric"] += 1
        if meta["has_squeeze_text"]:
            stats["has_squeeze_or_mask_note"] += 1
            if len(example_refcodes["with_squeeze_text"]) < 5:
                example_refcodes["with_squeeze_text"].append(row["refcode"])
        if meta["temp_k"] is not None:
            temp_vals.append(meta["temp_k"])
        if meta["r_factor"] is not None:
            rfac_vals.append(float(meta["r_factor"]))

        asms = meta["assemblies_info"] or []
        n_asm_dist[len(asms) if len(asms) <= 5 else "6+"] += 1

        entry_has_any_heavy = False
        entry_all_asm_heavy_stoich_match = True
        entry_all_asm_all_stoich_match = True
        entry_any_asm_heavy_stoich_match = False
        entry_all_asm_occ_near_1 = True
        entry_has_3plus_grp = False

        for asm in asms:
            ng = asm["n_groups"]
            n_grp_per_asm_dist[ng if ng <= 4 else "5+"] += 1
            if ng >= 3:
                entry_has_3plus_grp = True

            occ_sum = asm["occ_sum"]
            if occ_sum is None:
                occ_sum_buckets["missing"] += 1
                entry_all_asm_occ_near_1 = False
            elif 0.95 <= occ_sum <= 1.05:
                occ_sum_buckets["0.95_to_1.05"] += 1
            elif occ_sum < 0.95:
                occ_sum_buckets["lt_0.95"] += 1
                entry_all_asm_occ_near_1 = False
            else:
                occ_sum_buckets["gt_1.05"] += 1
                entry_all_asm_occ_near_1 = False

            groups = asm["groups"]
            heavy_dicts = [g["heavy_elements"] for g in groups]
            all_dicts = [g["elements"] for g in groups]
            asm_has_heavy = any(g["n_heavy"] > 0 for g in groups)
            if asm_has_heavy:
                entry_has_any_heavy = True

            if ng >= 2 and all(g["n_heavy"] > 0 for g in groups) and all(
                d == heavy_dicts[0] for d in heavy_dicts[1:]
            ):
                entry_any_asm_heavy_stoich_match = True
            else:
                entry_all_asm_heavy_stoich_match = False

            if not (ng >= 2 and all(d == all_dicts[0] for d in all_dicts[1:])):
                entry_all_asm_all_stoich_match = False

        if not entry_has_any_heavy:
            stats["h_only_analysed"] += 1
            if len(example_refcodes["h_only"]) < 5:
                example_refcodes["h_only"].append(row["refcode"])
        else:
            stats["has_heavy_atom_disorder"] += 1
            if entry_any_asm_heavy_stoich_match:
                stats["any_assembly_heavy_stoich_match"] += 1
            if entry_all_asm_heavy_stoich_match:
                stats["all_assemblies_heavy_stoich_match"] += 1
                if entry_all_asm_occ_near_1 and not meta["is_polymeric"]:
                    stats["pre_v1_heavy_stoich_nonpoly_occ1"] += 1
                    if len(example_refcodes["heavy_stoich_exact_2site"]) < 8 and not entry_has_3plus_grp:
                        example_refcodes["heavy_stoich_exact_2site"].append(row["refcode"])
            else:
                if len(example_refcodes["heavy_stoich_mismatch"]) < 5:
                    example_refcodes["heavy_stoich_mismatch"].append(row["refcode"])
            if entry_all_asm_all_stoich_match:
                stats["all_assemblies_all_atom_stoich_match"] += 1

        if entry_has_3plus_grp:
            stats["has_assembly_with_3plus_groups"] += 1
            if len(example_refcodes["multi_group_3plus"]) < 5:
                example_refcodes["multi_group_3plus"].append(row["refcode"])

    temp_vals.sort()
    rfac_vals.sort()
    return {
        "counts": dict(stats),
        "n_assemblies_distribution": {str(k): v for k, v in sorted(n_asm_dist.items(), key=lambda x: str(x[0]))},
        "n_groups_per_assembly_distribution": {str(k): v for k, v in sorted(n_grp_per_asm_dist.items(), key=lambda x: str(x[0]))},
        "assembly_occ_sum_buckets": dict(occ_sum_buckets),
        "temperature_K": {
            "available_count": len(temp_vals),
            "pct_available": round(100.0 * len(temp_vals) / max(1, stats["total_analysed"]), 2),
            "median": temp_vals[len(temp_vals) // 2] if temp_vals else None,
            "p10": temp_vals[int(0.1 * len(temp_vals))] if temp_vals else None,
            "p90": temp_vals[int(0.9 * len(temp_vals))] if temp_vals else None,
        },
        "r_factor_pct": {
            "available_count": len(rfac_vals),
            "median": round(rfac_vals[len(rfac_vals) // 2], 3) if rfac_vals else None,
            "lt_5_pct": sum(1 for r in rfac_vals if r <= 5.0),
            "lt_10_pct": sum(1 for r in rfac_vals if r <= 10.0),
        },
        "example_refcodes": example_refcodes,
    }


def main():
    parser = argparse.ArgumentParser(description="Audit CSD disorder availability.")
    parser.add_argument("--db", default="CSD", help="CSD database name or sqlite path")
    parser.add_argument("--sample", type=int, default=N_SAMPLE, help="Number of entries to sample")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed")
    parser.add_argument("--workers", type=int, default=16, help="Number of parallel worker processes")
    parser.add_argument("--out-dir", default=".", help="Output directory")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    import ccdc
    from ccdc import io

    reader = io.EntryReader(args.db)
    n_total = len(reader)
    db_file = getattr(reader, "file_name", args.db)
    ccdc_ver = getattr(ccdc, "__version__", "unknown")
    reader.close()

    n_sample = min(args.sample, n_total)
    indices = sorted(random.Random(args.seed).sample(range(n_total), n_sample))
    print(f"[01_audit_csd] CSD={db_file} (total={n_total:,}, ccdc={ccdc_ver})")
    print(f"[01_audit_csd] Sampling {n_sample:,} entries (seed={args.seed}) with {args.workers} workers...")

    if args.workers <= 1:
        rows, metas = audit_chunk((args.db, indices))
    else:
        n_chunks = min(args.workers * 4, n_sample)
        chunk_size = math.ceil(n_sample / n_chunks)
        chunks = [
            (args.db, indices[i : i + chunk_size])
            for i in range(0, n_sample, chunk_size)
        ]
        rows = []
        metas = []
        with get_context("spawn").Pool(processes=args.workers) as pool:
            done = 0
            for chunk_rows, chunk_metas in pool.imap(audit_chunk, chunks):
                rows.extend(chunk_rows)
                metas.extend(chunk_metas)
                done += len(chunk_rows)
                if done % 2000 < len(chunk_rows) or done == n_sample:
                    print(f"  progress: {done:,}/{n_sample:,} ({time.time() - t0:.1f}s)")

    csv_path = out_dir / "csd_disorder_audit.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    status_counts = Counter(r["status"] for r in rows)
    elapsed = time.time() - t0

    n_has_3d = sum(1 for m in metas if m["has_3d"])
    n_entry_disorder_3d = sum(1 for m in metas if m["has_3d"] and m["entry_has_disorder"])
    n_analysed = status_counts["analysed_disorder"]
    n_suppressed = status_counts["suppressed_disorder"]
    n_unmodelled = status_counts["unmodelled_disorder"]
    n_unflagged_h = (
        status_counts["h_only_unflagged_analysed"]
        + status_counts["h_only_unflagged_suppressed"]
    )

    def extrapolate(k):
        lo, hi = wilson_ci(k, n_sample)
        return {
            "sample_count": k,
            "sample_pct": round(100.0 * k / n_sample, 3),
            "est_full_csd": int(round(n_total * k / n_sample)),
            "est_full_csd_95ci": [int(round(n_total * lo)), int(round(n_total * hi))],
        }

    analysed_breakdown = analyze_analysed_subset(rows, metas)
    pre_v1_k = analysed_breakdown["counts"].get("pre_v1_heavy_stoich_nonpoly_occ1", 0)

    summary = {
        "metadata": {
            "ccdc_version": ccdc_ver,
            "csd_database_file": str(db_file),
            "n_total_csd": n_total,
            "n_sample": n_sample,
            "seed": args.seed,
            "workers": args.workers,
            "elapsed_seconds": round(elapsed, 2),
        },
        "status_counts": dict(status_counts),
        "status_percentages": {
            k: round(100.0 * v / n_sample, 3) for k, v in status_counts.most_common()
        },
        "funnel_estimates": {
            "total_csd": n_total,
            "has_3d_structure": extrapolate(n_has_3d),
            "entry_reports_disorder_with_3d": extrapolate(n_entry_disorder_3d),
            "analysed_disorder": extrapolate(n_analysed),
            "suppressed_disorder": extrapolate(n_suppressed),
            "unmodelled_disorder": extrapolate(n_unmodelled),
            "unflagged_h_only_crystal_disorder": extrapolate(n_unflagged_h),
            "pre_v1_heavy_stoich_nonpoly_occ1": extrapolate(pre_v1_k),
        },
        "analysed_disorder_breakdown": analysed_breakdown,
    }

    json_path = out_dir / "audit_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n[01_audit_csd] Done in {elapsed:.1f}s")
    print(f"  CSV : {csv_path}")
    print(f"  JSON: {json_path}")
    print("\n--- Status Breakdown ---")
    for k, v in status_counts.most_common():
        print(f"  {k:32s}: {v:6d} ({100.0 * v / n_sample:6.2f}%)  ~{int(round(n_total * v / n_sample)):,} in full CSD")


if __name__ == "__main__":
    main()
