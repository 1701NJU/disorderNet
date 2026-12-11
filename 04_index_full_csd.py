#!/usr/bin/env python3
"""
Stage 1: Full-CSD Disorder Indexer (04_index_full_csd.py)

Scans ALL entries in the local CSD database (1,413,222 entries) in parallel
across resumable shards and builds exact full-database indexes for:
  - analysed_disorder   -> csd_full_index/csd_analysed_index.parquet
  - suppressed_disorder -> csd_full_index/csd_suppressed_index.parquet
  - full-CSD summary    -> csd_full_index/csd_full_index_summary.json

Note: To maximize throughput (~3-5 min for 1.41M entries), entries with
`entry.has_disorder == False` are classified as `no_reported_disorder` without
instantiating `entry.crystal` (verified in 01_audit_csd.py that unflagged
crystal disorder is exclusively H-only disorder, excluded from V1).
"""

import argparse
import json
import math
import re
import time
from collections import Counter
from multiprocessing import get_context
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

SQUEEZE_RE = re.compile(r"\b(squeeze|platon|mask|olex2|bypss|solvent\s+mask)\b", re.I)
TEMP_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*K\b", re.I)

ANALYSED_SCHEMA = pa.schema(
    [
        ("csd_index", pa.int32()),
        ("refcode", pa.string()),
        ("refcode_family", pa.string()),
        ("ccdc_number", pa.string()),
        ("formula", pa.string()),
        ("doi", pa.string()),
        ("temperature_raw", pa.string()),
        ("temperature_K", pa.float32()),
        ("r_factor", pa.float32()),
        ("is_organic", pa.bool_()),
        ("is_organometallic", pa.bool_()),
        ("is_polymeric", pa.bool_()),
        ("has_squeeze_mask", pa.bool_()),
        ("n_assemblies", pa.int16()),
        ("n_groups", pa.int16()),
        ("spacegroup", pa.string()),
        ("spacegroup_number", pa.int16()),
        ("z_value", pa.float32()),
        ("z_prime", pa.float32()),
        ("cell_volume", pa.float32()),
        ("disorder_details", pa.string()),
    ]
)

SUPPRESSED_SCHEMA = pa.schema(
    [
        ("csd_index", pa.int32()),
        ("refcode", pa.string()),
        ("refcode_family", pa.string()),
        ("ccdc_number", pa.string()),
        ("formula", pa.string()),
        ("doi", pa.string()),
        ("temperature_K", pa.float32()),
        ("r_factor", pa.float32()),
        ("is_organic", pa.bool_()),
        ("is_polymeric", pa.bool_()),
        ("n_suppressed_atoms", pa.int16()),
    ]
)


def safe_call(fn, default=None):
    try:
        return fn()
    except Exception:
        return default


def parse_temp_k(temp_str):
    if not temp_str:
        return None
    m = TEMP_RE.search(str(temp_str))
    if not m:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None


def process_shard(args):
    shard_id, start_idx, end_idx, db_name, shards_dir = args
    shards_dir = Path(shards_dir)
    ana_path = shards_dir / f"analysed_shard_{shard_id:03d}.parquet"
    sup_path = shards_dir / f"suppressed_shard_{shard_id:03d}.parquet"
    cnt_path = shards_dir / f"counts_shard_{shard_id:03d}.json"

    if ana_path.exists() and sup_path.exists() and cnt_path.exists():
        with open(cnt_path, "r", encoding="utf-8") as f:
            return shard_id, json.load(f), True

    t0 = time.time()
    from ccdc import io

    reader = io.EntryReader(db_name)
    counts = Counter()
    ana_cols = {field.name: [] for field in ANALYSED_SCHEMA}
    sup_cols = {field.name: [] for field in SUPPRESSED_SCHEMA}

    for idx in range(start_idx, end_idx):
        try:
            entry = reader[idx]
            if not entry.has_3d_structure:
                counts["no_3d"] += 1
                continue
            if not entry.has_disorder:
                counts["no_reported_disorder"] += 1
                continue

            crystal = entry.crystal
            if not crystal.has_disorder:
                counts["unmodelled_disorder"] += 1
                continue

            disorder = crystal.disorder
            refcode = entry.identifier
            ref_family = refcode[:6]
            ccdc_num = safe_call(lambda: entry.ccdc_number)
            ccdc_str = "" if ccdc_num is None else str(ccdc_num)
            formula = safe_call(lambda: entry.formula, "") or ""
            pub = safe_call(lambda: entry.publication)
            doi = (safe_call(lambda: pub.doi, "") or "") if pub is not None else ""
            temp_raw = str(safe_call(lambda: entry.temperature, "") or "")
            temp_k = parse_temp_k(temp_raw)
            rfac = safe_call(lambda: entry.r_factor)
            rfac_f = float(rfac) if rfac is not None else None
            is_org = bool(safe_call(lambda: entry.is_organic, False))
            is_om = bool(safe_call(lambda: entry.is_organometallic, False))
            is_poly = bool(safe_call(lambda: entry.is_polymeric, False))

            if disorder.is_suppressed:
                counts["suppressed_disorder"] += 1
                n_sup = 0
                if disorder.assemblies and disorder.assemblies[0].groups:
                    n_sup = len(disorder.assemblies[0].groups[0].atoms)
                sup_cols["csd_index"].append(idx)
                sup_cols["refcode"].append(refcode)
                sup_cols["refcode_family"].append(ref_family)
                sup_cols["ccdc_number"].append(ccdc_str)
                sup_cols["formula"].append(formula)
                sup_cols["doi"].append(doi)
                sup_cols["temperature_K"].append(temp_k)
                sup_cols["r_factor"].append(rfac_f)
                sup_cols["is_organic"].append(is_org)
                sup_cols["is_polymeric"].append(is_poly)
                sup_cols["n_suppressed_atoms"].append(min(32767, n_sup))
            else:
                counts["analysed_disorder"] += 1
                asms = disorder.assemblies
                n_asm = len(asms)
                n_grp = sum(len(a.groups) for a in asms)
                details = safe_call(lambda: entry.disorder_details, "") or ""
                has_squeeze = bool(details and SQUEEZE_RE.search(details))
                sg_sym = str(safe_call(lambda: crystal.spacegroup_symbol, "") or "")
                sg_num = safe_call(lambda: crystal.spacegroup_number_and_setting[0], 0) or 0
                zv = safe_call(lambda: crystal.z_value)
                zp = safe_call(lambda: crystal.z_prime)
                vol = safe_call(lambda: crystal.cell_volume)

                ana_cols["csd_index"].append(idx)
                ana_cols["refcode"].append(refcode)
                ana_cols["refcode_family"].append(ref_family)
                ana_cols["ccdc_number"].append(ccdc_str)
                ana_cols["formula"].append(formula)
                ana_cols["doi"].append(doi)
                ana_cols["temperature_raw"].append(temp_raw)
                ana_cols["temperature_K"].append(temp_k)
                ana_cols["r_factor"].append(rfac_f)
                ana_cols["is_organic"].append(is_org)
                ana_cols["is_organometallic"].append(is_om)
                ana_cols["is_polymeric"].append(is_poly)
                ana_cols["has_squeeze_mask"].append(has_squeeze)
                ana_cols["n_assemblies"].append(min(32767, n_asm))
                ana_cols["n_groups"].append(min(32767, n_grp))
                ana_cols["spacegroup"].append(sg_sym)
                ana_cols["spacegroup_number"].append(int(sg_num))
                ana_cols["z_value"].append(float(zv) if zv is not None else None)
                ana_cols["z_prime"].append(float(zp) if zp is not None else None)
                ana_cols["cell_volume"].append(float(vol) if vol is not None else None)
                ana_cols["disorder_details"].append(details)
        except Exception:
            counts["error"] += 1

    reader.close()

    # Atomic write via temp files
    ana_tmp = ana_path.with_suffix(".parquet.tmp")
    sup_tmp = sup_path.with_suffix(".parquet.tmp")
    cnt_tmp = cnt_path.with_suffix(".json.tmp")

    pq.write_table(pa.Table.from_pydict(ana_cols, schema=ANALYSED_SCHEMA), ana_tmp, compression="zstd")
    pq.write_table(pa.Table.from_pydict(sup_cols, schema=SUPPRESSED_SCHEMA), sup_tmp, compression="zstd")
    info = {
        "shard_id": shard_id,
        "start_idx": start_idx,
        "end_idx": end_idx,
        "n_entries": end_idx - start_idx,
        "elapsed_seconds": round(time.time() - t0, 2),
        "counts": dict(counts),
    }
    with open(cnt_tmp, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)

    ana_tmp.rename(ana_path)
    sup_tmp.rename(sup_path)
    cnt_tmp.rename(cnt_path)
    return shard_id, info, False


def main():
    parser = argparse.ArgumentParser(description="Build full-CSD disorder index across all entries.")
    parser.add_argument("--db", default="CSD")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--shards", type=int, default=64)
    parser.add_argument("--out-dir", default="/data/disorderGNN/csd_full_index")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    import ccdc
    from ccdc import io

    reader = io.EntryReader(args.db)
    n_total = len(reader)
    db_file = str(getattr(reader, "file_name", args.db))
    ccdc_ver = str(getattr(ccdc, "__version__", "unknown"))
    reader.close()

    shard_size = math.ceil(n_total / args.shards)
    tasks = []
    for s in range(args.shards):
        st = s * shard_size
        ed = min(n_total, (s + 1) * shard_size)
        if st < ed:
            tasks.append((s, st, ed, args.db, str(shards_dir)))

    print(f"[04_index_full_csd] CSD={db_file} ({n_total:,} entries, ccdc={ccdc_ver})")
    print(f"[04_index_full_csd] Launching {len(tasks)} shards on {args.workers} workers...")

    total_counts = Counter()
    done_entries = 0
    with get_context("spawn").Pool(processes=args.workers) as pool:
        for shard_id, info, cached in pool.imap_unordered(process_shard, tasks):
            for k, v in info["counts"].items():
                total_counts[k] += v
            done_entries += info["n_entries"]
            tag = "cached" if cached else f"{info['elapsed_seconds']:.1f}s"
            if done_entries % (shard_size * 8) < info["n_entries"] or done_entries == n_total:
                print(
                    f"  progress: {done_entries:,}/{n_total:,} ({100.0 * done_entries / n_total:.1f}%) "
                    f"| elapsed={time.time() - t0:.1f}s | analysed={total_counts['analysed_disorder']:,} "
                    f"| suppressed={total_counts['suppressed_disorder']:,} | last=shard_{shard_id:03d} ({tag})",
                    flush=True,
                )

    # Merge shards in deterministic order
    print("[04_index_full_csd] Merging shards...")
    ana_tables = [pq.read_table(shards_dir / f"analysed_shard_{t[0]:03d}.parquet") for t in tasks]
    sup_tables = [pq.read_table(shards_dir / f"suppressed_shard_{t[0]:03d}.parquet") for t in tasks]

    ana_full = pa.concat_tables(ana_tables)
    sup_full = pa.concat_tables(sup_tables)

    ana_out = out_dir / "csd_analysed_index.parquet"
    sup_out = out_dir / "csd_suppressed_index.parquet"
    pq.write_table(ana_full, ana_out, compression="zstd")
    pq.write_table(sup_full, sup_out, compression="zstd")

    # Quick breakdown of analysed_index
    ana_df = ana_full.to_pandas()
    summary = {
        "metadata": {
            "ccdc_version": ccdc_ver,
            "csd_database_file": db_file,
            "n_total_csd": n_total,
            "workers": args.workers,
            "shards": len(tasks),
            "elapsed_seconds": round(time.time() - t0, 2),
        },
        "exact_full_csd_counts": dict(total_counts),
        "exact_full_csd_percentages": {
            k: round(100.0 * v / n_total, 4) for k, v in total_counts.most_common()
        },
        "analysed_index_stats": {
            "total_analysed": int(len(ana_df)),
            "unique_refcode_families": int(ana_df["refcode_family"].nunique()),
            "organic": int(ana_df["is_organic"].sum()),
            "organometallic": int(ana_df["is_organometallic"].sum()),
            "non_polymeric": int((~ana_df["is_polymeric"]).sum()),
            "polymeric": int(ana_df["is_polymeric"].sum()),
            "has_squeeze_mask": int(ana_df["has_squeeze_mask"].sum()),
            "non_polymeric_no_squeeze": int(((~ana_df["is_polymeric"]) & (~ana_df["has_squeeze_mask"])).sum()),
            "has_temperature_K": int(ana_df["temperature_K"].notna().sum()),
            "single_assembly": int((ana_df["n_assemblies"] == 1).sum()),
            "r_factor_le_10": int((ana_df["r_factor"] <= 10.0).sum()),
            "r_factor_le_5": int((ana_df["r_factor"] <= 5.0).sum()),
        },
        "suppressed_index_count": int(len(sup_full)),
    }
    sum_out = out_dir / "csd_full_index_summary.json"
    with open(sum_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n[04_index_full_csd] DONE in {time.time() - t0:.1f}s")
    print(f"  Analysed index  : {ana_out} ({len(ana_full):,} rows)")
    print(f"  Suppressed index: {sup_out} ({len(sup_full):,} rows)")
    print(f"  Summary JSON    : {sum_out}")
    for k, v in total_counts.most_common():
        print(f"  {k:24s}: {v:9,d} ({100.0 * v / n_total:6.2f}%)")


if __name__ == "__main__":
    main()
