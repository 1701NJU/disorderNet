#!/usr/bin/env python3
"""
Stage 3: Deduplication, Leak-Free Stratified Splitting & End-to-End Validation
(06_dedup_and_split_v1.py)

Reads `dataset_v1/v1_assemblies_raw.parquet` and produces:
  - `dataset_v1/v1_assemblies_index.parquet` (final master index with dedup + split + multi-T flags)
  - `dataset_v1/v1_assemblies_summary.csv`   (compact human-readable preview of top 1,000 rows)
  - `dataset_v1/v1_dataset_manifest.json`    (full dataset card, split stats, leakage audit, and
                                              500-sample randomized NPZ/geometry/P1 validation report)

Leak-free split policy (80 / 10 / 10 train / val / test):
  - Connected components (Union-Find) over:
      1) `refcode_family` (6-letter CSD family: keeps all redeterminations & T-series together)
      2) `canonical_graph_hash` (keeps identical heavy-atom molecular topologies together)
      3) non-empty normalized `doi` (prevents same-paper protocol leakage)
  - Every connected leakage group is assigned atomically to one split, stratified by
    (is_organic, dominant_motif) so train/val/test have balanced chemical distributions.
"""

import argparse
import json
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from dataset_loader import CSDDisorderV1Dataset


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def assign_splits(df: pd.DataFrame, seed: int = 42, ratios=(0.80, 0.10, 0.10)):
    n = len(df)
    uf = UnionFind(n)

    def union_by_key(series, skip_empty=True):
        first_seen = {}
        for idx, val in enumerate(series):
            if val is None or (isinstance(val, float) and math.isnan(val)):
                continue
            s = str(val).strip().lower()
            if skip_empty and not s:
                continue
            prev = first_seen.get(s)
            if prev is None:
                first_seen[s] = idx
            else:
                uf.union(prev, idx)

    union_by_key(df["refcode_family"].tolist(), skip_empty=True)
    union_by_key(df["canonical_graph_hash"].tolist(), skip_empty=True)
    union_by_key(df["doi"].tolist(), skip_empty=True)

    groups = defaultdict(list)
    for i in range(n):
        groups[uf.find(i)].append(i)

    # Remap group roots to compact sequential integer IDs
    sorted_roots = sorted(groups.keys(), key=lambda r: (-len(groups[r]), r))
    group_id_col = np.zeros(n, dtype=np.int32)
    root_to_gid = {}
    for gid, r in enumerate(sorted_roots):
        root_to_gid[r] = gid
        for idx in groups[r]:
            group_id_col[idx] = gid

    # Stratify groups by (dominant is_organic, dominant motif), sort largest first within stratum,
    # and greedily place into train / val / test to hit exact target proportions!
    rng = random.Random(seed)
    strata = defaultdict(list)
    is_org_arr = df["is_organic"].to_numpy()
    motif_arr = df["motif"].to_numpy()
    for r in sorted_roots:
        idxs = groups[r]
        dom_org = bool(np.mean(is_org_arr[idxs]) >= 0.5)
        dom_motif = Counter(motif_arr[idxs].tolist()).most_common(1)[0][0]
        strata[(dom_org, dom_motif)].append((len(idxs), rng.random(), r))

    split_names = ["train", "val", "test"]
    split_targets = np.array(ratios, dtype=np.float64)
    split_counts = np.zeros(3, dtype=np.int64)
    split_col = np.empty(n, dtype=object)

    for key in sorted(strata.keys()):
        items = strata[key]
        # Deterministic shuffle then sort by size descending for clean bin-packing
        items.sort(key=lambda x: (-x[0], x[1]))
        stratum_counts = np.zeros(3, dtype=np.int64)
        for sz, _, r in items:
            # Choose split with largest fractional deficit in (global + stratum)
            tot_g = max(1, int(split_counts.sum()))
            tot_s = max(1, int(stratum_counts.sum()))
            deficits = (split_targets - split_counts / tot_g) + 0.5 * (split_targets - stratum_counts / tot_s)
            best_s = int(np.argmax(deficits))
            sp_name = split_names[best_s]
            for idx in groups[r]:
                split_col[idx] = sp_name
            split_counts[best_s] += sz
            stratum_counts[best_s] += sz

    return group_id_col, split_col, len(sorted_roots)


def compute_dedup_and_multitemp(df: pd.DataFrame):
    n = len(df)
    # Multi-temperature series detection per refcode_family (temp span >= 20 K across distinct refcodes)
    fam_temps = defaultdict(list)
    for fam, t in zip(df["refcode_family"], df["temperature_K"]):
        if pd.notna(t):
            fam_temps[fam].append(float(t))
    multi_t_fams = {
        fam for fam, ts in fam_temps.items() if len(ts) >= 2 and (max(ts) - min(ts) >= 20.0)
    }
    has_multi_temp = df["refcode_family"].isin(multi_t_fams).to_numpy(dtype=bool)

    # Primary deduplicated representative per (refcode_family, canonical_graph_hash):
    # Pick the single best refcode per group and mark all its assemblies as primary.
    ref_score = {}
    for ref, grp in df.groupby("refcode", sort=False):
        all_v1 = int(grp["entry_all_assemblies_v1"].iloc[0])
        has_nd = int(grp["is_non_degenerate_occ"].any())
        has_t = int(grp["temperature_K"].notna().iloc[0])
        rf = grp["r_factor"].iloc[0]
        rf_val = float(rf) if pd.notna(rf) else 999.0
        n_asm = int(grp["entry_n_assemblies"].iloc[0])
        csd_i = int(grp["csd_index"].iloc[0])
        # Higher tuple is better -> sort descending on positives, ascending on r_factor/csd_index
        ref_score[ref] = (-all_v1, -has_nd, -has_t, rf_val, n_asm, csd_i)

    best_ref_per_key = {}
    for key, grp in df.groupby(["refcode_family", "canonical_graph_hash"], sort=False):
        refs = grp["refcode"].unique().tolist()
        best_ref = min(refs, key=lambda r: ref_score[r])
        best_ref_per_key[key] = best_ref

    is_primary = np.zeros(n, dtype=bool)
    for i, (fam, gh, ref) in enumerate(zip(df["refcode_family"], df["canonical_graph_hash"], df["refcode"])):
        if best_ref_per_key[(fam, gh)] == ref:
            is_primary[i] = True

    return is_primary, has_multi_temp, len(multi_t_fams)


def verify_leakage(df: pd.DataFrame):
    checks = {}
    for col in ["refcode", "refcode_family", "canonical_graph_hash", "doi"]:
        sub = df[df[col].notna() & (df[col].astype(str).str.strip() != "")]
        if col == "doi":
            keys = sub[col].astype(str).str.strip().str.lower()
        else:
            keys = sub[col].astype(str)
        n_splits_per_key = sub.assign(_k=keys).groupby("_k")["split"].nunique()
        leaked = int((n_splits_per_key > 1).sum())
        checks[f"{col}_cross_split_leaks"] = leaked
    return checks


def validate_exported_samples(out_dir: Path, n_check: int = 500, n_p1_check: int = 50, seed: int = 42):
    ds = CSDDisorderV1Dataset(root_dir=str(out_dir), cache_shards=16)
    total = len(ds)
    rng = random.Random(seed)
    idxs = sorted(rng.sample(range(total), min(n_check, total)))
    p1_set = set(rng.sample(idxs, min(n_p1_check, len(idxs))))

    failures = []
    min_bond_seen = 999.0
    max_bond_seen = 0.0
    p1_atom_counts = []

    for idx in idxs:
        rec = ds.get_record(idx, include_all_atoms=True, include_asu=True, bidirectional_edges=False)
        sid = rec["sample_id"]
        k = rec["n_conformers"]
        occs = rec["occupancies"]
        hz = rec["heavy_z"]
        hfrac = rec["heavy_frac_coords"]
        hcart = rec["heavy_cart_coords"]
        ei = rec["heavy_edge_index"]

        if k < 2 or len(occs) != k:
            failures.append((sid, "bad_n_conformers"))
            continue
        if not (0.94 <= float(np.sum(occs)) <= 1.06):
            failures.append((sid, f"bad_occ_sum:{np.sum(occs):.4f}"))
        if any(occs[j] < occs[j + 1] - 1e-6 for j in range(k - 1)):
            failures.append((sid, "occs_not_descending"))
        if hfrac.shape != (k, len(hz), 3) or hcart.shape != (k, len(hz), 3):
            failures.append((sid, "shape_mismatch"))
            continue
        if not (np.all(np.isfinite(hfrac)) and np.all(np.isfinite(hcart))):
            failures.append((sid, "non_finite_coords"))
            continue
        if ei.shape[1] > 0:
            if int(np.min(ei)) < 0 or int(np.max(ei)) >= len(hz):
                failures.append((sid, "edge_out_of_bounds"))
                continue
            bvecs = hcart[:, ei[0], :] - hcart[:, ei[1], :]
            blens = np.linalg.norm(bvecs, axis=-1)
            mn, mx = float(np.min(blens)), float(np.max(blens))
            min_bond_seen = min(min_bond_seen, mn)
            max_bond_seen = max(max_bond_seen, mx)
            if mn < 0.85 or mx > 4.20:
                failures.append((sid, f"bond_len_out_of_range:{mn:.3f}-{mx:.3f}"))

        if len(rec["all_atoms_per_conformer"]) != k or len(rec["asu_per_conformer"]) != k:
            failures.append((sid, "missing_all_or_asu"))

        if idx in p1_set:
            p1_cells = ds.get_p1_unit_cells(idx)
            if len(p1_cells) != k or any(len(c[0]) == 0 for c in p1_cells):
                failures.append((sid, "p1_reconstruction_empty"))
            else:
                p1_atom_counts.append(len(p1_cells[0][0]))

    return {
        "samples_checked": len(idxs),
        "p1_cells_checked": len(p1_set),
        "n_failures": len(failures),
        "sample_failures": failures[:10],
        "min_heavy_bond_A_seen": round(min_bond_seen, 4) if min_bond_seen < 900 else None,
        "max_heavy_bond_A_seen": round(max_bond_seen, 4) if max_bond_seen > 0 else None,
        "p1_cell_median_atoms": int(np.median(p1_atom_counts)) if p1_atom_counts else None,
    }


def main():
    parser = argparse.ArgumentParser(description="Deduplicate, split, and validate CSD-Disorder V1.")
    parser.add_argument("--out-dir", default="/data/disorderGNN/dataset_v1")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    t0 = time.time()

    raw_path = out_dir / "v1_assemblies_raw.parquet"
    df = pq.read_table(raw_path).to_pandas()
    print(f"[06_dedup_split] Loaded {len(df):,} assemblies across {df['refcode'].nunique():,} crystals.")

    group_id_col, split_col, n_groups = assign_splits(df, seed=args.seed)
    is_primary, has_multi_temp, n_multi_t_fams = compute_dedup_and_multitemp(df)

    df["leakage_group_id"] = group_id_col
    df["split"] = split_col
    df["is_primary_dedup"] = is_primary
    df["has_multi_temp_series"] = has_multi_temp

    final_pq = out_dir / "v1_assemblies_index.parquet"
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), final_pq, compression="zstd")

    preview_csv = out_dir / "v1_assemblies_preview.csv"
    df.head(1000).to_csv(preview_csv, index=False, encoding="utf-8-sig")

    leakage_audit = verify_leakage(df)
    print(f"[06_dedup_split] Leakage audit: {leakage_audit}")

    print("[06_dedup_split] Running 500-sample randomized NPZ + bond + P1 validation...")
    val_report = validate_exported_samples(out_dir, n_check=500, n_p1_check=50, seed=args.seed)
    print(f"[06_dedup_split] Validation report: {val_report}")

    # Build rich dataset card / manifest
    split_summary = {}
    for sp in ["train", "val", "test"]:
        sub = df[df["split"] == sp]
        sub_nd = sub[sub["is_non_degenerate_occ"]]
        sub_core = sub_nd[(sub_nd["entry_n_assemblies"] == 1) & (sub_nd["n_conformers"] == 2) & sub_nd["is_primary_dedup"]]
        split_summary[sp] = {
            "assemblies_total": int(len(sub)),
            "assemblies_primary_dedup": int(sub["is_primary_dedup"].sum()),
            "crystals_unique": int(sub["refcode"].nunique()),
            "leakage_groups": int(sub["leakage_group_id"].nunique()),
            "organic_pct": round(100.0 * float(sub["is_organic"].mean()), 2) if len(sub) else 0.0,
            "non_degenerate_assemblies": int(len(sub_nd)),
            "non_degenerate_primary_dedup": int(sub_nd["is_primary_dedup"].sum()),
            "clean_single_asm_2state_nondegen_dedup": int(len(sub_core)),
        }

    nd_df = df[df["is_non_degenerate_occ"] & df["delta_G_kcal"].notna()]
    dgs = np.sort(nd_df["delta_G_kcal"].to_numpy(dtype=np.float64))
    rmsds = np.sort(df["dis_rmsd_heavy_A"].to_numpy(dtype=np.float64))

    manifest = {
        "dataset_name": "CSD-Disorder V1 (Conformational Crystal Disorder)",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.time() - t0, 2),
        "files": {
            "master_index_parquet": str(final_pq),
            "preview_csv": str(preview_csv),
            "shards_dir": str(out_dir / "shards"),
            "n_shards": len(list((out_dir / "shards").glob("v1_shard_*.npz"))),
            "total_npz_mb": round(sum(p.stat().st_size for p in (out_dir / "shards").glob("v1_shard_*.npz")) / 1e6, 2),
        },
        "totals": {
            "assemblies_total": int(len(df)),
            "assemblies_primary_dedup": int(df["is_primary_dedup"].sum()),
            "crystals_unique_refcodes": int(df["refcode"].nunique()),
            "refcode_families": int(df["refcode_family"].nunique()),
            "canonical_graph_hashes": int(df["canonical_graph_hash"].nunique()),
            "leakage_groups": int(n_groups),
            "multi_temperature_families_span_ge_20K": int(n_multi_t_fams),
            "multi_temperature_assemblies": int(df["has_multi_temp_series"].sum()),
            "organic_assemblies": int(df["is_organic"].sum()),
            "organometallic_assemblies": int(df["is_organometallic"].sum()),
            "non_degenerate_assemblies": int(df["is_non_degenerate_occ"].sum()),
            "non_degenerate_primary_dedup": int((df["is_non_degenerate_occ"] & df["is_primary_dedup"]).sum()),
            "single_asm_2state_nondegen_dedup": int(
                (df["is_non_degenerate_occ"] & df["is_primary_dedup"] & (df["entry_n_assemblies"] == 1) & (df["n_conformers"] == 2)).sum()
            ),
            "main_mol_or_ligand_nondegen_dedup": int(
                (df["is_non_degenerate_occ"] & df["is_primary_dedup"] & (~df["is_solvent_or_counterion_only"])).sum()
            ),
            "organic_single_asm_2state_nondegen_dedup": int(
                (df["is_organic"] & df["is_non_degenerate_occ"] & df["is_primary_dedup"] & (df["entry_n_assemblies"] == 1) & (df["n_conformers"] == 2)).sum()
            ),
        },
        "distributions": {
            "delta_G_kcal_non_degenerate": {
                "count": int(len(dgs)),
                "p10": round(float(np.percentile(dgs, 10)), 4) if len(dgs) else None,
                "median": round(float(np.percentile(dgs, 50)), 4) if len(dgs) else None,
                "p90": round(float(np.percentile(dgs, 90)), 4) if len(dgs) else None,
                "p99": round(float(np.percentile(dgs, 99)), 4) if len(dgs) else None,
            },
            "dis_rmsd_heavy_A": {
                "p10": round(float(np.percentile(rmsds, 10)), 4) if len(rmsds) else None,
                "median": round(float(np.percentile(rmsds, 50)), 4) if len(rmsds) else None,
                "p90": round(float(np.percentile(rmsds, 90)), 4) if len(rmsds) else None,
            },
            "alignment_modes": df["alignment_mode"].value_counts().to_dict(),
            "motifs": df["motif"].value_counts().to_dict(),
        },
        "splits": split_summary,
        "leakage_audit": leakage_audit,
        "validation_report": val_report,
    }

    man_path = out_dir / "v1_dataset_manifest.json"
    with open(man_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(f"\n[06_dedup_split] DONE in {time.time() - t0:.1f}s -> {man_path}")


if __name__ == "__main__":
    main()
