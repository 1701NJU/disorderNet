#!/usr/bin/env python3
"""
Phase 3 Step 36 (P2 High-Throughput Discovery): `C05` Large-Scale CSD Zero-Shot `LCE`
Screening of Unseen Ordered Organic Crystals & Literature/Polymorph Cross-Validation
(36_run_c05_csd_lce_screening.py)

Samples 25,000 strictly pretraining-unseen, clean ORDERED single-component organic CSD 2025.3
crystals (has_disorder=False, R <= 6.0%, 10 <= n_heavy <= 55, 0.00% overlap with E5/E6/E7/E8/E9/D3!),
extracts 3D periodic graphs + geometric baselines in parallel via ProcessPoolExecutor, scores
every crystal zero-shot with frozen LCE models (`E9c` & `E5`), freezes the Top-500 highest-LCE
candidate table, AND cross-validates zero-shot enrichment against independent CSD 2025.3 evidence:
  1. Polymorphic refcode families (`n_sgs_in_family >= 2` or explicit polymorph/PT remarks)
  2. Refcode families that have a KNOWN DISORDERED polymorph or higher-T disordered crystal in CSD
     (even though the screened input crystal itself is 100% ORDERED and unseen!)
  3. Built-in blind recovery of `PUmolecules` Confirmed Positives & `C02_CSD_PT` verified transitions!
"""

import argparse
import json
import math
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score

from importlib.machinery import SourceFileLoader

PT_KW_RE = re.compile(
    r"phase\s*transition|polymorph|low[- ]temp|high[- ]temp|order[- ]disorder|"
    r"plastic\s*crystal|enantiotropic|monotropic|solid[- ]state\s*transition",
    re.I,
)


def _worker_extract_chunk(refcodes: list):
    """Parallel CSD worker: each process opens its own local CSD reader."""
    import sys
    sys.path.insert(0, "/data/disorderGNN")
    from ccdc import io
    from importlib.machinery import SourceFileLoader
    m34 = SourceFileLoader("m34", "/data/disorderGNN/34_build_c02_csd_pt_benchmark.py").load_module()

    reader = io.EntryReader("CSD")
    out = []
    for rc in refcodes:
        try:
            e = reader.entry(rc)
            if e.has_disorder or not e.has_3d_structure:
                continue
            g = m34.extract_rich_single_graph(e)
            if g is None:
                continue
            rem = " ".join([str(e.polymorph or ""), str(e.remarks or "")])
            has_poly_txt = bool(str(e.polymorph or "").strip())
            has_pt_kw = bool(PT_KW_RE.search(rem))
            out.append({
                "refcode": rc,
                "formula": str(e.formula or ""),
                "compound_name": str(e.chemical_name or "")[:120],
                "doi": str(e.publication.doi or "").strip().lower() if e.publication else "",
                "year": int(e.publication.year) if (e.publication and e.publication.year) else -1,
                "has_poly_txt": has_poly_txt,
                "has_pt_kw": has_pt_kw,
                "polymorph_str": str(e.polymorph or "").strip()[:80],
                "g": g,
            })
        except Exception:
            continue
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-screen", type=int, default=25000)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    t0 = time.time()
    out_dir = Path("/data/disorderGNN/phase3/phase_transition_c02")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # 1. Load strict pretraining exclusions across ALL models (E5/E6/E7/E8/E9/D3)
    pre_dis = pq.read_table("/data/disorderGNN/phase2/pretrain_data/flex_disordered_index.parquet").to_pandas()
    pre_ord = pq.read_table("/data/disorderGNN/phase2/pretrain_data/e6_ordered_index.parquet").to_pandas()
    p1_df = pq.read_table("/data/disorderGNN/phase1/phase1_core_index.parquet").to_pandas()
    p1_tr = p1_df[p1_df["split"] == "train"]
    excl_fams = set(pre_dis["refcode_family"].astype(str)) | set(pre_ord["refcode_family"].astype(str)) | set(p1_tr["refcode_family"].astype(str))
    excl_hashes = (
        set(pre_dis["canonical_graph_hash"].dropna().astype(str))
        | set(pre_ord["wl_hash"].dropna().astype(str))
        | set(p1_tr["canonical_graph_hash"].dropna().astype(str))
    )

    # 2. Build CSD-wide refcode-family ground-truth lookup for cross-validation:
    #    - Which unseen families have >=2 entries (possible polymorphs/VT) OR have a DISORDERED sibling in CSD!
    ord_df = pq.read_table("/data/disorderGNN/phase2/csd_scan/ordered_pool_meta.parquet").to_pandas()
    mc_df = pq.read_table("/data/disorderGNN/phase2/csd_scan/multicomp_and_dis_index.parquet").to_pandas()
    dis_fams_in_csd = set(mc_df[mc_df["has_disorder"]]["refcode_family"].astype(str))
    fam_counts_ord = ord_df["refcode_family"].value_counts().to_dict()

    # Sample `n_screen` unique-family, strictly unseen, clean ORDERED single-component organic crystals!
    pool = ord_df[
        (ord_df["is_organic"]) & (~ord_df["has_metal"]) & (ord_df["n_comps"] == 1)
        & (ord_df["r_factor"] <= 6.0) & (ord_df["n_heavy"] >= 10) & (ord_df["n_heavy"] <= 55)
        & (~ord_df["refcode_family"].isin(excl_fams))
    ].copy()
    # Deduplicate to 1 lowest-T clean ordered crystal per unique refcode_family!
    pool["t_sort"] = pool["temperature_K"].fillna(295.0)
    pool = pool.sort_values(["t_sort", "r_factor"]).drop_duplicates("refcode_family", keep="first").reset_index(drop=True)
    rng = np.random.default_rng(2026)
    if len(pool) > args.n_screen:
        pick = rng.choice(len(pool), size=args.n_screen, replace=False)
        pool = pool.iloc[np.sort(pick)].reset_index(drop=True)
    refcodes = pool["refcode"].astype(str).tolist()
    fam_map = dict(zip(pool["refcode"].astype(str), pool["refcode_family"].astype(str)))
    print(f"[C05 Screening] Extracting {len(refcodes):,} unseen ordered organic CSD crystals across {args.workers} workers...", flush=True)

    # Parallel extraction in chunks
    chunks = [refcodes[i : i + 250] for i in range(0, len(refcodes), 250)]
    extracted = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for ci, res in enumerate(ex.map(_worker_extract_chunk, chunks)):
            extracted.extend(res)
            if (ci + 1) % 20 == 0 or (ci + 1) == len(chunks):
                print(f"  chunk {ci+1}/{len(chunks)} -> {len(extracted):,} valid ({time.time()-t0:.1f}s)", flush=True)

    # Filter strict zero WL-hash overlap with pretraining
    clean = []
    seen_wl = set()
    for it in extracted:
        wl = str(it["g"]["wl_hash"])
        if wl in excl_hashes or wl in seen_wl:
            continue
        seen_wl.add(wl)
        clean.append(it)
    print(f"[C05 Screening] Strict zero-overlap unique molecules ready for GPU LCE scoring: {len(clean):,}", flush=True)

    # Pack into in-memory CSR arrays & score with E9c AND E5!
    m26 = SourceFileLoader("m26", "/data/disorderGNN/26_build_p2c01_phase_transition_data.py").load_module()
    m35 = SourceFileLoader("m35", "/data/disorderGNN/35_eval_lce_c02_c04.py").load_module()

    graphs = [it["g"] for it in clean]
    tmp_npz = out_dir / "c05_screen_graphs_tmp.npz"
    m26.save_csr_graphs(tmp_npz, graphs)
    with np.load(tmp_npz, allow_pickle=False) as _z:
        g_csr = {k: _z[k] for k in _z.files}
    tmp_npz.unlink()  # remove multi-GB temp npz after loading to RAM

    # Score at FIXED T=200 K (pure structural LCE_struct — ZERO temperature shortcut!) AND experimental T
    temps_200 = np.full(len(clean), 200.0, dtype=np.float32)
    temps_exp = np.array([float(it["g"]["temp_K"]) for it in clean], dtype=np.float32)
    pre_root = Path("/data/disorderGNN/phase2/pretrained_models")
    score_models = [t for t in ["E9c", "E5"] if (pre_root / t / "seed_42/best_pretrained.pt").exists()]

    scores_dict = {}
    for tag in score_models:
        t_s = time.time()
        model, kind = m35.load_lce_model(tag, pre_root / tag / "seed_42/best_pretrained.pt", device)
        sc200 = m35.score_lce_dataset(model, kind, g_csr, temps_200, device, batch_size=64)
        sc_exp = m35.score_lce_dataset(model, kind, g_csr, temps_exp, device, batch_size=64)
        scores_dict[tag] = {**sc200, "lce_Texp": sc_exp["lce"]}
        print(f"  Scored {len(clean):,} crystals with {tag} (T=200K & T_exp) in {time.time()-t_s:.1f}s", flush=True)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Assemble screening dataframe + CSD literature / disordered-sibling cross-validation flags!
    rows = []
    for i, it in enumerate(clean):
        rc = it["refcode"]
        fam = fam_map[rc]
        g = it["g"]
        r = {
            "refcode": rc,
            "refcode_family": fam,
            "formula": it["formula"],
            "compound_name": it["compound_name"],
            "doi": it["doi"],
            "year": it["year"],
            "spacegroup": g["spacegroup"],
            "crystal_system": g["crystal_system"],
            "temp_K": float(g["temp_K"]),
            "r_factor": float(g["r_factor"]),
            "n_heavy": int(g["n_heavy"]),
            "n_rot": int(g["n_rot"]),
            "rot_per_heavy": float(g["rot_per_heavy"]),
            "sphericity": float(g["sphericity"]),
            "heavy_packing_frac": float(g["heavy_packing_frac"]),
            "free_vol_per_heavy": float(g["free_vol_per_heavy"]),
            "density_calc": float(g["density_calc"]),
            "has_poly_txt": bool(it["has_poly_txt"]),
            "has_pt_kw": bool(it["has_pt_kw"]),
            "polymorph_str": it["polymorph_str"],
            "n_ord_entries_in_fam": int(fam_counts_ord.get(fam, 1)),
            "has_disordered_sibling_in_csd": bool(fam in dis_fams_in_csd),
        }
        for tag in score_models:
            r[f"{tag}_lce"] = round(float(scores_dict[tag]["lce"][i]), 5)
            r[f"{tag}_lce_Texp"] = round(float(scores_dict[tag]["lce_Texp"][i]), 5)
            r[f"{tag}_lce_sd"] = round(float(scores_dict[tag]["lce_sd"][i]), 5)
            r[f"{tag}_loc_mean"] = round(float(scores_dict[tag]["loc_mean"][i]), 5)
            r[f"{tag}_cov_tr_mean"] = round(float(scores_dict[tag]["cov_tr_mean"][i]), 5)
        rows.append(r)

    df_scr = pd.DataFrame(rows)
    primary_tag = "E5" if "E5" in score_models else score_models[0]
    df_scr = df_scr.sort_values(f"{primary_tag}_lce", ascending=False).reset_index(drop=True)
    df_scr["rank_lce"] = np.arange(1, len(df_scr) + 1)

    # Freeze full screening index & Top-500 candidate table!
    pq.write_table(pa.Table.from_pandas(df_scr, preserve_index=False), out_dir / "c05_csd_screen_full.parquet")
    top500 = df_scr.head(500).copy()
    pq.write_table(pa.Table.from_pandas(top500, preserve_index=False), out_dir / "c05_frozen_top500_candidates.parquet")
    top500.head(100).to_csv(out_dir / "c05_frozen_top100_candidates.csv", index=False)

    # Cross-validation enrichment analysis across Top-1%, Top-5%, Top-10% vs Bottom-50%!
    audit = {"n_screened_zero_overlap": len(df_scr), "primary_model": primary_tag, "enrichment": {}}
    for tag in score_models:
        sc = df_scr[f"{tag}_lce"].to_numpy()
        order = np.argsort(-sc)
        n = len(df_scr)
        k1, k5, k10 = max(1, n // 100), max(1, n // 20), max(1, n // 10)
        bot50 = order[n // 2 :]
        tag_e = {}
        for flag in ("has_disordered_sibling_in_csd", "has_pt_kw", "has_poly_txt"):
            y = df_scr[flag].to_numpy(dtype=int)
            base = float(np.mean(y))
            tag_e[flag] = {
                "n_pos": int(y.sum()),
                "base_rate": round(base, 4),
                "auroc": round(float(roc_auc_score(y, sc)), 4) if 0 < y.sum() < n else None,
                "top1pct_rate": round(float(np.mean(y[order[:k1]])), 4),
                "top1pct_EF": round(float(np.mean(y[order[:k1]]) / max(base, 1e-9)), 2),
                "top5pct_rate": round(float(np.mean(y[order[:k5]])), 4),
                "top5pct_EF": round(float(np.mean(y[order[:k5]]) / max(base, 1e-9)), 2),
                "top10pct_EF": round(float(np.mean(y[order[:k10]]) / max(base, 1e-9)), 2),
                "bot50pct_rate": round(float(np.mean(y[bot50])), 4),
            }
        # Compare against sphericity & free_vol_per_heavy on the EXACT same 25k unseen CSD pool!
        audit["enrichment"][tag] = tag_e

    for bfeat in ("sphericity", "free_vol_per_heavy", "rot_per_heavy"):
        sc = df_scr[bfeat].to_numpy()
        valid = np.isfinite(sc)
        audit["enrichment"][f"baseline_{bfeat}"] = {
            flag: round(float(roc_auc_score(df_scr[flag].to_numpy(int)[valid], sc[valid])), 4)
            for flag in ("has_disordered_sibling_in_csd", "has_pt_kw", "has_poly_txt")
        }

    # Check where PUmolecules Confirmed Positives & C02_CSD_PT fall in the 25k CSD LCE distribution!
    for ext_name, ext_p in [
        ("PU_9_confirmed_pos", out_dir / "pu_confirmed_pos_scored.parquet"),
        ("C02_CSD_PT_pos", out_dir / "c02_csd_pt_scored.parquet"),
    ]:
        if ext_p.exists():
            edf = pq.read_table(ext_p).to_pandas()
            if "is_pt" in edf.columns:
                edf = edf[edf["is_pt"] == 1]
            if f"{primary_tag}_lce" in edf.columns and len(edf):
                bg = df_scr[f"{primary_tag}_lce"].to_numpy()
                pcts = [float(np.mean(bg <= v) * 100.0) for v in edf[f"{primary_tag}_lce"].to_numpy()]
                audit[f"{ext_name}_percentile_in_25k_CSD"] = {
                    "n": len(edf),
                    "median_pct": round(float(np.median(pcts)), 1),
                    "frac_in_top20pct": round(float(np.mean(np.array(pcts) >= 80.0)), 3),
                    "frac_in_top10pct": round(float(np.mean(np.array(pcts) >= 90.0)), 3),
                }

    audit["elapsed_seconds"] = round(time.time() - t0, 2)
    with open(out_dir / "c05_screening_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    print("\n=== C05 HIGH-THROUGHPUT CSD SCREENING COMPLETE ===", flush=True)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
