#!/usr/bin/env python3
"""
Step 2: Local Original CIF Repository Audit with Gemmi (02_audit_local_cifs.py)

Audits local CIF directories on disk to determine:
  1. Provenance (author/COD original CIF vs SHELXL lab CIF vs CCDC-exported vs stripped)
  2. Presence of key IUCr disorder fields:
     _atom_site_label, _atom_site_type_symbol, _atom_site_fract_x/y/z,
     _atom_site_occupancy, _atom_site_disorder_assembly, _atom_site_disorder_group,
     _atom_site_U_iso_or_equiv, _diffrn_ambient_temperature
  3. Crystallographic disorder structure (assemblies, positive vs negative groups,
     occupancy sums, experimental occupancy ESDs, heavy-atom stoichiometry match)

Outputs:
  - local_cif_disorder_audit.csv    (all disordered CIFs found in primary original repo + lab scan)
  - local_cif_audit_summary.json    (repo-by-repo comparison & detailed breakdown)
"""

import argparse
import csv
import json
import math
import os
import re
import time
from collections import Counter, defaultdict
from multiprocessing import get_context
from pathlib import Path

import gemmi

ESD_RE = re.compile(r"\(\d+\)\s*$")
NUM_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")
ELEM_RE = re.compile(r"^([A-Z][a-z]?)")

METALS = {
    "Li", "Be", "Na", "Mg", "Al", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe",
    "Co", "Ni", "Cu", "Zn", "Ga", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru",
    "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm",
    "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W",
    "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "Fr", "Ra", "Ac",
    "Th", "Pa", "U", "Np", "Pu", "Am", "Cm",
}

CSV_FIELDS = [
    "repo",
    "cif_id",
    "cif_path",
    "provenance",
    "cod_id",
    "ccdc_depnum",
    "doi",
    "formula_sum",
    "temperature_K",
    "r_factor_gt",
    "n_sites",
    "has_disorder_group_tag",
    "has_disorder_assembly_tag",
    "has_u_iso",
    "has_occ_esd",
    "has_negative_group",
    "has_untagged_partial_occ",
    "n_assemblies",
    "n_groups",
    "all_asm_heavy_stoich_match",
    "any_asm_heavy_stoich_match",
    "all_asm_occ_near_1",
    "has_disordered_metal",
    "has_non_degenerate_occ",
    "v1_cif_candidate",
    "assemblies_json",
]


def parse_cif_float(val):
    if val is None:
        return None
    s = str(val).strip()
    if not s or s in (".", "?"):
        return None
    try:
        x = gemmi.cif.as_number(s)
        if math.isnan(x) or math.isinf(x):
            return None
        return float(x)
    except Exception:
        m = NUM_RE.search(s)
        if m:
            try:
                return float(m.group(0))
            except ValueError:
                return None
        return None


def clean_str(val):
    if val is None:
        return ""
    s = gemmi.cif.as_string(val).strip()
    return "" if s in (".", "?") else s


def normalize_elem(sym):
    s = clean_str(sym)
    if not s:
        return ""
    m = ELEM_RE.match(s)
    if m:
        return m.group(1)
    # Fallback for uppercase like CL -> Cl
    letters = re.sub(r"[^A-Za-z]", "", s)
    if not letters:
        return ""
    return letters[0].upper() + letters[1:].lower()


def detect_provenance(path_str, header_text):
    hl = header_text.lower()
    if "crystallography open database" in hl or "svn://www.crystallography.net/cod" in hl:
        return "cod_original"
    if "cambridge crystallographic data centre" in hl or "cambridge structural database" in hl:
        return "ccdc_exported"
    if "shelxl" in hl or "olex2" in hl or "_shelx_" in hl or "bruker" in hl:
        return "shelxl_or_lab_raw"
    if header_text.lstrip().startswith("data_\n") or header_text.lstrip().startswith("data_\r"):
        return "stripped_minimal"
    return "other"


def parse_single_cif(repo_name, path_str):
    rec = {
        "repo": repo_name,
        "cif_id": Path(path_str).stem,
        "cif_path": path_str,
        "provenance": "unknown",
        "cod_id": "",
        "ccdc_depnum": "",
        "doi": "",
        "formula_sum": "",
        "temperature_K": "",
        "r_factor_gt": "",
        "n_sites": 0,
        "has_disorder_group_tag": False,
        "has_disorder_assembly_tag": False,
        "has_u_iso": False,
        "has_occ_esd": False,
        "has_negative_group": False,
        "has_untagged_partial_occ": False,
        "n_assemblies": 0,
        "n_groups": 0,
        "all_asm_heavy_stoich_match": False,
        "any_asm_heavy_stoich_match": False,
        "all_asm_occ_near_1": False,
        "has_disordered_metal": False,
        "has_non_degenerate_occ": False,
        "v1_cif_candidate": False,
        "assemblies_json": "",
        "_parse_error": False,
        "_has_explicit_disorder": False,
        "_has_any_partial_occ": False,
        "_has_temp": False,
        "_has_coords": False,
        "_has_aniso": False,
    }
    try:
        with open(path_str, "rb") as fh:
            head_bytes = fh.read(1500)
        rec["provenance"] = detect_provenance(path_str, head_bytes.decode("latin-1", errors="ignore"))

        doc = gemmi.cif.read_file(path_str)
        if len(doc) == 0:
            rec["_parse_error"] = True
            return rec
        # Pick first block that has _atom_site_label
        blk = None
        for b in doc:
            if b.find_loop("_atom_site_label"):
                blk = b
                break
        if blk is None:
            blk = doc[0]

        rec["cod_id"] = clean_str(blk.find_value("_cod_database_code")) or clean_str(blk.find_value("_database_code_cod"))
        rec["ccdc_depnum"] = clean_str(blk.find_value("_database_code_depnum_ccdc_archive"))
        rec["doi"] = clean_str(blk.find_value("_journal_paper_doi"))
        rec["formula_sum"] = clean_str(blk.find_value("_chemical_formula_sum"))

        temp = parse_cif_float(blk.find_value("_diffrn_ambient_temperature"))
        if temp is None:
            temp = parse_cif_float(blk.find_value("_cell_measurement_temperature"))
        if temp is not None:
            rec["temperature_K"] = round(temp, 2)
            rec["_has_temp"] = True

        rf = parse_cif_float(blk.find_value("_refine_ls_R_factor_gt"))
        if rf is None:
            rf = parse_cif_float(blk.find_value("_refine_ls_R_factor_all"))
        if rf is not None:
            rec["r_factor_gt"] = round(rf, 5)

        rec["_has_aniso"] = bool(blk.find_loop("_atom_site_aniso_label"))

        tbl = blk.find(
            "_atom_site_",
            [
                "label",
                "?type_symbol",
                "?fract_x",
                "?fract_y",
                "?fract_z",
                "?occupancy",
                "?disorder_assembly",
                "?disorder_group",
                "?U_iso_or_equiv",
            ],
        )
        if not tbl:
            return rec

        rec["n_sites"] = len(tbl)
        rec["_has_coords"] = tbl.has_column(2) and tbl.has_column(3) and tbl.has_column(4)
        rec["has_u_iso"] = tbl.has_column(8)
        rec["has_disorder_assembly_tag"] = tbl.has_column(6)
        rec["has_disorder_group_tag"] = tbl.has_column(7)

        asm_groups = defaultdict(lambda: defaultdict(list))
        has_neg = False
        has_occ_esd = False
        has_untagged_partial = False
        has_any_partial = False

        for row in tbl:
            label = clean_str(row[0])
            elem = normalize_elem(row[1]) if row.has(1) else normalize_elem(label)
            occ_raw = row[5].strip() if row.has(5) else ""
            occ = parse_cif_float(occ_raw) if occ_raw else 1.0
            if occ is None:
                occ = 1.0
            if occ_raw and ESD_RE.search(occ_raw):
                has_occ_esd = True

            da = clean_str(row[6]) if row.has(6) else ""
            dg = clean_str(row[7]) if row.has(7) else ""

            is_partial = (0.0 < occ < 0.999)
            if is_partial:
                has_any_partial = True

            if dg and dg != "0":
                if dg.startswith("-"):
                    has_neg = True
                asm_key = da if da else "DEFAULT"
                asm_groups[asm_key][dg].append((label, elem, occ))
            elif is_partial:
                has_untagged_partial = True

        rec["has_negative_group"] = has_neg
        rec["has_occ_esd"] = has_occ_esd
        rec["has_untagged_partial_occ"] = has_untagged_partial
        rec["_has_any_partial_occ"] = has_any_partial

        if not asm_groups:
            return rec

        rec["_has_explicit_disorder"] = True
        assemblies_summary = []
        total_groups = 0
        all_heavy_match = True
        any_heavy_match = False
        all_occ_near_1 = True
        has_metal = False
        has_non_degen = False

        for asm_id, grp_map in sorted(asm_groups.items()):
            grp_list = []
            for grp_id, atom_tuples in sorted(grp_map.items()):
                elems = Counter(e for _, e, _ in atom_tuples)
                heavy = Counter(e for _, e, _ in atom_tuples if e not in ("H", "D"))
                if any(e in METALS for e in heavy):
                    has_metal = True
                occs = [o for _, _, o in atom_tuples]
                mean_occ = sum(occs) / len(occs) if occs else None
                grp_list.append(
                    {
                        "group_id": grp_id,
                        "n_atoms": len(atom_tuples),
                        "n_heavy": sum(heavy.values()),
                        "occ_mean": round(mean_occ, 5) if mean_occ is not None else None,
                        "occ_min": round(min(occs), 5) if occs else None,
                        "occ_max": round(max(occs), 5) if occs else None,
                        "heavy_elements": dict(sorted(heavy.items())),
                        "elements": dict(sorted(elems.items())),
                        "sample_labels": [lbl for lbl, _, _ in atom_tuples[:6]],
                    }
                )
                total_groups += 1

            occ_vals = [g["occ_mean"] for g in grp_list if g["occ_mean"] is not None]
            occ_sum = round(sum(occ_vals), 5) if occ_vals else None
            if occ_sum is None or not (0.95 <= occ_sum <= 1.05):
                all_occ_near_1 = False
            if len(occ_vals) >= 2 and (max(occ_vals) - min(occ_vals) > 0.02):
                has_non_degen = True

            heavy_dicts = [g["heavy_elements"] for g in grp_list]
            if (
                len(grp_list) >= 2
                and all(g["n_heavy"] > 0 for g in grp_list)
                and all(d == heavy_dicts[0] for d in heavy_dicts[1:])
            ):
                any_heavy_match = True
            else:
                all_heavy_match = False

            assemblies_summary.append(
                {
                    "assembly_id": asm_id,
                    "n_groups": len(grp_list),
                    "occ_sum": occ_sum,
                    "groups": grp_list,
                }
            )

        rec["n_assemblies"] = len(assemblies_summary)
        rec["n_groups"] = total_groups
        rec["all_asm_heavy_stoich_match"] = all_heavy_match
        rec["any_asm_heavy_stoich_match"] = any_heavy_match
        rec["all_asm_occ_near_1"] = all_occ_near_1
        rec["has_disordered_metal"] = has_metal
        rec["has_non_degenerate_occ"] = has_non_degen
        rec["v1_cif_candidate"] = bool(
            rec["_has_coords"]
            and not has_neg
            and all_heavy_match
            and all_occ_near_1
            and not has_metal
        )
        rec["assemblies_json"] = json.dumps(assemblies_summary, separators=(",", ":"))
        return rec
    except Exception:
        rec["_parse_error"] = True
        return rec


def worker_chunk(args):
    repo_name, paths = args
    return [parse_single_cif(repo_name, p) for p in paths]


def scan_repo(repo_name, root_dir, workers=32, max_files=None):
    t0 = time.time()
    paths = sorted(str(p) for p in Path(root_dir).rglob("*.cif"))
    total_on_disk = len(paths)
    sampled = False
    if max_files is not None and len(paths) > max_files:
        import random
        paths = sorted(random.Random(42).sample(paths, max_files))
        sampled = True

    if not paths:
        return {"repo": repo_name, "root": str(root_dir), "total_on_disk": 0}, []

    chunk_size = max(1, math.ceil(len(paths) / (workers * 4)))
    chunks = [(repo_name, paths[i : i + chunk_size]) for i in range(0, len(paths), chunk_size)]

    results = []
    if workers <= 1 or len(paths) < 50:
        for ch in chunks:
            results.extend(worker_chunk(ch))
    else:
        with get_context("spawn").Pool(processes=workers) as pool:
            for res in pool.imap(worker_chunk, chunks):
                results.extend(res)

    elapsed = time.time() - t0
    n = len(results)
    prov = Counter(r["provenance"] for r in results)
    n_err = sum(1 for r in results if r["_parse_error"])
    n_dg_col = sum(1 for r in results if r["has_disorder_group_tag"])
    n_da_col = sum(1 for r in results if r["has_disorder_assembly_tag"])
    n_explicit = sum(1 for r in results if r["_has_explicit_disorder"])
    n_neg = sum(1 for r in results if r["has_negative_group"])
    n_untagged_partial = sum(1 for r in results if r["has_untagged_partial_occ"])
    n_any_partial = sum(1 for r in results if r["_has_any_partial_occ"])
    n_uiso = sum(1 for r in results if r["has_u_iso"])
    n_aniso = sum(1 for r in results if r["_has_aniso"])
    n_temp = sum(1 for r in results if r["_has_temp"])
    n_occ_esd = sum(1 for r in results if r["has_occ_esd"])
    n_all_heavy = sum(1 for r in results if r["all_asm_heavy_stoich_match"])
    n_any_heavy = sum(1 for r in results if r["any_asm_heavy_stoich_match"])
    n_occ1 = sum(1 for r in results if r["_has_explicit_disorder"] and r["all_asm_occ_near_1"])
    n_v1 = sum(1 for r in results if r["v1_cif_candidate"])
    n_v1_non_degen = sum(1 for r in results if r["v1_cif_candidate"] and r["has_non_degenerate_occ"])
    n_v1_with_temp = sum(1 for r in results if r["v1_cif_candidate"] and r["_has_temp"])
    n_v1_with_esd = sum(1 for r in results if r["v1_cif_candidate"] and r["has_occ_esd"])
    n_v1_with_ccdc = sum(1 for r in results if r["v1_cif_candidate"] and r["ccdc_depnum"])
    n_v1_with_doi = sum(1 for r in results if r["v1_cif_candidate"] and r["doi"])

    # Also check how many explicit disorder CIFs have disorder WITHOUT metal check (organometallic V1!)
    n_v1_incl_metal = sum(
        1
        for r in results
        if r["_has_coords"]
        and r["_has_explicit_disorder"]
        and not r["has_negative_group"]
        and r["all_asm_heavy_stoich_match"]
        and r["all_asm_occ_near_1"]
    )

    summary = {
        "repo": repo_name,
        "root": str(root_dir),
        "total_on_disk": total_on_disk,
        "scanned": n,
        "sampled": sampled,
        "elapsed_seconds": round(elapsed, 2),
        "parse_errors": n_err,
        "provenance_counts": dict(prov),
        "field_availability": {
            "has_disorder_group_column": n_dg_col,
            "has_disorder_assembly_column": n_da_col,
            "has_u_iso_column": n_uiso,
            "has_aniso_adp_loop": n_aniso,
            "has_temperature": n_temp,
            "has_occupancy_esd": n_occ_esd,
        },
        "disorder_counts": {
            "explicit_disorder_group_entries": n_explicit,
            "explicit_disorder_pct": round(100.0 * n_explicit / max(1, n), 2),
            "any_partial_occupancy_entries": n_any_partial,
            "untagged_partial_occupancy_entries": n_untagged_partial,
            "has_negative_group_special_pos": n_neg,
            "all_asm_heavy_stoich_match": n_all_heavy,
            "any_asm_heavy_stoich_match": n_any_heavy,
            "explicit_and_all_asm_occ_near_1": n_occ1,
            "v1_candidate_incl_metal_disordered": n_v1_incl_metal,
            "v1_candidate_nonmetal_disordered": n_v1,
            "v1_candidate_non_degenerate_occ": n_v1_non_degen,
            "v1_candidate_with_temp": n_v1_with_temp,
            "v1_candidate_with_occ_esd": n_v1_with_esd,
            "v1_candidate_with_doi": n_v1_with_doi,
            "v1_candidate_with_ccdc_depnum": n_v1_with_ccdc,
        },
        "example_v1_cifs": [r["cif_id"] for r in results if r["v1_cif_candidate"]][:10],
    }

    explicit_rows = [
        {k: r[k] for k in CSV_FIELDS}
        for r in results
        if r["_has_explicit_disorder"]
    ]
    print(
        f"[{repo_name}] scanned={n:,}/{total_on_disk:,} in {elapsed:.1f}s | "
        f"explicit_disorder={n_explicit:,} ({summary['disorder_counts']['explicit_disorder_pct']}%) | "
        f"v1_nonmetal={n_v1:,} (incl_metal={n_v1_incl_metal:,}, non_degen={n_v1_non_degen:,})"
    )
    return summary, explicit_rows


def main():
    parser = argparse.ArgumentParser(description="Audit local CIF repositories with Gemmi.")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--out-dir", default=".")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    repos = [
        ("cod_58k_original", "/data/RefrActor_Pro/data/cif_files", None),
        ("lab_raw_disorder_scan", "/data/RefrActor_Pro/data/disorder_scan", None),
        ("coordrep_cod_cif", "/data/CoordRep/CoordSMILES/data/cod_cif", 2000),
        ("ccdc_clean10k_exported", "/data/RefrActor_Pro/CrystalPosterior/data/cifs", 2000),
        ("preprocessing_downloaded", "/data/preprocessing/downloaded_cifs", None),
        ("preprocessing_hkl_embedded", "/data/preprocessing/hkl_embedded_cifs", None),
    ]

    all_summaries = {}
    all_explicit_rows = []
    t0 = time.time()

    for repo_name, root, max_files in repos:
        if not Path(root).exists():
            all_summaries[repo_name] = {"repo": repo_name, "root": root, "missing": True}
            continue
        summary, explicit_rows = scan_repo(repo_name, root, workers=args.workers, max_files=max_files)
        all_summaries[repo_name] = summary
        all_explicit_rows.extend(explicit_rows)

    csv_path = out_dir / "local_cif_disorder_audit.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(all_explicit_rows)

    summary_out = {
        "gemmi_version": gemmi.__version__,
        "total_elapsed_seconds": round(time.time() - t0, 2),
        "total_explicit_disorder_cifs_written": len(all_explicit_rows),
        "repositories": all_summaries,
    }
    json_path = out_dir / "local_cif_audit_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary_out, f, indent=2, ensure_ascii=False)

    print(f"\n[02_audit_local_cifs] Done in {time.time() - t0:.1f}s")
    print(f"  CSV : {csv_path} ({len(all_explicit_rows):,} disordered CIF rows)")
    print(f"  JSON: {json_path}")


if __name__ == "__main__":
    main()
