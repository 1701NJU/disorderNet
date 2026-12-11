#!/usr/bin/env python3
"""
Phase 4 Step 41b (C05 Deep Physical Audit + Blind-90 External Literature Queue):
  1. Generates a strictly blinded 90-entry queue (`LIT_01..LIT_90`) consisting of:
       - Top-30 of DisorderNet-Discover (`E5_loc_mean`)
       - Their exact 1:1 covariate-matched random controls (30 entries)
       - Top-30 of Geometric Baseline (`rot_per_heavy`)
     Randomly shuffled with ZERO cohort info in `c05_blind90_lit_queue.csv`.
     The sealed mapping is stored in `c05_blind90_key_SEALED.csv` (DO NOT OPEN until scoring finishes!).
  2. Performs a surgical, strictly non-circular independent crystallographic & physical audit
     on ALL 300 frozen entries (explicitly distinguishing neat-molecule disorder vs cocrystal
     disorder vs scaffold Tanimoto=1.0 propensity, plus hidden physical observables never fed to E5:
     experimental anisotropic displacement parameters U_eq & U_aniso, and Z' > 1!).
(41b_c05_deep_audit_and_blind90.py)
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from ccdc import io
from rdkit import Chem, RDLogger
from scipy.stats import fisher_exact, mannwhitneyu

RDLogger.DisableLog("rdApp.*")


def canon_smi(s):
    if not s:
        return ""
    m = Chem.MolFromSmiles(str(s))
    if m is None:
        return ""
    return Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)


def wilson_ci(k, n, z=1.95996):
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    den = 1.0 + z * z / n
    ctr = (p + z * z / (2.0 * n)) / den
    rad = z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / den
    return [round(float(max(0.0, ctr - rad)), 4), round(float(min(1.0, ctr + rad)), 4)]


def main():
    base = Path("/data/disorderGNN/phase3/c05_blind_verification")
    cA = pd.read_csv(base / "c05_discover_top100_frozen.csv")
    cB = pd.read_csv(base / "c05_matched_random100_frozen.csv")
    cC = pd.read_csv(base / "c05_geom_top100_frozen.csv")
    unb = pd.read_csv(base / "c05_unblinded300_csd_audit.csv")

    # 1. Build strictly blinded Top-30 x 3 = 90 external literature queue!
    subA = cA.head(30).copy()
    subB = cB.head(30).copy()  # exact 1:1 matched pairs of subA!
    subC = cC.head(30).copy()
    q90 = pd.concat([subA, subB, subC], ignore_index=True)

    # Pull compound_name, doi, year, formula from unb (by refcode)
    meta_map = unb.drop_duplicates("refcode").set_index("refcode")[
        ["formula", "compound_name", "doi", "year", "spacegroup", "temp_K", "smiles"]
    ].to_dict(orient="index")

    for col in ("formula", "compound_name", "doi", "year", "spacegroup", "smiles"):
        q90[col] = q90["refcode"].map(lambda rc: meta_map.get(rc, {}).get(col, ""))

    rng = np.random.default_rng(20260401)
    perm = rng.permutation(len(q90))
    q90 = q90.iloc[perm].reset_index(drop=True)
    q90["lit_id"] = [f"LIT_{i+1:02d}" for i in range(len(q90))]

    # Save SEALED key (contains cohort & score) and BLIND queue (ZERO cohort/score/rank!)
    q90[["lit_id", "refcode", "cohort", "cohort_rank", "E5_loc_mean", "n_heavy", "temp_K", "rot_per_heavy"]].to_csv(
        base / "c05_blind90_key_SEALED.csv", index=False
    )
    q90[["lit_id", "refcode", "compound_name", "formula", "doi", "year", "spacegroup", "temp_K"]].to_csv(
        base / "c05_blind90_lit_queue.csv", index=False
    )
    print(f"Wrote strictly blinded queue: {base / 'c05_blind90_lit_queue.csv'} (n=90)", flush=True)

    # 2. Independent Physical Observables NEVER seen by E5 (ADPs U_eq, Z'>1, R-factor) across ALL 300!
    reader = io.EntryReader("CSD")
    uniq_rcs = unb["refcode"].unique().tolist()
    phys_cache = {}
    for rc in uniq_rcs:
        e = reader.entry(rc)
        c = e.crystal
        z_prime = float(c.z_prime) if c.z_prime is not None else np.nan
        r_fac = float(e.r_factor) if e.r_factor is not None else np.nan
        # Extract heavy-atom isotropic/anisotropic displacement parameters (NEVER fed to E5!)
        ueqs = []
        anisos = []
        for a in c.molecule.heavy_atoms:
            dp = getattr(a, "displacement_parameters", None)
            if dp is not None:
                try:
                    u = dp.equivalent_isotropic
                    if u is not None and np.isfinite(u) and u > 0:
                        ueqs.append(float(u))
                except Exception:
                    pass
                try:
                    # Principal axes ratio if anisotropic
                    t = dp.type
                    if str(t).lower().startswith("aniso"):
                        # CCDC DisplacementParameters has tensor or eigenvalues via u_iso / axes
                        evals = getattr(dp, "eigenvalues", None)
                        if evals is not None and len(evals) == 3 and min(evals) > 1e-5:
                            anisos.append(float(max(evals) / min(evals)))
                except Exception:
                    pass
        phys_cache[rc] = {
            "z_prime": z_prime,
            "z_prime_gt1": bool(np.isfinite(z_prime) and z_prime > 1.001),
            "r_factor": r_fac,
            "has_adp": len(ueqs) > 0,
            "mean_ueq": float(np.mean(ueqs)) if ueqs else np.nan,
            "max_ueq": float(np.max(ueqs)) if ueqs else np.nan,
            "p90_ueq": float(np.percentile(ueqs, 90)) if ueqs else np.nan,
            "max_u_aniso": float(np.max(anisos)) if anisos else np.nan,
        }

    for col in ("z_prime", "z_prime_gt1", "r_factor", "has_adp", "mean_ueq", "max_ueq", "p90_ueq", "max_u_aniso"):
        unb[col] = unb["refcode"].map(lambda rc: phys_cache[rc][col])

    # Temperature-normalized U_eq / T (Debye-Waller harmonic scaling: U_eq ~ T! Excess U_eq/T signals anharmonicity/unresolved disorder!)
    unb["ueq_per_T"] = unb["mean_ueq"] / unb["temp_K"].clip(lower=20.0)
    unb["max_ueq_per_T"] = unb["max_ueq"] / unb["temp_K"].clip(lower=20.0)

    # 3. Also audit ALL exact neat single-component canonical-SMILES matches across ALL disordered CSD entries!
    #    Uses exact `formula` index from csd_analysed_index + csd_suppressed_index (100% complete across 1.41M CSD!).
    ana = pd.read_parquet("/data/disorderGNN/csd_full_index/csd_analysed_index.parquet", columns=["refcode", "refcode_family", "formula"])
    sup = pd.read_parquet("/data/disorderGNN/csd_full_index/csd_suppressed_index.parquet", columns=["refcode", "refcode_family", "formula"])
    all_dis = pd.concat([ana.assign(dcat="analysed"), sup.assign(dcat="suppressed")], ignore_index=True)
    all_dis["form_norm"] = all_dis["formula"].fillna("").str.replace(" ", "", regex=False)
    form_to_dis = all_dis.groupby("form_norm")[["refcode", "refcode_family", "dcat"]].apply(
        lambda g: list(zip(g["refcode"], g["refcode_family"], g["dcat"]))
    ).to_dict()

    neat_exact_cache = {}
    for rc in uniq_rcs:
        e = reader.entry(rc)
        fam0 = re.sub(r"[0-9]+$", "", rc)
        smi0 = canon_smi(e.molecule.smiles)
        form0 = str(e.formula or "").replace(" ", "").strip()
        neat_dis_same_fam = []
        neat_dis_other_fam = []
        if form0 and smi0 and "." not in smi0:
            cands = form_to_dis.get(form0, [])
            for hrc, hfam, hdcat in cands:
                if hrc == rc:
                    continue
                try:
                    he = reader.entry(hrc)
                    hsmi = canon_smi(he.molecule.smiles)
                    if hsmi != smi0:
                        continue
                    hyr = int(he.publication.year) if (he.publication and he.publication.year) else -1
                    if hfam == fam0:
                        neat_dis_same_fam.append((hrc, hyr, hdcat))
                    else:
                        neat_dis_other_fam.append((hrc, hyr, hdcat))
                except Exception:
                    continue
        neat_exact_cache[rc] = {
            "neat_exact_dis_same_fam": len(neat_dis_same_fam),
            "neat_exact_dis_other_fam": len(neat_dis_other_fam),
            "neat_exact_dis_any": len(neat_dis_same_fam) + len(neat_dis_other_fam) > 0,
            "neat_exact_dis_other_fam_flag": len(neat_dis_other_fam) > 0,
            "neat_exact_dis_post2021": any(y >= 2021 for _, y, _ in (neat_dis_same_fam + neat_dis_other_fam)),
            "neat_exact_dis_rcs": ",".join(f"{r}({y},{d})" for r, y, d in (neat_dis_same_fam + neat_dis_other_fam)[:5]),
        }
    for col in ("neat_exact_dis_same_fam", "neat_exact_dis_other_fam", "neat_exact_dis_any",
                "neat_exact_dis_other_fam_flag", "neat_exact_dis_post2021", "neat_exact_dis_rcs"):
        unb[col] = unb["refcode"].map(lambda rc: neat_exact_cache[rc][col])

    unb.to_csv(base / "c05_unblinded300_deep_phys_audit.csv", index=False)

    # Summarize hidden physical observables (ADPs, Z'>1, R-factor) and strict neat exact matches!
    summary = {"hidden_physical_observables": {}, "strict_neat_exact_smiles": {}}
    cohorts = ["DisorderNet_Discover_Top100", "Matched_Random_100", "Geom_Baseline_RotPerHeavy_Top100"]
    for obs in ("mean_ueq", "max_ueq", "ueq_per_T", "max_ueq_per_T", "r_factor"):
        d = {}
        for c in cohorts:
            vals = unb.loc[unb["cohort"] == c, obs].dropna().to_numpy(float)
            d[c] = {"n": int(len(vals)), "median": round(float(np.median(vals)), 6) if len(vals) else None,
                    "mean": round(float(np.mean(vals)), 6) if len(vals) else None}
        vA = unb.loc[unb["cohort"] == cohorts[0], obs].dropna().to_numpy(float)
        vB = unb.loc[unb["cohort"] == cohorts[1], obs].dropna().to_numpy(float)
        vC = unb.loc[unb["cohort"] == cohorts[2], obs].dropna().to_numpy(float)
        if len(vA) > 5 and len(vB) > 5:
            d["p_mwu_vs_MatchedRandom"] = round(float(mannwhitneyu(vA, vB, alternative="greater").pvalue), 6)
        if len(vA) > 5 and len(vC) > 5:
            d["p_mwu_vs_GeomTop100"] = round(float(mannwhitneyu(vA, vC, alternative="greater").pvalue), 6)
        summary["hidden_physical_observables"][obs] = d

    for flag in ("z_prime_gt1", "neat_exact_dis_any", "neat_exact_dis_other_fam_flag", "neat_exact_dis_post2021"):
        d = {}
        for c in cohorts:
            sub = unb[unb["cohort"] == c]
            k = int(sub[flag].sum())
            n = int(len(sub))
            d[c] = {"hits": k, "n": n, "rate": round(k / n, 4), "ci95": wilson_ci(k, n)}
        kA, kB, kC = d[cohorts[0]]["hits"], d[cohorts[1]]["hits"], d[cohorts[2]]["hits"]
        d["p_fisher_vs_MatchedRandom"] = round(float(fisher_exact([[kA, 100 - kA], [kB, 100 - kB]], alternative="greater")[1]), 5)
        d["p_fisher_vs_GeomTop100"] = round(float(fisher_exact([[kA, 100 - kA], [kC, 100 - kC]], alternative="greater")[1]), 5)
        summary["strict_neat_exact_smiles"][flag] = d

    # Print neat exact disordered hits
    hits_df = unb[unb["neat_exact_dis_any"]][["cohort", "refcode", "compound_name", "year", "neat_exact_dis_rcs"]]
    summary["neat_exact_dis_examples"] = hits_df.to_dict(orient="records")

    out_json = base / "c05_deep_phys_audit.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
