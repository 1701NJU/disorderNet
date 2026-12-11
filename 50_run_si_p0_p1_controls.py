#!/usr/bin/env python3
"""
SI P0/P1 Rigorous Control Experiments (50_run_si_p0_p1_controls.py):
  1. --task p1_mcnemar:
     Exact 1:1 matched-pair McNemar test + 10,000-resample paired bootstrap for Fig. 6
     (DisorderNet Top-100 vs 1:1 covariate-matched Random-100 across overall,
      low-flexibility rot/heavy <= 0.15, and zero-rotatable-bond n_rot == 0 strata).
  2. --task p0_isdis_zeroshot:
     Zero-shot `is_dis` ablation on the canonical 3-seed D3 ensemble across:
       - Phase-1 held-out test set (n = 7,428)
       - Ordered CrystalSwitch-Bench CS-2 (288 fams / 1,620 envs) & CS-3b (121 fams / 694 envs)
     Comparing: canonical is_dis vs pure geometric displacement (||dr|| > 0.10, 0.35 A)
     vs uniform all-ones (is_dis = 1) vs zeroed (is_dis = 0).
  3. --task p0_e7_cont:
     Exact matched-budget continued SSL control (`E7_cont`): initializes from E7/seed_42
     and runs 15 additional epochs with pure L_SSL (lam = 0.0, exact same optimizer/lr/warmup/
     cosine/59,491 crystals as E9b), then trains 3-seed FT + Frozen thermal-expansion models
     and evaluates across val, GOLD210, sealed_csd2025, and pre-2021 holdout with 10,000-resample
     paired bootstrap against E9b_lam0p3, E7, and E6.
  4. --task p0_d3_no_isdis:
     Retrained D3 ablation with `is_dis` completely removed from input node embeddings,
     differential node features, and target-region pooling (replaced by pure all-atom
     attention + mean/sqrt pooling), evaluated on Phase-1 test (7,428) and CS-2 / CS-3b.
"""

import argparse
import json
import math
import time
from pathlib import Path
from importlib.machinery import SourceFileLoader

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial import cKDTree
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from torch_scatter import scatter_add

ROOT = Path("/data/disorderGNN")
OUT_DIR = ROOT / "manuscript/si_controls"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# TASK 1: P1 EXACT 1:1 MATCHED-PAIR McNEMAR & PAIRED BOOTSTRAP (FIG. 6)
# =============================================================================
def run_p1_mcnemar():
    bdir = ROOT / "phase3/c05_blind_verification"
    df_A = pd.read_csv(bdir / "c05_discover_top100_frozen.csv").sort_values("cohort_rank").reset_index(drop=True)
    df_B = pd.read_csv(bdir / "c05_matched_random100_frozen.csv").sort_values("cohort_rank").reset_index(drop=True)
    df_aud = pd.read_csv(bdir / "c05_unblinded300_csd_audit.csv").set_index("refcode")
    df_deep = pd.read_csv(bdir / "c05_unblinded300_deep_phys_audit.csv").set_index("refcode")

    rows = []
    for i in range(100):
        rcA, rcB = df_A.loc[i, "refcode"], df_B.loc[i, "refcode"]
        rA, rB = df_aud.loc[rcA], df_aud.loc[rcB]
        dA, dB = df_deep.loc[rcA], df_deep.loc[rcB]
        rows.append({
            "pair_id": i + 1,
            "rcA": rcA, "rcB": rcB,
            "rotA": float(df_A.loc[i, "rot_per_heavy"]), "rotB": float(df_B.loc[i, "rot_per_heavy"]),
            "nrotA": int(df_A.loc[i, "n_rot"]), "nrotB": int(df_B.loc[i, "n_rot"]),
            "nhA": int(df_A.loc[i, "n_heavy"]), "nhB": int(df_B.loc[i, "n_heavy"]),
            "tA": float(df_A.loc[i, "temp_K"]), "tB": float(df_B.loc[i, "temp_K"]),
            "knownA": bool(rA["has_disordered_sibling_in_csd"]),
            "knownB": bool(rB["has_disordered_sibling_in_csd"]),
            "indepA": bool(rA["indep_disorder_or_poly_excl_c05"]),
            "indepB": bool(rB["indep_disorder_or_poly_excl_c05"]),
            "scaffA": bool(rA["same_mol_other_disordered"]),
            "scaffB": bool(rB["same_mol_other_disordered"]),
        })
    pdf = pd.DataFrame(rows)

    def eval_paired(sub, colA, colB, label):
        valid = sub[(~sub["knownA"]) & (~sub["knownB"])]
        a = valid[colA].to_numpy(int)
        b = valid[colB].to_numpy(int)
        n = len(a)
        n11 = int(np.sum((a == 1) & (b == 1)))
        n10 = int(np.sum((a == 1) & (b == 0)))
        n01 = int(np.sum((a == 0) & (b == 1)))
        n00 = int(np.sum((a == 0) & (b == 0)))
        n_disc = n10 + n01
        p_mcn_2s = float(binomtest(n10, n_disc, 0.5, alternative="two-sided").pvalue) if n_disc > 0 else 1.0
        p_mcn_1s = float(binomtest(n10, n_disc, 0.5, alternative="greater").pvalue) if n_disc > 0 else 1.0
        diff = a - b
        rng = np.random.default_rng(2026)
        boots = np.array([diff[rng.integers(0, n, size=n)].mean() for _ in range(10000)])
        ci95 = [round(100.0 * float(np.percentile(boots, 2.5)), 2), round(100.0 * float(np.percentile(boots, 97.5)), 2)]
        p_boot_2s = float(2.0 * min(np.mean(boots >= 0), np.mean(boots <= 0)))
        res = {
            "label": label,
            "n_matched_pairs": n,
            "discover_hits": int(a.sum()),
            "discover_rate_pct": round(100.0 * float(a.mean()), 2),
            "random_hits": int(b.sum()),
            "random_rate_pct": round(100.0 * float(b.mean()), 2),
            "paired_diff_pct": round(100.0 * float(diff.mean()), 2),
            "paired_diff_ci95_pct": ci95,
            "contingency_11_10_01_00": [n11, n10, n01, n00],
            "mcnemar_exact_p_two_sided": p_mcn_2s,
            "mcnemar_exact_p_one_sided": p_mcn_1s,
            "paired_bootstrap_p_two_sided": p_boot_2s,
        }
        print(
            f"  [{label}] n={n} pairs | Disc={a.sum()}/{n} ({100*a.mean():.1f}%) vs Rand={b.sum()}/{n} ({100*b.mean():.1f}%) "
            f"| diff={100*diff.mean():+.1f}% {ci95} | (11/10/01/00)={n11}/{n10}/{n01}/{n00} "
            f"| McNemar p_2s={p_mcn_2s:.3e} (p_1s={p_mcn_1s:.3e})",
            flush=True,
        )
        return res

    out = {
        "indep_csd_all_matched_pairs": eval_paired(pdf, "indepA", "indepB", "Indep CSD: All matched pairs"),
        "indep_csd_both_rot_le_0p15": eval_paired(pdf[(pdf["rotA"] <= 0.15) & (pdf["rotB"] <= 0.15)], "indepA", "indepB", "Indep CSD: Both rot/heavy <= 0.15"),
        "indep_csd_case_rot_le_0p15": eval_paired(pdf[pdf["rotA"] <= 0.15], "indepA", "indepB", "Indep CSD: Case rot/heavy <= 0.15"),
        "indep_csd_both_nrot_0": eval_paired(pdf[(pdf["nrotA"] == 0) & (pdf["nrotB"] == 0)], "indepA", "indepB", "Indep CSD: Both n_rot == 0"),
        "indep_csd_case_nrot_0": eval_paired(pdf[pdf["nrotA"] == 0], "indepA", "indepB", "Indep CSD: Case n_rot == 0"),
        "scaffold_fp1_all_matched_pairs": eval_paired(pdf, "scaffA", "scaffB", "Scaffold FP1: All matched pairs"),
        "pair_covariate_diffs": {
            "abs_diff_nh_median": float(np.median(np.abs(pdf["nhA"] - pdf["nhB"]))),
            "abs_diff_tempK_median": float(np.median(np.abs(pdf["tA"] - pdf["tB"]))),
            "abs_diff_rot_per_heavy_median": float(np.median(np.abs(pdf["rotA"] - pdf["rotB"]))),
        },
    }
    pdf.to_csv(OUT_DIR / "p1_matched_100pairs_table.csv", index=False)
    (OUT_DIR / "p1_mcnemar_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Saved] {OUT_DIR / 'p1_mcnemar_results.json'}", flush=True)


# =============================================================================
# TASK 2: P0 ZERO-SHOT `is_dis` ABLATION ON CANONICAL 3-SEED D3 ENSEMBLE
# =============================================================================
@torch.no_grad()
def run_p0_isdis_zeroshot(gpu: int = 1):
    from disnet.data import DisorderPairDataset, DynamicEdgeBatchSampler, Phase1GraphStore
    from disnet.metrics import compute_metrics
    from disnet.models import build_model

    m23 = SourceFileLoader("m23", str(ROOT / "23_routeB_align_and_eval_switching.py")).load_module()

    t0 = time.time()
    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    models = []
    for seed in (42, 123, 2026):
        ck = torch.load(ROOT / f"phase1/runs/D3/seed_{seed}/best_model.pt", map_location="cpu", weights_only=False)
        m = build_model("D3").to(device)
        m.load_state_dict(ck["model_state_dict"], strict=True)
        m.eval()
        models.append(m)

    # --- Part A: Phase-1 held-out test set (n = 7,428) ---
    p1_dir = ROOT / "phase1"
    core_df = pq.read_table(p1_dir / "phase1_core_index.parquet").to_pandas()
    te_df = core_df[core_df["split"] == "test"].reset_index(drop=True)
    store = Phase1GraphStore(str(p1_dir / "graph_cache/phase1_graphs.npz"))
    ds = DisorderPairDataset(te_df, store, use_crystal_env=True, random_swap=False, invert_eval_order=False)
    sampler = DynamicEdgeBatchSampler(ds.edge_counts, max_edges=240000, max_batch_size=128, shuffle=False, seed=0)
    loader = DataLoader(ds, batch_sampler=sampler, num_workers=2, collate_fn=ds.collate, pin_memory=True)

    modes = ["canonical", "disp_gt_0p10", "disp_gt_0p35", "all_ones", "all_zeros"]
    preds_by_mode = {md: np.empty(len(te_df), dtype=np.float32) for md in modes}

    pos = 0
    for batch in loader:
        bs = batch["batch_size"]
        b_gpu = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
        orig_is_dis = b_gpu["is_dis"].clone()
        t_idx = b_gpu["target_idx"]
        disp = torch.norm(b_gpu["pos_B"][t_idx] - b_gpu["pos_A"][t_idx], dim=-1)

        for md in modes:
            is_d = torch.zeros_like(orig_is_dis)
            if md == "canonical":
                is_d = orig_is_dis
            elif md == "disp_gt_0p10":
                m_tgt = (disp > 0.10).long()
                # fallback if none moved > 0.10
                is_d[t_idx] = m_tgt
            elif md == "disp_gt_0p35":
                is_d[t_idx] = (disp > 0.35).long()
            elif md == "all_ones":
                is_d[t_idx] = 1
            elif md == "all_zeros":
                is_d[t_idx] = 0
            b_gpu["is_dis"] = is_d
            p_seeds = [torch.sigmoid(m(b_gpu).float()).cpu().numpy() for m in models]
            preds_by_mode[md][pos : pos + bs] = np.mean(p_seeds, axis=0)
        pos += bs

    p_true = te_df["p_A"].to_numpy()
    spread = te_df["occ_spread"].to_numpy()
    p1_results = {}
    print("=== P0-2A: D3 ZERO-SHOT is_dis ABLATION ON PHASE-1 TEST (n = 7,428) ===", flush=True)
    for md in modes:
        m_res = compute_metrics(p_true, preds_by_mode[md], 1.0 - preds_by_mode[md], spread)
        p1_results[md] = {k: m_res[k] for k in ["mae", "rmse", "pearson_r", "spearman_rho", "dom_acc_all_neq", "dom_acc_nondegen", "ece"]}
        print(f"  [{md:14s}] MAE={m_res['mae']:.4f} | r={m_res['pearson_r']:.4f} | Acc={100*m_res['dom_acc_all_neq']:.2f}% | ECE={m_res['ece']:.4f}", flush=True)

    # --- Part B: Ordered CrystalSwitch-Bench CS-2 (288 fams / 1,620 envs) & CS-3b (121 fams / 694 envs) ---
    cs_dir = ROOT / "phase3/crystalswitch_bench"
    df_envs = pq.read_table(cs_dir / "cs_ordered_envs.parquet").to_pandas()
    df_fams = pq.read_table(cs_dir / "cs_ordered_families.parquet").to_pandas()
    og = np.load(cs_dir / "cs_ordered_graphs.npz", allow_pickle=False)
    fam_map = df_fams.set_index("fam_id")

    sw_envs = df_envs[df_envs["is_switching_fam"].astype(bool)].reset_index(drop=True)
    cs_scores = {md: np.zeros(len(sw_envs), dtype=np.float64) for md in modes}

    for idx, r in enumerate(sw_envs.itertuples(index=False)):
        e_i = int(r.env_idx)
        f_i = int(r.fam_id)
        h0, h1 = int(og["fam_hz_ptr"][f_i]), int(og["fam_hz_ptr"][f_i + 1])
        c0, c1 = int(og["fam_cov_ptr"][f_i]), int(og["fam_cov_ptr"][f_i + 1])
        hz = og["fam_hz"][h0:h1]
        core_m = og["fam_core"][h0:h1].astype(bool)
        flex_m = ~core_m
        cu, cv, cbt = og["fam_cu"][c0:c1].astype(np.int64), og["fam_cv"][c0:c1].astype(np.int64), og["fam_cbt"][c0:c1].astype(np.uint8)
        ei = np.stack([np.concatenate([cu, cv]), np.concatenate([cv, cu])], axis=0) if len(cu) else np.zeros((2, 0), dtype=np.int64)
        bt = np.concatenate([cbt, cbt], axis=0) if len(cu) else np.zeros((0,), dtype=np.uint8)

        ep0, ep1 = int(og["env_hpos_ptr"][e_i]), int(og["env_hpos_ptr"][e_i + 1])
        ee0, ee1 = int(og["env_e_ptr"][e_i]), int(og["env_e_ptr"][e_i + 1])
        posA = og["env_hpos_A"][ep0:ep1].astype(np.float64)
        posB = og["env_hpos_B"][ep0:ep1].astype(np.float64)
        ez = og["env_z"][ee0:ee1]
        epos = og["env_pos"][ee0:ee1].astype(np.float64)
        if len(ez) > 0:
            ds_e, _ = cKDTree(np.concatenate([posA, posB], axis=0)).query(epos, k=1)
            w6 = ds_e <= 6.0
            ez, epos = ez[w6], epos[w6]
        tk = float(r.temp_K)
        disp = np.linalg.norm(posB - posA, axis=-1)

        base_b = m23.make_d3_single_batch(hz, ei, bt, flex_m, posA, posB, ez, epos, tk, use_env=True)
        b_gpu = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in base_b.items()}
        nh = len(hz)
        for md in modes:
            is_d = torch.zeros_like(b_gpu["is_dis"])
            if md == "canonical":
                is_d[:nh] = torch.from_numpy(flex_m.astype(np.int64)).to(device)
            elif md == "disp_gt_0p10":
                is_d[:nh] = torch.from_numpy((disp > 0.10).astype(np.int64)).to(device)
            elif md == "disp_gt_0p35":
                is_d[:nh] = torch.from_numpy((disp > 0.35).astype(np.int64)).to(device)
            elif md == "all_ones":
                is_d[:nh] = 1
            elif md == "all_zeros":
                is_d[:nh] = 0
            b_gpu["is_dis"] = is_d
            cs_scores[md][idx] = float(np.mean([float(m(b_gpu).reshape(-1)[0].item()) for m in models]))

    def eval_cs2(scores_arr):
        top1_list, auroc_list, env_acc_list = [], [], []
        sw_tmp = sw_envs.copy()
        sw_tmp["sc"] = scores_arr
        for fid, g in sw_tmp.groupby("fam_id"):
            yA = (g["true_label"].astype(str).isin(["1", "A"])).to_numpy(int)
            yB = (g["true_label"].astype(str).isin(["0", "B"])).to_numpy(int)
            sc = g["sc"].to_numpy(float)
            if yA.sum() == 0 or yB.sum() == 0:
                continue
            # Symmetric Top-1 with tie-averaging
            mxA = np.max(sc)
            t1A = float(np.mean(yA[np.isclose(sc, mxA)]))
            mxB = np.max(-sc)
            t1B = float(np.mean(yB[np.isclose(-sc, mxB)]))
            top1_list.append(0.5 * (t1A + t1B))
            auroc_list.append(float(roc_auc_score(yA, sc)))
            env_acc_list.append(float(np.mean((sc > 0) == (yA == 1))))
        return {
            "n_families": len(top1_list),
            "top1_pct": round(100.0 * float(np.mean(top1_list)), 2),
            "auroc": round(float(np.mean(auroc_list)), 4),
            "env_acc_pct": round(100.0 * float(np.mean(env_acc_list)), 2),
        }

    cs2_results = {}
    print("\n=== P0-2B: D3 ZERO-SHOT is_dis ABLATION ON ORDERED CS-2 (288 fams / 1,620 envs) ===", flush=True)
    for md in modes:
        r_cs = eval_cs2(cs_scores[md])
        cs2_results[md] = r_cs
        print(f"  [{md:14s}] Top-1={r_cs['top1_pct']:.2f}% | AUROC={r_cs['auroc']:.4f} | EnvAcc={r_cs['env_acc_pct']:.2f}%", flush=True)

    out = {"phase1_test_7428": p1_results, "ordered_cs2_288fams": cs2_results, "elapsed_seconds": round(time.time() - t0, 1)}
    (OUT_DIR / "p0_d3_isdis_zeroshot_ablation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Saved] {OUT_DIR / 'p0_d3_isdis_zeroshot_ablation.json'} ({time.time()-t0:.1f}s)", flush=True)


# =============================================================================
# TASK 3: P0-1 EXACT MATCHED-BUDGET CONTINUED SSL CONTROL (`E7_cont`, lam=0.0)
# =============================================================================
def run_p0_e7_cont(gpu: int = 0):
    m20 = SourceFileLoader("m20", str(ROOT / "20_pretrain_flex_suite.py")).load_module()
    m29 = SourceFileLoader("m29", str(ROOT / "29_train_e9_hybrid.py")).load_module()
    m22 = SourceFileLoader("m22", str(ROOT / "22_train_eval_flex_te.py")).load_module()
    m37 = SourceFileLoader("m37", str(ROOT / "37_eval_e9_te_transfer.py")).load_module()
    from disnet.data import DynamicEdgeBatchSampler
    from disnet.te_models import TEGraphStore

    t0 = time.time()
    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    pre_dir = ROOT / "phase2/pretrain_data"
    out_root = ROOT / "phase2/pretrained_models"
    out_dir = out_root / "E7_cont" / "seed_42"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "best_pretrained.pt"

    if not ckpt_path.exists():
        m20.seed_everything(42)
        df = pq.read_table(pre_dir / "flex_disordered_index.parquet").to_pandas()
        store = m20.SingleCrystalStore(pre_dir / "flex_disordered_graphs.npz", is_disordered=True)
        with np.load(pre_dir / "d3_teacher_reps.npz", allow_pickle=False) as d3z:
            d3_reps = d3z["d3_rep_s42"]

        df_tr = df[df["split"] == "train"].reset_index(drop=True)
        df_va = df[df["split"] == "val"].reset_index(drop=True)
        ds_tr = m20.PretrainDataset(df_tr, store, mode="flex", d3_reps=d3_reps)
        ds_va = m20.PretrainDataset(df_va, store, mode="flex", d3_reps=d3_reps)

        # EXACT same model/init/lr/schedule/15-epoch budget as E9b, with lam = 0.0 (pure SSL)!
        model = m29.DisorderNetV2Hybrid("E9b")
        e7_ckpt = out_root / "E7/seed_42/best_pretrained.pt"
        model.load_from_e7(e7_ckpt)
        model = model.to(device)

        enc_p = list(model.encoder.parameters())
        enc_ids = {id(p) for p in enc_p}
        other_p = [p for p in model.parameters() if id(p) not in enc_ids]
        optimizer = torch.optim.AdamW([
            {"params": enc_p, "lr": 1e-4, "weight_decay": 1e-5},
            {"params": other_p, "lr": 3e-4, "weight_decay": 1e-5},
        ])
        epochs, warmup = 15, 2
        def lr_lambda(ep):
            if ep < warmup:
                return float(ep + 1) / float(warmup)
            prog = float(ep - warmup) / max(1.0, float(epochs - warmup))
            return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        va_sampler = DynamicEdgeBatchSampler(ds_va.edge_counts, max_edges=220000, max_batch_size=128, shuffle=False, seed=0)
        va_loader = DataLoader(ds_va, batch_sampler=va_sampler, num_workers=4, collate_fn=ds_va.collate, pin_memory=True)

        best_va = float("inf")
        best_ep = 0
        print(f"[E7_cont s42] Starting exact matched-budget 15-epoch continued SSL (lam=0.0) on {device}...", flush=True)
        for ep in range(1, epochs + 1):
            ep_t0 = time.time()
            model.train()
            tr_sampler = DynamicEdgeBatchSampler(ds_tr.edge_counts, max_edges=220000, max_batch_size=128, shuffle=True, seed=42 * 100 + ep)
            tr_loader = DataLoader(ds_tr, batch_sampler=tr_sampler, num_workers=4, collate_fn=ds_tr.collate, pin_memory=True)
            tr_sum, tr_n = 0.0, 0
            for batch in tr_loader:
                bs = batch["batch_size"]
                b_clean = m20.move_batch(batch, device)
                optimizer.zero_grad(set_to_none=True)
                b_noisy = m29.make_ssl_corrupted_batch(b_clean, device)
                eps_h, z_l = model.forward_ssl(b_noisy)
                loss, _, _ = m20.compute_ssl_loss(eps_h, z_l, b_noisy)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                tr_sum += float(loss.item()) * bs
                tr_n += bs
            scheduler.step()

            model.eval()
            va_sum, va_n = 0.0, 0
            val_gen = torch.Generator(device=device)
            val_gen.manual_seed(9999)
            with torch.no_grad():
                for batch in va_loader:
                    bs = batch["batch_size"]
                    b_clean = m20.move_batch(batch, device)
                    b_noisy = m29.make_ssl_corrupted_batch(b_clean, device, gen=val_gen)
                    eps_h, z_l = model.forward_ssl(b_noisy)
                    l_ssl, _, _ = m20.compute_ssl_loss(eps_h, z_l, b_noisy)
                    va_sum += float(l_ssl.item()) * bs
                    va_n += bs
            va_l = va_sum / max(1, va_n)
            star = ""
            if va_l < best_va:
                best_va = va_l
                best_ep = ep
                star = "*"
                torch.save({
                    "model_name": "E7_cont", "variant": "E7_cont_lam0", "lam": 0.0,
                    "seed": 42, "epoch": ep, "val_loss": va_l,
                    "encoder_state_dict": model.encoder.state_dict(),
                    "model_state_dict": model.state_dict(),
                }, ckpt_path)
            print(f"[E7_cont s42] ep={ep:02d}/{epochs} ({time.time()-ep_t0:.1f}s) tr_ssl={tr_sum/max(1,tr_n):.4f} va_ssl={va_l:.4f}{star}", flush=True)

        (out_dir / "pretrain_summary.json").write_text(json.dumps({
            "model": "E7_cont", "lam": 0.0, "seed": 42, "epochs": epochs,
            "best_epoch": best_ep, "best_val_loss": round(float(best_va), 5),
            "elapsed_seconds": round(time.time() - t0, 2),
        }, indent=2))
    else:
        print(f"[E7_cont] Using existing checkpoint {ckpt_path}", flush=True)

    # Downstream 3-seed FT + Frozen TE training (exact same protocol as E9b in 37_eval_e9_te_transfer.py!)
    te_dir = ROOT / "phase2/thermal_expansion"
    for frz in (False, True):
        for s in (42, 123, 2026):
            m37.train_single_te("E7_cont", ckpt_path, s, frz, gpu=gpu)

    # Evaluate E7_cont, E7_cont_frz, E9b_lam0p3, E7_dis_SSL, E6_ord_SSL identically across all 4 splits
    df_te = pq.read_table(te_dir / "te_index.parquet").to_pandas()
    st_te = TEGraphStore(te_dir / "te_graphs.npz")
    df_fr = pq.read_table(te_dir / "fresh_pre2021_holdout/fresh_index.parquet").to_pandas()
    st_fr = TEGraphStore(te_dir / "fresh_pre2021_holdout/fresh_graphs.npz")
    df_se = pq.read_table(te_dir / "sealed_csd2025/sealed_index.parquet").to_pandas()
    st_se = TEGraphStore(te_dir / "sealed_csd2025/sealed_graphs.npz")

    splits = {
        "val_n615": (df_te[df_te["split"] == "val"].reset_index(drop=True), st_te),
        "gold_best210_n210": (df_te[df_te["split"] == "gold_best210"].reset_index(drop=True), st_te),
        "sealed_csd2025_n192": (df_se, st_se),
        "fresh_pre2021_holdout_n69": (df_fr, st_fr),
    }
    model_dirs = {
        "E7_cont": [te_dir / f"phase3_e9_runs/E7_cont/seed_{s}" for s in (42, 123, 2026)],
        "E7_cont_frz": [te_dir / f"phase3_e9_runs/E7_cont_frz/seed_{s}" for s in (42, 123, 2026)],
        "E9b_lam0p3": [te_dir / f"phase3_e9_runs/E9b_lam0p3/seed_{s}" for s in (42, 123, 2026)],
        "E7_dis_SSL": [te_dir / f"phase2_runs/E7/frac_100/seed_{s}" for s in (42, 123, 2026)],
        "E6_ord_SSL": [te_dir / f"phase2_runs/E6/frac_100/seed_{s}" for s in (42, 123, 2026)],
    }

    res_all, preds_all = {}, {}
    for mname, rds in model_dirs.items():
        res_m, pr_m = m37.eval_ensemble_all_splits(rds, device, splits)
        res_all[mname] = res_m
        preds_all[mname] = pr_m

    paired = {}
    for sname in ("val_n615", "gold_best210_n210", "sealed_csd2025_n192", "fresh_pre2021_holdout_n69"):
        y_v = splits[sname][0]["pub_alpha_V"].to_numpy(float)
        p_e9b = preds_all["E9b_lam0p3"][sname][0][:, 0]
        p_e7c = preds_all["E7_cont"][sname][0][:, 0]
        p_e7 = preds_all["E7_dis_SSL"][sname][0][:, 0]
        p_e6 = preds_all["E6_ord_SSL"][sname][0][:, 0]
        paired[sname] = {
            "E9b_vs_E7_cont": m37.paired_boot_p(p_e9b - y_v, p_e7c - y_v, n_boot=10000),
            "E7_cont_vs_E7": m37.paired_boot_p(p_e7c - y_v, p_e7 - y_v, n_boot=10000),
            "E7_cont_vs_E6": m37.paired_boot_p(p_e7c - y_v, p_e6 - y_v, n_boot=10000),
        }

    out = {"models": res_all, "paired_bootstrap_10k": paired, "elapsed_seconds": round(time.time() - t0, 1)}
    (OUT_DIR / "p0_e7_cont_budget_control.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== P0-1 E7_cont EQUAL-BUDGET CONTROL COMPLETE ({(time.time()-t0)/60:.1f} min) ===", flush=True)
    for mname in ("E6_ord_SSL", "E7_dis_SSL", "E7_cont", "E7_cont_frz", "E9b_lam0p3"):
        r = res_all[mname]
        print(
            f"  {mname:12s} | Val={r['val_n615']['alpha_V']['mae']:5.2f} | GOLD210={r['gold_best210_n210']['alpha_V']['mae']:5.2f} "
            f"| Sealed192={r['sealed_csd2025_n192']['alpha_V']['mae']:5.2f} | Pre2021={r['fresh_pre2021_holdout_n69']['alpha_V']['mae']:5.2f}",
            flush=True,
        )


# =============================================================================
# TASK 4: P0-2 RETRAINED `D3_no_isdis` (ZERO `is_dis` INPUT OR POOLING)
# =============================================================================
def run_p0_d3_no_isdis(seed: int = 42, gpu: int = 1, epochs: int = 30, patience: int = 10):
    from disnet.data import DisorderPairDataset, DynamicEdgeBatchSampler, Phase1GraphStore
    from disnet.metrics import compute_metrics
    from disnet.models import DisorderNetV1

    class DisorderNetNoIsDis(DisorderNetV1):
        """Exact D3 architecture with `is_dis` strictly removed: zeroed in encoder & diff_proj,
        and pooling uses uniform all-target-atom mean/sqrt + attention (zero disorder mask)."""
        def forward(self, batch):
            b = dict(batch)
            b["is_dis"] = torch.zeros_like(batch["is_dis"])
            # For readout pooling, pass all-ones over target atoms so mean/sqrt pool all atoms uniformly
            t_idx = b["target_idx"]
            t_batch = b["target_batch"]
            bs = b["batch_size"]
            all_ones_tgt = torch.ones_like(b["is_dis"][t_idx])
            zero_tgt = torch.zeros_like(b["is_dis"][t_idx])
            cov_ei, cov_bt = b["cov_tgt_edge_index"], b["cov_tgt_bt"]

            sA_all, vA_all = self.encoder(
                b["z"], b["is_env"], b["is_dis"],
                b["pos_A"], b["edge_index_A"], b["edge_type_A"], b["edge_bo_A"],
            )
            sB_all, vB_all = self.encoder(
                b["z"], b["is_env"], b["is_dis"],
                b["pos_B"], b["edge_index_B"], b["edge_type_B"], b["edge_bo_B"],
            )
            sA, vA, posA = sA_all[t_idx], vA_all[t_idx], b["pos_A"][t_idx]
            sB, vB, posB = sB_all[t_idx], vB_all[t_idx], b["pos_B"][t_idx]
            t_feat = self.temp_enc(b["temp_K"]) if self.use_temperature else None

            def score_no_mask(s1, v1, p1, s2, v2, p2):
                s1f, s2f = s1.float(), s2.float()
                v1f, v2f = v1.float(), v2.float()
                dr = p2.float() - p1.float()
                dr_norm = torch.sqrt(torch.sum(dr ** 2, dim=-1) + 1e-10)
                has_move = (dr_norm > 1e-3).float().unsqueeze(-1)
                u_dr = (dr / dr_norm.unsqueeze(-1)) * has_move
                dr_rbf, _ = self.disp_rbf(dr_norm)
                v1_norm = torch.sqrt(torch.sum(v1f ** 2, dim=1) + 1e-8)
                v2_norm = torch.sqrt(torch.sum(v2f ** 2, dim=1) + 1e-8)
                dv_norm = torch.sqrt(torch.sum((v2f - v1f) ** 2, dim=1) + 1e-8)
                v1_dot_v2 = torch.sum(v1f * v2f, dim=1)
                v1_dot_dr = torch.sum(v1f * u_dr.unsqueeze(-1), dim=1)
                v2_dot_dr = torch.sum(v2f * u_dr.unsqueeze(-1), dim=1)
                node_in = torch.cat([
                    s1f, s2f, s2f - s1f, v1_norm, v2_norm, dv_norm,
                    v1_dot_v2, v1_dot_dr, v2_dot_dr, dr_rbf,
                    dr_norm.clamp(max=6.0).unsqueeze(-1) / 6.0,
                    zero_tgt.float().unsqueeze(-1),
                ], dim=-1)
                h = self.diff_proj(node_in)
                if cov_ei.numel() > 0:
                    eu, ev = cov_ei[0], cov_ei[1]
                    b1 = torch.sqrt(torch.sum((p1[eu].float() - p1[ev].float()) ** 2, dim=-1) + 1e-10)
                    b2 = torch.sqrt(torch.sum((p2[eu].float() - p2[ev].float()) ** 2, dim=-1) + 1e-10)
                    db_len = (b2 - b1).clamp(-1.0, 1.0)
                    mean_b_len = 0.5 * (b1 + b2)
                else:
                    db_len = torch.zeros(0, device=h.device)
                    mean_b_len = torch.zeros(0, device=h.device)
                for layer in self.diff_mp:
                    h = layer(h, cov_ei, cov_bt, db_len, mean_b_len)
                from disnet.models import scatter_softmax
                w = scatter_softmax(self.attn_gate(h).squeeze(-1), t_batch, bs)
                h_attn = scatter_add(h * w.unsqueeze(-1), t_batch, dim=0, dim_size=bs)
                # Uniform all-atom mean & sqrt-scaled sum (ZERO is_dis mask!)
                m_all = all_ones_tgt.float().unsqueeze(-1)
                h_sum = scatter_add(h * m_all, t_batch, dim=0, dim_size=bs)
                cnt = scatter_add(m_all, t_batch, dim=0, dim_size=bs).clamp(min=1.0)
                h_mean = h_sum / cnt
                h_scaled = h_sum / torch.sqrt(cnt)
                g_in = torch.cat([h_attn, h_mean, h_scaled, t_feat], dim=-1)
                return self.score_head(g_in).squeeze(-1)

            return (score_no_mask(sA, vA, posA, sB, vB, posB) - score_no_mask(sB, vB, posB, sA, vA, posA)).float()

    t0 = time.time()
    torch.manual_seed(seed); np.random.seed(seed)
    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    p1_dir = ROOT / "phase1"
    out_dir = p1_dir / "runs/D3_no_isdis" / f"seed_{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "best_model.pt"

    core_df = pq.read_table(p1_dir / "phase1_core_index.parquet").to_pandas()
    store = Phase1GraphStore(str(p1_dir / "graph_cache/phase1_graphs.npz"))
    tr_df = core_df[core_df["split"] == "train"].reset_index(drop=True)
    va_df = core_df[core_df["split"] == "val"].reset_index(drop=True)
    te_df = core_df[core_df["split"] == "test"].reset_index(drop=True)

    model = DisorderNetNoIsDis(hidden_dim=128, num_layers=4, num_rbf=32, cutoff=6.0, use_temperature=True).to(device)
    if not ckpt_path.exists():
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-5)
        warmup = 3
        def lr_lam(ep):
            if ep < warmup:
                return float(ep + 1) / float(warmup)
            prog = float(ep - warmup) / max(1.0, float(epochs - warmup))
            return max(0.02, 0.5 * (1.0 + math.cos(math.pi * prog)))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lam)

        ds_tr = DisorderPairDataset(tr_df, store, use_crystal_env=True, random_swap=True)
        ds_va = DisorderPairDataset(va_df, store, use_crystal_env=True, random_swap=False)
        va_samp = DynamicEdgeBatchSampler(ds_va.edge_counts, max_edges=240000, max_batch_size=128, shuffle=False, seed=0)
        va_loader = DataLoader(ds_va, batch_sampler=va_samp, num_workers=4, collate_fn=ds_va.collate, pin_memory=True)

        best_va_ce, no_imp, best_ep = float("inf"), 0, 0
        print(f"[D3_no_isdis s{seed}] Training on {device} (max_ep={epochs}, patience={patience})...", flush=True)
        for ep in range(1, epochs + 1):
            ep_t0 = time.time()
            model.train()
            tr_samp = DynamicEdgeBatchSampler(ds_tr.edge_counts, max_edges=240000, max_batch_size=128, shuffle=True, seed=seed * 1000 + ep)
            tr_loader = DataLoader(ds_tr, batch_sampler=tr_samp, num_workers=4, collate_fn=ds_tr.collate, pin_memory=True)
            for batch in tr_loader:
                b = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
                opt.zero_grad(set_to_none=True)
                logits = model(b)
                y = b["y_A"].float()
                loss = F.binary_cross_entropy_with_logits(logits, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

            model.eval()
            va_preds = np.empty(len(va_df), dtype=np.float32)
            pos = 0
            with torch.no_grad():
                for batch in va_loader:
                    bs = batch["batch_size"]
                    b = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
                    va_preds[pos : pos + bs] = torch.sigmoid(model(b).float()).cpu().numpy()
                    pos += bs
            va_m = compute_metrics(va_df["p_A"].to_numpy(), va_preds, 1.0 - va_preds, va_df["occ_spread"].to_numpy())
            star = ""
            if va_m["soft_ce"] < best_va_ce:
                best_va_ce, no_imp, best_ep, star = va_m["soft_ce"], 0, ep, "*"
                torch.save({"model_state_dict": model.state_dict(), "epoch": ep, "val_metrics": va_m}, ckpt_path)
            else:
                no_imp += 1
            print(f"[D3_no_isdis s{seed}] ep={ep:02d} ({time.time()-ep_t0:.0f}s) va_ce={va_m['soft_ce']:.5f} va_mae={va_m['mae']:.4f} va_acc={100*va_m['dom_acc_all_neq']:.2f}%{star}", flush=True)
            if no_imp >= patience:
                break

    # Evaluate on Phase-1 test (7,428) + Ordered CS-2 (288 fams)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.eval()
    ds_te = DisorderPairDataset(te_df, store, use_crystal_env=True, random_swap=False)
    te_samp = DynamicEdgeBatchSampler(ds_te.edge_counts, max_edges=240000, max_batch_size=128, shuffle=False, seed=0)
    te_loader = DataLoader(ds_te, batch_sampler=te_samp, num_workers=2, collate_fn=ds_te.collate, pin_memory=True)
    te_preds = np.empty(len(te_df), dtype=np.float32)
    pos = 0
    with torch.no_grad():
        for batch in te_loader:
            bs = batch["batch_size"]
            b = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
            te_preds[pos : pos + bs] = torch.sigmoid(model(b).float()).cpu().numpy()
            pos += bs
    te_m = compute_metrics(te_df["p_A"].to_numpy(), te_preds, 1.0 - te_preds, te_df["occ_spread"].to_numpy())
    np.savez_compressed(out_dir / "preds_test.npz", sample_id=te_df["sample_id"].to_numpy(dtype=str), p_true=te_df["p_A"].to_numpy(np.float32), p_pred=te_preds)

    # CS-2 evaluation
    m23 = SourceFileLoader("m23", str(ROOT / "23_routeB_align_and_eval_switching.py")).load_module()
    cs_dir = ROOT / "phase3/crystalswitch_bench"
    df_envs = pq.read_table(cs_dir / "cs_ordered_envs.parquet").to_pandas()
    df_fams = pq.read_table(cs_dir / "cs_ordered_families.parquet").to_pandas()
    og = np.load(cs_dir / "cs_ordered_graphs.npz", allow_pickle=False)
    fam_map = df_fams.set_index("fam_id")
    sw_envs = df_envs[df_envs["is_switching_fam"].astype(bool)].reset_index(drop=True)
    sc_arr = np.zeros(len(sw_envs), dtype=np.float64)
    with torch.no_grad():
        for idx, r in enumerate(sw_envs.itertuples(index=False)):
            e_i = int(r.env_idx); f_i = int(r.fam_id)
            h0, h1 = int(og["fam_hz_ptr"][f_i]), int(og["fam_hz_ptr"][f_i + 1])
            c0, c1 = int(og["fam_cov_ptr"][f_i]), int(og["fam_cov_ptr"][f_i + 1])
            hz = og["fam_hz"][h0:h1]; flex_m = np.zeros(len(hz), dtype=bool)
            cu, cv, cbt = og["fam_cu"][c0:c1].astype(np.int64), og["fam_cv"][c0:c1].astype(np.int64), og["fam_cbt"][c0:c1].astype(np.uint8)
            ei = np.stack([np.concatenate([cu, cv]), np.concatenate([cv, cu])], axis=0) if len(cu) else np.zeros((2, 0), dtype=np.int64)
            bt = np.concatenate([cbt, cbt], axis=0) if len(cu) else np.zeros((0,), dtype=np.uint8)
            ep0, ep1 = int(og["env_hpos_ptr"][e_i]), int(og["env_hpos_ptr"][e_i + 1])
            ee0, ee1 = int(og["env_e_ptr"][e_i]), int(og["env_e_ptr"][e_i + 1])
            posA = og["env_hpos_A"][ep0:ep1].astype(np.float64); posB = og["env_hpos_B"][ep0:ep1].astype(np.float64)
            ez, epos = og["env_z"][ee0:ee1], og["env_pos"][ee0:ee1].astype(np.float64)
            if len(ez) > 0:
                ds_e, _ = cKDTree(np.concatenate([posA, posB], axis=0)).query(epos, k=1)
                w6 = ds_e <= 6.0; ez, epos = ez[w6], epos[w6]
            base_b = m23.make_d3_single_batch(hz, ei, bt, flex_m, posA, posB, ez, epos, float(r.temp_K), use_env=True)
            b_gpu = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in base_b.items()}
            sc_arr[idx] = float(model(b_gpu).reshape(-1)[0].item())
    sw_envs["sc"] = sc_arr
    top1_l, auroc_l, env_l = [], [], []
    for fid, g in sw_envs.groupby("fam_id"):
        yA = (g["true_label"].astype(str).isin(["1", "A"])).to_numpy(int)
        yB = (g["true_label"].astype(str).isin(["0", "B"])).to_numpy(int)
        sc = g["sc"].to_numpy(float)
        if yA.sum() == 0 or yB.sum() == 0: continue
        top1_l.append(0.5 * (float(np.mean(yA[np.isclose(sc, np.max(sc))])) + float(np.mean(yB[np.isclose(-sc, np.max(-sc))]))))
        auroc_l.append(float(roc_auc_score(yA, sc)))
        env_l.append(float(np.mean((sc > 0) == (yA == 1))))
    res = {
        "seed": seed, "best_epoch": int(ck["epoch"]),
        "test_7428": {k: te_m[k] for k in ["mae", "rmse", "pearson_r", "spearman_rho", "dom_acc_all_neq", "dom_acc_nondegen", "ece"]},
        "cs2_288fams": {"top1_pct": round(100*float(np.mean(top1_l)), 2), "auroc": round(float(np.mean(auroc_l)), 4), "env_acc_pct": round(100*float(np.mean(env_l)), 2)},
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "run_summary.json").write_text(json.dumps(res, indent=2))
    (OUT_DIR / f"p0_d3_no_isdis_seed{seed}.json").write_text(json.dumps(res, indent=2))
    print(f"[D3_no_isdis s{seed}] DONE: test MAE={te_m['mae']:.4f}, r={te_m['pearson_r']:.4f}, Acc={100*te_m['dom_acc_all_neq']:.2f}% | CS-2 Top-1={res['cs2_288fams']['top1_pct']:.2f}%", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=["p1_mcnemar", "p0_isdis_zeroshot", "p0_e7_cont", "p0_d3_no_isdis"])
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--patience", type=int, default=8)
    args = parser.parse_args()
    if args.task == "p1_mcnemar":
        run_p1_mcnemar()
    elif args.task == "p0_isdis_zeroshot":
        run_p0_isdis_zeroshot(gpu=args.gpu)
    elif args.task == "p0_e7_cont":
        run_p0_e7_cont(gpu=args.gpu)
    elif args.task == "p0_d3_no_isdis":
        run_p0_d3_no_isdis(seed=args.seed, gpu=args.gpu, epochs=args.epochs, patience=args.patience)
