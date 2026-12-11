#!/usr/bin/env python3
"""
Phase 1 Neural Model Training & Evaluation Script (10_train_neural.py)

Trains any model in {B3, B4, B5, D1, D2, D3} with exact Phase-1 specifications:
  - Backbone: PaiNN (hidden=128, layers=4, rbf=32, cutoff=6.0 A)
  - Optimizer: AdamW (lr=3e-4, weight_decay=1e-5) + linear warmup + cosine decay
  - Loss: Soft-label binary cross-entropy: -p_A log(p_hat_A) - (1-p_A) log(1-p_hat_A)
  - Training augmentation: random 50/50 conformer order swap per crystal per epoch
  - Batching: dynamic edge-budget sampler (`DynamicEdgeBatchSampler`)
  - Precision: BF16 autocast on Ampere+ GPUs (critical ops FP32); FP32 on Volta V100
  - Early stopping: patience=15 on val soft-CE (max epochs=100)
  - Evaluation: evaluates best checkpoint on val, test, AND unbiased VT set in BOTH
    (A, B) and (B, A) orientations to verify conformer-swap consistency <= 1e-6.
"""

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from disnet.data import DisorderPairDataset, DynamicEdgeBatchSampler, Phase1GraphStore
from disnet.metrics import cluster_bootstrap_ci, compute_metrics
from disnet.models import build_model, model_uses_crystal_env


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def move_batch(batch: dict, device: torch.device) -> dict:
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


@torch.no_grad()
def predict_dataset(model, df, store, use_env, device, max_edges, use_bf16, invert_order=False):
    model.eval()
    ds = DisorderPairDataset(df, store, use_crystal_env=use_env, random_swap=False, invert_eval_order=invert_order)
    sampler = DynamicEdgeBatchSampler(ds.edge_counts, max_edges=max_edges, max_batch_size=128, shuffle=False, seed=0)
    loader = DataLoader(ds, batch_sampler=sampler, num_workers=2, collate_fn=ds.collate, pin_memory=True)

    preds = np.empty(len(df), dtype=np.float32)
    pos = 0
    for batch in loader:
        bs = batch["batch_size"]
        batch = move_batch(batch, device)
        if use_bf16:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(batch)
        else:
            logits = model(batch)
        probs = torch.sigmoid(logits.float()).cpu().numpy()
        preds[pos : pos + bs] = probs
        pos += bs
    assert pos == len(df), f"Expected {len(df)} preds, got {pos}"
    return preds


def save_preds(out_dir: Path, name: str, df, p_ab: np.ndarray, p_ba: np.ndarray):
    np.savez_compressed(
        out_dir / f"preds_{name}.npz",
        sample_id=df["sample_id"].to_numpy(dtype=str),
        p_true=df["p_A"].to_numpy(dtype=np.float32),
        p_pred=p_ab.astype(np.float32),
        p_pred_swapped=p_ba.astype(np.float32),
    )


def main():
    parser = argparse.ArgumentParser(description="Train DisorderNet V1 / PaiNN baselines.")
    parser.add_argument("--model", required=True, choices=["B3", "B4", "B5", "D1", "D2", "D3"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--phase1-dir", default="/data/disorderGNN/phase1")
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-rbf", type=int, default=32)
    parser.add_argument("--cutoff", type=float, default=6.0)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--max-edges", type=int, default=None)
    parser.add_argument("--precision", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    seed_everything(args.seed)
    t0 = time.time()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    cc_major = torch.cuda.get_device_capability(device)[0] if torch.cuda.is_available() else 0
    if args.precision == "bf16":
        amp_dtype = torch.bfloat16
    elif args.precision == "fp16":
        amp_dtype = torch.float16
    elif args.precision == "fp32":
        amp_dtype = None
    else:
        # Auto: BF16 on Ampere+ (RTX PRO 6000 / A100 / H100, wide FP32 exponent range);
        # FP32 on Volta V100 (cc=7) to prevent FP16 65504 overflow in 4-layer equivariant residuals.
        amp_dtype = torch.bfloat16 if cc_major >= 8 else None

    use_amp_train = amp_dtype is not None
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    use_env = model_uses_crystal_env(args.model)
    max_edges = args.max_edges if args.max_edges is not None else (240000 if use_env else 120000)

    p1_dir = Path(args.phase1_dir).resolve()
    out_dir = p1_dir / "runs" / args.model / f"seed_{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Check if already completed
    done_flag = out_dir / "run_summary.json"
    if done_flag.exists():
        print(f"[{args.model} seed={args.seed}] Already complete at {done_flag}, skipping.")
        return

    print(
        f"[{args.model} seed={args.seed}] device={device} ({torch.cuda.get_device_name(device) if torch.cuda.is_available() else 'cpu'}) "
        f"| env={use_env} | train_amp={amp_dtype} | eval=fp32 | max_edges={max_edges:,}",
        flush=True,
    )

    core_df = pq.read_table(p1_dir / "phase1_core_index.parquet").to_pandas()
    vt_df = pq.read_table(p1_dir / "phase1_vt_eval_index.parquet").to_pandas()
    store = Phase1GraphStore(str(p1_dir / "graph_cache" / "phase1_graphs.npz"))

    tr_df = core_df[core_df["split"] == "train"].reset_index(drop=True)
    va_df = core_df[core_df["split"] == "val"].reset_index(drop=True)
    te_df = core_df[core_df["split"] == "test"].reset_index(drop=True)

    tr_ds = DisorderPairDataset(tr_df, store, use_crystal_env=use_env, random_swap=True)
    tr_sampler = DynamicEdgeBatchSampler(tr_ds.edge_counts, max_edges=max_edges, max_batch_size=128, shuffle=True, seed=args.seed)
    tr_loader = DataLoader(
        tr_ds,
        batch_sampler=tr_sampler,
        num_workers=args.num_workers,
        collate_fn=tr_ds.collate,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
    )

    model = build_model(
        args.model,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_rbf=args.num_rbf,
        cutoff=args.cutoff,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{args.model} seed={args.seed}] params={n_params:,} | train={len(tr_df):,} ({len(tr_sampler)} batches/ep) | val={len(va_df):,} | test={len(te_df):,}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    warmup_epochs = 3
    def lr_lambda(ep):
        if ep < warmup_epochs:
            return float(ep + 1) / float(warmup_epochs)
        prog = float(ep - warmup_epochs) / float(max(1, args.epochs - warmup_epochs))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_val_ce = float("inf")
    best_epoch = -1
    no_improve = 0
    ckpt_path = out_dir / "best_model.pt"
    history = []

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.time()
        tr_sampler.set_epoch(epoch)
        model.train()
        tr_loss_sum = 0.0
        tr_n = 0

        for batch in tr_loader:
            bs = batch["batch_size"]
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            if use_amp_train:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    logits = model(batch)
            else:
                logits = model(batch)
            loss = F.binary_cross_entropy_with_logits(logits.float(), batch["y_A"].float())
            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            if not torch.isfinite(grad_norm):
                optimizer.zero_grad(set_to_none=True)
                scaler.update()
                continue
            scaler.step(optimizer)
            scaler.update()

            tr_loss_sum += float(loss.detach().item()) * bs
            tr_n += bs

        scheduler.step()
        tr_ce = tr_loss_sum / max(1, tr_n)

        # Evaluate on validation set in exact FP32 (canonical randomized order)
        p_va = predict_dataset(model, va_df, store, use_env, device, max_edges=max_edges, use_bf16=False, invert_order=False)
        m_va = compute_metrics(va_df["p_A"].to_numpy(), p_va, None, va_df["occ_spread"].to_numpy())
        val_ce = m_va["soft_ce"]
        ep_dt = time.time() - ep_t0

        rec_ep = {
            "epoch": epoch,
            "lr": round(optimizer.param_groups[0]["lr"], 7),
            "train_soft_ce": round(tr_ce, 5),
            "val_soft_ce": val_ce,
            "val_mae": m_va["mae"],
            "val_mae_nd": m_va["mae_nondegen"],
            "val_r": m_va["pearson_r"],
            "val_acc": m_va["dom_acc_all_neq"],
            "val_acc_nd": m_va["dom_acc_nondegen"],
            "seconds": round(ep_dt, 1),
        }
        history.append(rec_ep)

        improved = val_ce < best_val_ce - 1e-5
        if improved:
            best_val_ce = val_ce
            best_epoch = epoch
            no_improve = 0
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "val_soft_ce": val_ce, "args": vars(args)}, ckpt_path)
            mark = "*"
        else:
            no_improve += 1
            mark = " "

        print(
            f"[{args.model} s{args.seed}] ep={epoch:03d} ({ep_dt:4.1f}s) "
            f"trCE={tr_ce:.4f} vaCE={val_ce:.4f}{mark} vaMAE={m_va['mae']:.4f} "
            f"vaR={m_va['pearson_r']:.4f} vaAcc={m_va['dom_acc_all_neq']:.4f} (nd={m_va['dom_acc_nondegen']:.4f})",
            flush=True,
        )

        if no_improve >= args.patience:
            print(f"[{args.model} s{args.seed}] Early stopping at epoch {epoch} (best={best_epoch}, vaCE={best_val_ce:.5f})", flush=True)
            break

    # Load best checkpoint and run full dual-order evaluation on val, test, and VT sets
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    eval_max_e = max_edges
    p_va_ab = predict_dataset(model, va_df, store, use_env, device, eval_max_e, False, invert_order=False)
    p_va_ba = predict_dataset(model, va_df, store, use_env, device, eval_max_e, False, invert_order=True)
    p_te_ab = predict_dataset(model, te_df, store, use_env, device, eval_max_e, False, invert_order=False)
    p_te_ba = predict_dataset(model, te_df, store, use_env, device, eval_max_e, False, invert_order=True)
    p_vt_ab = predict_dataset(model, vt_df, store, use_env, device, eval_max_e, False, invert_order=False)
    p_vt_ba = predict_dataset(model, vt_df, store, use_env, device, eval_max_e, False, invert_order=True)

    save_preds(out_dir, "val", va_df, p_va_ab, p_va_ba)
    save_preds(out_dir, "test", te_df, p_te_ab, p_te_ba)
    save_preds(out_dir, "vt", vt_df, p_vt_ab, p_vt_ba)

    m_va_final = compute_metrics(va_df["p_A"].to_numpy(), p_va_ab, p_va_ba, va_df["occ_spread"].to_numpy())
    m_te_final = compute_metrics(te_df["p_A"].to_numpy(), p_te_ab, p_te_ba, te_df["occ_spread"].to_numpy())
    boot_te = cluster_bootstrap_ci(te_df["p_A"].to_numpy(), p_te_ab, te_df["leakage_group_id"].to_numpy(), n_boot=500, seed=args.seed)

    summary = {
        "model": args.model,
        "seed": args.seed,
        "use_crystal_env": use_env,
        "train_amp_dtype": str(amp_dtype),
        "n_params": n_params,
        "best_epoch": best_epoch,
        "epochs_ran": len(history),
        "elapsed_seconds": round(time.time() - t0, 1),
        "val_all": m_va_final,
        "test_all": m_te_final,
        "test_cluster_bootstrap_95ci": boot_te,
        "history": history,
    }
    with open(done_flag, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"\n[{args.model} s{args.seed}] FINAL TEST ({time.time()-t0:.1f}s, best_ep={best_epoch}): "
        f"MAE={m_te_final['mae']:.4f} (nd={m_te_final['mae_nondegen']:.4f}) | r={m_te_final['pearson_r']:.4f} | "
        f"Acc={m_te_final['dom_acc_all_neq']:.4f} (nd={m_te_final['dom_acc_nondegen']:.4f}) | "
        f"Brier={m_te_final['brier']:.4f} | CE={m_te_final['soft_ce']:.4f} | swap_err={m_te_final['swap_max_err']:.2e}",
        flush=True,
    )


if __name__ == "__main__":
    main()
