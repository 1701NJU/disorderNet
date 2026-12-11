#!/usr/bin/env python3
"""
Phase 3 Step E9: Global Geometry + Local Disorder Joint Pretraining (DisorderNet V2)
(29_train_e9_hybrid.py)

Implements the three targeted E9 variants on the exact 59,491 leak-free disordered crystals:
  - E9c (Recommended low-risk): Frozen E7 encoder + independent 2-layer equivariant
        local-disorder adapter branch (preserves 100% of E7's global geometry representation
        while learning local disorder localization, PSD covariance C_exp, LCE entropy, & D3 distill).
  - E9b (E7-init joint FT): Initialized from E7 encoder + SSL heads, jointly fine-tuned with
        L_E9 = L_SSL + lambda * L_disorder across lambda in {0.1, 0.3, 1.0}.
  - E9a (Scratch joint): Randomly initialized FlexPaiNNBackbone trained from scratch with
        L_E9 = L_SSL + lambda * L_disorder.

Clean dual-pass design for E9a/E9b:
  - Pass 1 (Global Geometry SSL): noisy coordinates + 15% masked atom types -> ALL 100% atoms
    receive dense 3D denoising + masked-atom supervision (identical to E7).
  - Pass 2 (Local Disorder): clean single-conformer coordinates -> zero noise corruption of
    localization, displacement, PSD covariance C_exp, occupancy entropy LCE, and D3 distillation.
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from torch_scatter import scatter_add, scatter_mean

from disnet.data import DynamicEdgeBatchSampler
from disnet.flex_models import (
    CrystalSSLModel,
    DisorderNetFlexModel,
    FlexPaiNNBackbone,
    MASK_Z_TOKEN,
    radial_log_compress_tensor,
)
from disnet.models import TemperatureEncoder, scatter_softmax
from disnet.painn import BesselRBF, PaiNNMessage, PaiNNUpdate

from importlib.machinery import SourceFileLoader

m20 = SourceFileLoader("m20", "/data/disorderGNN/20_pretrain_flex_suite.py").load_module()


class LocalDisorderAdapterHead(nn.Module):
    """
    Independent 2-layer equivariant local-disorder adapter branch on top of frozen/shared
    FlexPaiNNBackbone outputs (s_all, v_all). Produces all 5 local-disorder predictions:
      loc_logit, disp (mu, logvar), exact PSD SO(3)-equivariant C_hat, LCE entropy (mu, logvar),
      and 128-dim D3 distillation embedding.
    """

    def __init__(self, hidden_dim: int = 128, num_rbf: int = 32, cutoff: float = 6.0, cov_rank: int = 16, adapter_layers: int = 2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.adapter_layers = adapter_layers
        if adapter_layers > 0:
            self.rbf = BesselRBF(num_rbf=num_rbf, cutoff=cutoff)
            self.messages = nn.ModuleList([PaiNNMessage(hidden_dim, num_rbf, msg_scale=0.1) for _ in range(adapter_layers)])
            self.updates = nn.ModuleList([PaiNNUpdate(hidden_dim) for _ in range(adapter_layers)])
            self.adapt_norm = nn.LayerNorm(hidden_dim)

        self.temp_enc = TemperatureEncoder(hidden_dim)
        self.v_norm_proj = nn.Linear(hidden_dim, hidden_dim)
        self.atom_norm = nn.LayerNorm(hidden_dim)

        self.loc_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.SiLU(), nn.Linear(hidden_dim // 2, 1))
        self.disp_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.SiLU(), nn.Linear(hidden_dim // 2, 2))
        self.cov_iso_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.SiLU(), nn.Linear(hidden_dim // 2, 1))
        self.cov_U = nn.Linear(hidden_dim, cov_rank, bias=False)
        self.cov_gate = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, cov_rank))

        self.crys_attn = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.SiLU(), nn.Linear(hidden_dim // 2, 1))
        self.crys_proj = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim), nn.SiLU(), nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
        )
        self.entropy_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.SiLU(), nn.Linear(hidden_dim // 2, 2))
        self.distill_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))

    def forward(self, s_all, v_all, batch):
        s, v = s_all, v_all
        if self.adapter_layers > 0 and batch["edge_index"].numel() > 0:
            ei = batch["edge_index"]
            src, dst = ei[0], ei[1]
            diff = batch["pos"][dst].float() - batch["pos"][src].float()
            dist = torch.sqrt(torch.sum(diff ** 2, dim=-1) + 1e-10)
            unit_vec = diff / dist.unsqueeze(-1)
            rbf_feat, cutoff_val = self.rbf(dist)
            for msg, upd in zip(self.messages, self.updates):
                s, v = msg(s, v, ei, rbf_feat, cutoff_val, unit_vec, batch["edge_type"], batch["edge_bo"])
                s, v = upd(s, v)
            s = self.adapt_norm(s)

        bs = batch["batch_size"]
        t_idx, t_batch = batch["target_idx"], batch["target_batch"]
        s_t = s[t_idx].float()
        v_t = v[t_idx].float()
        v_norm = torch.sqrt(torch.sum(v_t ** 2, dim=1) + 1e-8)
        h_t = self.atom_norm(s_t + self.v_norm_proj(v_norm))

        loc_logit = self.loc_head(h_t).squeeze(-1)
        disp_out = self.disp_head(h_t)
        disp_mu = F.softplus(disp_out[:, 0])
        disp_logvar = disp_out[:, 1].clamp(min=-4.0, max=3.0)

        a_i = F.softplus(self.cov_iso_head(h_t).squeeze(-1) - 2.0)
        U_raw = self.cov_U(v_t)
        U_norm = torch.sqrt(torch.sum(U_raw ** 2, dim=1, keepdim=True) + 1e-8)
        g_m = F.softplus(self.cov_gate(h_t) - 1.0)
        u_vec = (U_raw / (1.0 + U_norm)) * g_m.unsqueeze(1)

        eye3 = torch.eye(3, device=h_t.device, dtype=torch.float32)
        C_hat = a_i.view(-1, 1, 1) * eye3.unsqueeze(0) + torch.einsum("nim,njm->nij", u_vec, u_vec)
        C_hat = 0.5 * (C_hat + C_hat.transpose(-1, -2))
        tr_hat = C_hat[:, 0, 0] + C_hat[:, 1, 1] + C_hat[:, 2, 2]
        C_dev_hat = C_hat - (tr_hat / 3.0).view(-1, 1, 1) * eye3.unsqueeze(0)

        w_attn = scatter_softmax(self.crys_attn(h_t).squeeze(-1), t_batch, bs)
        h_attn = scatter_add(h_t * w_attn.unsqueeze(-1), t_batch, dim=0, dim_size=bs)
        h_mean = scatter_mean(h_t, t_batch, dim=0, dim_size=bs)
        t_feat = self.temp_enc(batch["temp_K"])
        z_crys = self.crys_proj(torch.cat([h_attn, h_mean, t_feat], dim=-1))

        ent_out = self.entropy_head(z_crys)
        ent_mu = torch.sigmoid(ent_out[:, 0])
        ent_logvar = ent_out[:, 1].clamp(min=-4.0, max=2.0)
        distill_vec = self.distill_head(z_crys)

        return {
            "loc_logit": loc_logit,
            "disp_mu": disp_mu,
            "disp_logvar": disp_logvar,
            "C_hat": C_hat,
            "tr_hat": tr_hat,
            "C_dev_hat": C_dev_hat,
            "ent_mu": ent_mu,
            "ent_logvar": ent_logvar,
            "distill_vec": distill_vec,
        }


class DisorderNetV2Hybrid(nn.Module):
    """Unified E9 model: shared FlexPaiNNBackbone + SSL Global Geometry Head + Local Disorder Head."""

    def __init__(self, variant: str, hidden_dim: int = 128, num_layers: int = 4, num_rbf: int = 32, cutoff: float = 6.0):
        super().__init__()
        self.variant = variant  # E9a, E9b, E9c
        self.freeze_encoder = (variant == "E9c")
        self.encoder = FlexPaiNNBackbone(hidden_dim=hidden_dim, num_layers=num_layers, num_rbf=num_rbf, cutoff=cutoff)

        # SSL Global Geometry Head (identical to CrystalSSLModel)
        self.ssl_v_norm_proj = nn.Linear(hidden_dim, hidden_dim)
        self.ssl_atom_norm = nn.LayerNorm(hidden_dim)
        self.ssl_denoise_U = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.ssl_denoise_gate = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
        self.ssl_denoise_out = nn.Linear(hidden_dim, 1, bias=False)
        self.ssl_mask_cls = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 100))

        # Local Disorder Branch: 2-layer equivariant adapter for E9c (frozen E7), 0-layer direct heads for E9a/E9b
        self.disorder_branch = LocalDisorderAdapterHead(
            hidden_dim=hidden_dim, num_rbf=num_rbf, cutoff=cutoff, cov_rank=16,
            adapter_layers=(2 if variant == "E9c" else 0),
        )

    def load_from_e7(self, e7_ckpt: Path):
        ck = torch.load(e7_ckpt, map_location="cpu", weights_only=False)
        self.encoder.load_state_dict(ck["encoder_state_dict"], strict=True)
        # Also initialize SSL head weights from E7 for smooth joint fine-tuning in E9b!
        sd = ck["model_state_dict"]
        mapping = {
            "v_norm_proj": "ssl_v_norm_proj",
            "atom_norm": "ssl_atom_norm",
            "denoise_U": "ssl_denoise_U",
            "denoise_gate": "ssl_denoise_gate",
            "denoise_out": "ssl_denoise_out",
            "mask_cls": "ssl_mask_cls",
        }
        own = self.state_dict()
        for old_p, new_p in mapping.items():
            for k, v in sd.items():
                if k.startswith(old_p + "."):
                    nk = new_p + k[len(old_p):]
                    if nk in own:
                        own[nk].copy_(v)
        if self.freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False
            self.encoder.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def forward_ssl(self, batch_noisy):
        s_all, v_all = self.encoder(
            batch_noisy["z"], batch_noisy["is_env"], batch_noisy["pos"],
            batch_noisy["edge_index"], batch_noisy["edge_type"], batch_noisy["edge_bo"],
        )
        t_idx = batch_noisy["target_idx"]
        s_t = s_all[t_idx].float()
        v_t = v_all[t_idx].float()
        v_norm = torch.sqrt(torch.sum(v_t ** 2, dim=1) + 1e-8)
        h_t = self.ssl_atom_norm(s_t + self.ssl_v_norm_proj(v_norm))
        U = self.ssl_denoise_U(v_t)
        U_b = U / (1.0 + 0.1 * torch.sqrt(torch.sum(U ** 2, dim=1, keepdim=True) + 1e-8))
        eps_hat = self.ssl_denoise_out(U_b * self.ssl_denoise_gate(h_t).unsqueeze(1)).squeeze(-1)
        z_logits = self.ssl_mask_cls(h_t)
        return eps_hat, z_logits

    def forward_disorder(self, batch_clean):
        if self.freeze_encoder:
            with torch.no_grad():
                s_all, v_all = self.encoder(
                    batch_clean["z"], batch_clean["is_env"], batch_clean["pos"],
                    batch_clean["edge_index"], batch_clean["edge_type"], batch_clean["edge_bo"],
                )
            s_all, v_all = s_all.detach(), v_all.detach()
        else:
            s_all, v_all = self.encoder(
                batch_clean["z"], batch_clean["is_env"], batch_clean["pos"],
                batch_clean["edge_index"], batch_clean["edge_type"], batch_clean["edge_bo"],
            )
        return self.disorder_branch(s_all, v_all, batch_clean)


def make_ssl_corrupted_batch(batch_clean: dict, device: torch.device, gen: torch.Generator = None):
    """Apply isotropic Gaussian noise sigma ~ U[0.05, 0.30] A and 15% atom masking on central atoms on GPU."""
    t_idx = batch_clean["target_idx"]
    t_b = batch_clean["target_batch"]
    bs = batch_clean["batch_size"]
    nt = t_idx.numel()

    sigmas_g = torch.empty(bs, device=device).uniform_(0.05, 0.30, generator=gen)
    sigmas_a = sigmas_g[t_b].unsqueeze(-1)  # (Nt, 1)
    eps_norm = torch.randn((nt, 3), device=device, generator=gen)
    pos_noisy = batch_clean["pos"].clone()
    pos_noisy[t_idx] = pos_noisy[t_idx] + eps_norm * sigmas_a

    z_orig = batch_clean["z"][t_idx]
    mask_flag = torch.rand(nt, device=device, generator=gen) < 0.15
    z_noisy = batch_clean["z"].clone()
    z_noisy[t_idx[mask_flag]] = MASK_Z_TOKEN

    b_noisy = dict(batch_clean)
    b_noisy["pos"] = pos_noisy
    b_noisy["z"] = z_noisy
    b_noisy["ssl_eps_norm"] = eps_norm
    b_noisy["ssl_z_true"] = z_orig
    b_noisy["ssl_mask"] = mask_flag
    return b_noisy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True, choices=["E9a", "E9b", "E9c"])
    parser.add_argument("--lam", type=float, default=0.3, help="Weight on L_disorder (used for E9a/E9b)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--pre-dir", default="/data/disorderGNN/phase2/pretrain_data")
    parser.add_argument("--out-root", default="/data/disorderGNN/phase2/pretrained_models")
    args = parser.parse_args()

    m20.seed_everything(args.seed)
    t0 = time.time()
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    pre_dir = Path(args.pre_dir).resolve()

    if args.epochs is None:
        epochs = 25 if args.variant == "E9c" else (15 if args.variant == "E9b" else 30)
    else:
        epochs = args.epochs

    tag = f"{args.variant}" if args.variant == "E9c" else f"{args.variant}_lam{str(args.lam).replace('.', 'p')}"
    out_dir = Path(args.out_root).resolve() / tag / f"seed_{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "best_pretrained.pt"

    df = pq.read_table(pre_dir / "flex_disordered_index.parquet").to_pandas()
    store = m20.SingleCrystalStore(pre_dir / "flex_disordered_graphs.npz", is_disordered=True)
    with np.load(pre_dir / "d3_teacher_reps.npz", allow_pickle=False) as d3z:
        d3_reps = d3z["d3_rep_s42"]

    df_tr = df[df["split"] == "train"].reset_index(drop=True)
    df_va = df[df["split"] == "val"].reset_index(drop=True)
    ds_tr = m20.PretrainDataset(df_tr, store, mode="flex", d3_reps=d3_reps)
    ds_va = m20.PretrainDataset(df_va, store, mode="flex", d3_reps=d3_reps)

    model = DisorderNetV2Hybrid(args.variant)
    if args.variant in ("E9b", "E9c"):
        e7_ckpt = Path(args.out_root) / "E7" / f"seed_{args.seed}" / "best_pretrained.pt"
        model.load_from_e7(e7_ckpt)
        print(f"[{tag} s{args.seed}] Loaded E7 encoder from {e7_ckpt} (freeze={args.variant=='E9c'})", flush=True)
    model = model.to(device)

    n_tr_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{tag} s{args.seed}] device={device} | epochs={epochs} | lam={args.lam} | trainable_params={n_tr_p:,}", flush=True)

    if args.variant == "E9c":
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-4, weight_decay=1e-5)
    elif args.variant == "E9b":
        enc_p = list(model.encoder.parameters())
        enc_ids = {id(p) for p in enc_p}
        other_p = [p for p in model.parameters() if id(p) not in enc_ids]
        optimizer = torch.optim.AdamW(
            [{"params": enc_p, "lr": 1e-4, "weight_decay": 1e-5}, {"params": other_p, "lr": 3e-4, "weight_decay": 1e-5}]
        )
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-5)

    warmup = 2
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
    best_diag = {}

    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        tr_sampler = DynamicEdgeBatchSampler(ds_tr.edge_counts, max_edges=220000, max_batch_size=128, shuffle=True, seed=args.seed * 100 + ep)
        tr_loader = DataLoader(ds_tr, batch_sampler=tr_sampler, num_workers=4, collate_fn=ds_tr.collate, pin_memory=True)

        tr_sum, tr_n = 0.0, 0
        for batch in tr_loader:
            bs = batch["batch_size"]
            b_clean = m20.move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            out_dis = model.forward_disorder(b_clean)
            l_dis, _ = m20.compute_flex_loss(out_dis, b_clean, "E5")
            if args.variant == "E9c":
                loss = l_dis
            else:
                b_noisy = make_ssl_corrupted_batch(b_clean, device)
                eps_h, z_l = model.forward_ssl(b_noisy)
                l_ssl, _, _ = m20.compute_ssl_loss(eps_h, z_l, b_noisy)
                # Normalize l_dis scale (~2.5) vs l_ssl (~0.13) using 0.1 * lam so lam in {0.1,0.3,1.0} balances cleanly!
                loss = l_ssl + (0.1 * args.lam) * l_dis
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_sum += float(loss.item()) * bs
            tr_n += bs
        scheduler.step()

        # Validation
        model.eval()
        va_sum, va_ssl_sum, va_dis_sum, va_n = 0.0, 0.0, 0.0, 0
        loc_y, loc_p, ent_y, ent_p, tr_y, tr_p = [], [], [], [], [], []
        val_gen = torch.Generator(device=device); val_gen.manual_seed(9999)
        with torch.no_grad():
            for batch in va_loader:
                bs = batch["batch_size"]
                b_clean = m20.move_batch(batch, device)
                out_dis = model.forward_disorder(b_clean)
                l_dis, _ = m20.compute_flex_loss(out_dis, b_clean, "E5")
                if args.variant == "E9c":
                    l_ssl = torch.tensor(0.0, device=device)
                    loss = l_dis
                else:
                    b_noisy = make_ssl_corrupted_batch(b_clean, device, gen=val_gen)
                    eps_h, z_l = model.forward_ssl(b_noisy)
                    l_ssl, _, _ = m20.compute_ssl_loss(eps_h, z_l, b_noisy)
                    loss = l_ssl + (0.1 * args.lam) * l_dis

                va_sum += float(loss.item()) * bs
                va_ssl_sum += float(l_ssl.item()) * bs
                va_dis_sum += float(l_dis.item()) * bs
                va_n += bs

                dr = b_clean["disp_vec"].float()
                dmag = torch.sqrt(torch.sum(dr * dr, dim=-1) + 1e-10).clamp(max=8.0)
                act = b_clean["is_dis_target"].bool() | (dmag > 0.05)
                loc_y.append(act.cpu().numpy())
                loc_p.append(torch.sigmoid(out_dis["loc_logit"]).cpu().numpy())
                tr_y.append(torch.log1p(b_clean["occ_prod"].float() * dmag * dmag).cpu().numpy())
                tr_p.append(torch.log1p(out_dis["tr_hat"].clamp(min=0.0)).cpu().numpy())
                ent_y.append(b_clean["entropy_norm"].cpu().numpy())
                ent_p.append(out_dis["ent_mu"].cpu().numpy())

        va_l = va_sum / max(1, va_n)
        loc_auc = float(roc_auc_score(np.concatenate(loc_y).astype(int), np.concatenate(loc_p)))
        tr_r = float(pearsonr(np.concatenate(tr_y), np.concatenate(tr_p))[0])
        ent_r = float(pearsonr(np.concatenate(ent_y), np.concatenate(ent_p))[0])
        diag = {
            "val_ssl": round(va_ssl_sum / max(1, va_n), 4),
            "val_dis": round(va_dis_sum / max(1, va_n), 4),
            "loc_auroc": round(loc_auc, 4),
            "cov_trace_r": round(tr_r, 4),
            "ent_r": round(ent_r, 4),
        }
        star = ""
        if va_l < best_va:
            best_va = va_l
            best_ep = ep
            best_diag = diag
            star = "*"
            torch.save(
                {
                    "model_name": tag,
                    "variant": args.variant,
                    "lam": args.lam,
                    "seed": args.seed,
                    "epoch": ep,
                    "val_loss": va_l,
                    "val_diagnostics": diag,
                    "encoder_state_dict": model.encoder.state_dict(),
                    "model_state_dict": model.state_dict(),
                },
                ckpt_path,
            )

        print(
            f"[{tag} s{args.seed}] ep={ep:02d}/{epochs} ({time.time()-ep_t0:.1f}s) "
            f"trL={tr_sum/max(1,tr_n):.4f} vaL={va_l:.4f}{star} | "
            f"ssl={diag['val_ssl']:.4f} dis={diag['val_dis']:.4f} locAUC={loc_auc:.4f} trR={tr_r:.4f} entR={ent_r:.4f}",
            flush=True,
        )

    summary = {
        "model": tag, "variant": args.variant, "lam": args.lam, "seed": args.seed,
        "epochs": epochs, "best_epoch": best_ep, "best_val_loss": round(float(best_va), 5),
        "best_val_diagnostics": best_diag, "elapsed_seconds": round(time.time() - t0, 2),
        "checkpoint": str(ckpt_path),
    }
    with open(out_dir / "pretrain_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[{tag} s{args.seed}] COMPLETE ({(time.time()-t0)/60:.1f} min, best_ep={best_ep}) -> {ckpt_path}", flush=True)


if __name__ == "__main__":
    main()
