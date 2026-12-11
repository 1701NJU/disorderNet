#!/usr/bin/env python3
"""
Phase 2 Steps P2-A04 & P2-A05: Unified Pretraining Script for All 5 Matched Models
(20_pretrain_flex_suite.py)

Models (ALL share identical `FlexPaiNNBackbone`, ~990k encoder params, ZERO `is_dis` input,
identical ~59k train crystal budget and identical 30-epoch cosine schedule):
  - E6        : Ordered 59k crystals       | 3D Denoising + Masked Atom Type (SSL)
  - E7        : Disordered 59k (single)    | IDENTICAL 3D Denoising + Masked Atom Type (SSL)
  - E8        : Disordered 59k (single)    | Loc + Disp + Equal-weight C_geo (iso + aniso)
  - E5_nodist : Disordered 59k (single)    | Loc + Disp + Occupancy-weighted C_exp (iso + aniso) + Entropy
  - E5        : Disordered 59k (single)    | Full DisorderNet-Flex (E5_nodist + 128-d D3 Distillation)

Saves best checkpoint (by validation loss) with clean `encoder_state_dict` ready for
downstream thermal expansion & few-shot transfer evaluation (`P2-A06` / `P2-A07`).
"""

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

from disnet.data import DynamicEdgeBatchSampler
from disnet.flex_models import (
    CrystalSSLModel,
    DisorderNetFlexModel,
    MASK_Z_TOKEN,
    radial_log_compress_tensor,
)


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def move_batch(batch: dict, device: torch.device) -> dict:
    return {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


class SingleCrystalStore:
    """In-memory CSR cache for single-conformer periodic 6.0 A graphs (E6 ordered or E7/E8/E5 disordered)."""

    def __init__(self, npz_path: Path, is_disordered: bool):
        self.is_disordered = is_disordered
        with np.load(npz_path, allow_pickle=False) as d:
            self.hnode_ptr = d["hnode_ptr"]
            self.heavy_z = d["heavy_z"]
            self.heavy_pos = d["heavy_pos"]
            self.enode_ptr = d["enode_ptr"]
            self.env_z = d["env_z"]
            self.env_pos = d["env_pos"]
            self.cov_ptr = d["cov_ptr"]
            self.cov_u = d["cov_u"]
            self.cov_v = d["cov_v"]
            self.cov_bt = d["cov_bt"]
            self.intra_ptr = d["intra_ptr"]
            self.intra_u = d["intra_u"]
            self.intra_v = d["intra_v"]
            self.inter_ptr = d["inter_ptr"]
            self.inter_u = d["inter_u"]
            self.inter_e = d["inter_e"]
            if is_disordered:
                self.disp_vec = d["disp_vec"]
                self.is_dis_target = d["is_dis_target"]


class PretrainDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        store: SingleCrystalStore,
        mode: str,
        d3_reps: np.ndarray = None,
        ssl_eval_seed: int = None,
    ):
        self.df = df.reset_index(drop=True)
        self.store = store
        self.mode = mode  # "ssl" or "flex"
        self.d3_reps = d3_reps
        self.ssl_eval_seed = ssl_eval_seed

        self.pre_idx = self.df["pre_idx"].to_numpy(dtype=np.int64)
        self.temp_K = self.df["temperature_K"].fillna(150.0).to_numpy(dtype=np.float32)

        if mode == "flex":
            self.occ_major = self.df["occ_major"].to_numpy(dtype=np.float32)
            self.occ_minor = self.df["occ_minor"].to_numpy(dtype=np.float32)
            self.entropy_norm = self.df["entropy_norm"].to_numpy(dtype=np.float32)
            self.d3_rep_idx = self.df["d3_rep_idx"].to_numpy(dtype=np.int64)

        g = self.pre_idx
        cov_c = store.cov_ptr[g + 1] - store.cov_ptr[g]
        intra_c = store.intra_ptr[g + 1] - store.intra_ptr[g]
        inter_c = store.inter_ptr[g + 1] - store.inter_ptr[g]
        self.edge_counts = 2 * (cov_c + intra_c + inter_c)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> int:
        return idx

    def collate(self, batch_indices: List[int]) -> Dict[str, torch.Tensor]:
        st = self.store
        B = len(batch_indices)
        rng = np.random.default_rng(self.ssl_eval_seed + int(batch_indices[0])) if self.ssl_eval_seed is not None else np.random.default_rng()

        z_list, is_env_list, pos_list = [], [], []
        tgt_idx_list, tgt_batch_list = [], []
        e_src, e_dst, e_type, e_bo = [], [], [], []
        temps = np.empty(B, dtype=np.float32)

        # SSL targets
        ssl_eps_list, ssl_sigma_list, ssl_z_true_list, ssl_mask_list = [], [], [], []
        # Flex targets
        disp_list, is_dis_t_list, occ_prod_list = [], [], []
        ent_arr = np.empty(B, dtype=np.float32)
        d3_rep_arr = np.empty((B, 128), dtype=np.float32) if (self.mode == "flex" and self.d3_reps is not None) else None

        node_offset = 0
        for b_i, idx in enumerate(batch_indices):
            g = int(self.pre_idx[idx])
            temps[b_i] = self.temp_K[idx]

            h0, h1 = int(st.hnode_ptr[g]), int(st.hnode_ptr[g + 1])
            nh = h1 - h0
            hz = st.heavy_z[h0:h1].astype(np.int64).copy()
            hp = st.heavy_pos[h0:h1].astype(np.float32).copy()

            if self.mode == "ssl":
                # Sample per-crystal isotropic noise sigma in [0.05, 0.30] A & 15% atom masking
                sigma = float(rng.uniform(0.05, 0.30))
                eps = rng.normal(0.0, sigma, size=(nh, 3)).astype(np.float32)
                hp = hp + eps
                z_true = hz.copy()
                m_flag = rng.random(nh) < 0.15
                if not np.any(m_flag) and nh > 0:
                    m_flag[int(rng.integers(0, nh))] = True
                hz[m_flag] = MASK_Z_TOKEN
                ssl_eps_list.append(eps / sigma)  # normalized target ~ N(0, I)
                ssl_sigma_list.append(np.full(nh, sigma, dtype=np.float32))
                ssl_z_true_list.append(z_true)
                ssl_mask_list.append(m_flag)
            else:
                dr = st.disp_vec[h0:h1].astype(np.float32)
                is_dt = st.is_dis_target[h0:h1].astype(np.bool_)
                disp_list.append(dr)
                is_dis_t_list.append(is_dt)
                occ_prod_list.append(np.full(nh, float(self.occ_major[idx] * self.occ_minor[idx]), dtype=np.float32))
                ent_arr[b_i] = self.entropy_norm[idx]
                if d3_rep_arr is not None:
                    d3_rep_arr[b_i] = self.d3_reps[int(self.d3_rep_idx[idx])].astype(np.float32)

            e0, e1 = int(st.enode_ptr[g]), int(st.enode_ptr[g + 1])
            ne = e1 - e0
            ez = st.env_z[e0:e1].astype(np.int64)
            ep = st.env_pos[e0:e1].astype(np.float32)

            n_tot = nh + ne
            if ne > 0:
                z_list.append(np.concatenate([hz, ez]))
                ef = np.zeros(n_tot, dtype=np.int64)
                ef[nh:] = 1
                is_env_list.append(ef)
                pos_list.append(np.concatenate([hp, ep], axis=0))
            else:
                z_list.append(hz)
                is_env_list.append(np.zeros(nh, dtype=np.int64))
                pos_list.append(hp)

            tgt_idx_list.append(np.arange(node_offset, node_offset + nh, dtype=np.int64))
            tgt_batch_list.append(np.full(nh, b_i, dtype=np.int64))

            c0, c1 = int(st.cov_ptr[g]), int(st.cov_ptr[g + 1])
            if c1 > c0:
                cu, cv, cbt = st.cov_u[c0:c1].astype(np.int64), st.cov_v[c0:c1].astype(np.int64), st.cov_bt[c0:c1].astype(np.int64)
                s = np.concatenate([cu, cv]) + node_offset
                d = np.concatenate([cv, cu]) + node_offset
                e_src.append(s); e_dst.append(d)
                e_type.append(np.zeros(len(s), dtype=np.int64))
                e_bo.append(np.concatenate([cbt, cbt]))

            i0, i1 = int(st.intra_ptr[g]), int(st.intra_ptr[g + 1])
            if i1 > i0:
                iu, iv = st.intra_u[i0:i1].astype(np.int64), st.intra_v[i0:i1].astype(np.int64)
                s = np.concatenate([iu, iv]) + node_offset
                d = np.concatenate([iv, iu]) + node_offset
                e_src.append(s); e_dst.append(d)
                e_type.append(np.ones(len(s), dtype=np.int64))
                e_bo.append(np.zeros(len(s), dtype=np.int64))

            x0, x1 = int(st.inter_ptr[g]), int(st.inter_ptr[g + 1])
            if ne > 0 and x1 > x0:
                xu, xe = st.inter_u[x0:x1].astype(np.int64), st.inter_e[x0:x1].astype(np.int64) + nh
                s = np.concatenate([xu, xe]) + node_offset
                d = np.concatenate([xe, xu]) + node_offset
                e_src.append(s); e_dst.append(d)
                e_type.append(np.full(len(s), 2, dtype=np.int64))
                e_bo.append(np.zeros(len(s), dtype=np.int64))

            node_offset += n_tot

        if e_src:
            ei = np.stack([np.concatenate(e_src), np.concatenate(e_dst)], axis=0)
            et = np.concatenate(e_type)
            eb = np.concatenate(e_bo)
        else:
            ei = np.zeros((2, 0), dtype=np.int64)
            et = np.zeros((0,), dtype=np.int64)
            eb = np.zeros((0,), dtype=np.int64)

        out = {
            "batch_size": B,
            "z": torch.from_numpy(np.concatenate(z_list)),
            "is_env": torch.from_numpy(np.concatenate(is_env_list)),
            "pos": torch.from_numpy(np.concatenate(pos_list, axis=0)),
            "edge_index": torch.from_numpy(ei),
            "edge_type": torch.from_numpy(et),
            "edge_bo": torch.from_numpy(eb),
            "target_idx": torch.from_numpy(np.concatenate(tgt_idx_list)),
            "target_batch": torch.from_numpy(np.concatenate(tgt_batch_list)),
            "temp_K": torch.from_numpy(temps),
        }
        if self.mode == "ssl":
            out["ssl_eps_norm"] = torch.from_numpy(np.concatenate(ssl_eps_list, axis=0))
            out["ssl_z_true"] = torch.from_numpy(np.concatenate(ssl_z_true_list))
            out["ssl_mask"] = torch.from_numpy(np.concatenate(ssl_mask_list))
        else:
            out["disp_vec"] = torch.from_numpy(np.concatenate(disp_list, axis=0))
            out["is_dis_target"] = torch.from_numpy(np.concatenate(is_dis_t_list))
            out["occ_prod"] = torch.from_numpy(np.concatenate(occ_prod_list))
            out["entropy_norm"] = torch.from_numpy(ent_arr)
            if d3_rep_arr is not None:
                out["d3_rep"] = torch.from_numpy(d3_rep_arr)
        return out


def compute_ssl_loss(eps_hat, z_logits, batch):
    l_den = F.smooth_l1_loss(eps_hat, batch["ssl_eps_norm"], beta=1.0)
    m = batch["ssl_mask"]
    if torch.any(m):
        z_t = batch["ssl_z_true"][m].clamp(min=0, max=99)
        l_cls = F.cross_entropy(z_logits[m], z_t)
    else:
        l_cls = torch.tensor(0.0, device=eps_hat.device)
    return l_den + 0.5 * l_cls, l_den, l_cls


def compute_flex_loss(out: dict, batch: dict, model_name: str):
    """
    Exact Configurational Fluctuation Learning multi-task loss:
      - E8        : w_loc=1.0, w_disp=1.0, w_iso=1.0, w_aniso=2.0, w_ent=0.0, w_dist=0.0 (C_geo = 0.25 dr dr^T)
      - E5_nodist : w_loc=1.0, w_disp=1.0, w_iso=1.0, w_aniso=2.0, w_ent=0.5, w_dist=0.0 (C_exp = pA pB dr dr^T)
      - E5        : w_loc=1.0, w_disp=1.0, w_iso=1.0, w_aniso=2.0, w_ent=0.5, w_dist=0.5 (C_exp + D3 distill)
    """
    dr_raw = batch["disp_vec"].float()  # (Nt, 3) exact minimum-norm displacement
    disp_mag_raw = torch.sqrt(torch.sum(dr_raw * dr_raw, dim=-1) + 1e-10)
    # Smoothly cap extreme >8 A whole-molecule flips while preserving exact 3D direction!
    disp_mag = disp_mag_raw.clamp(max=8.0)
    dr = dr_raw * (disp_mag / (disp_mag_raw + 1e-8)).unsqueeze(-1)
    is_active = batch["is_dis_target"].bool() | (disp_mag_raw > 0.05)

    # 1. Localization (PU-aware soft BCE: unreported atoms are NOT forced as hard rigid negatives!)
    y_loc = torch.where(is_active, 1.0, 0.03)
    w_loc_a = torch.where(is_active, 1.0, 0.25)
    l_loc = torch.sum(F.binary_cross_entropy_with_logits(out["loc_logit"], y_loc, reduction="none") * w_loc_a) / w_loc_a.sum().clamp(min=1.0)

    # 2. Displacement magnitude log(1 + ||dr||) with calibrated aleatoric uncertainty
    y_disp = torch.log1p(disp_mag.clamp(max=10.0))
    w_reg = torch.where(is_active, 1.0, 0.15)
    err_disp = F.smooth_l1_loss(out["disp_mu"], y_disp, beta=0.25, reduction="none")
    nll_disp = 0.5 * (torch.exp(-out["disp_logvar"]) * err_disp + 0.15 * out["disp_logvar"]) + 0.5 * err_disp
    l_disp = torch.sum(nll_disp * w_reg) / w_reg.sum().clamp(min=1.0)

    # 3. Target covariance C_gt: equal-weight 0.25 (E8) vs true occupancy pA*pB (E5_nodist, E5)
    if model_name == "E8":
        factor = torch.full_like(disp_mag, 0.25)
    else:
        factor = batch["occ_prod"].float()

    eye3 = torch.eye(3, device=dr.device, dtype=torch.float32)
    C_gt = factor.view(-1, 1, 1) * torch.einsum("ni,nj->nij", dr, dr)
    tr_gt = factor * (disp_mag ** 2)
    C_dev_gt = C_gt - (tr_gt / 3.0).view(-1, 1, 1) * eye3.unsqueeze(0)

    # 3a. Isotropic covariance trace loss
    l_iso_per = F.smooth_l1_loss(torch.log1p(out["tr_hat"].clamp(min=0.0)), torch.log1p(tr_gt), beta=0.25, reduction="none")
    l_iso = torch.sum(l_iso_per * w_reg) / w_reg.sum().clamp(min=1.0)

    # 3b. Anisotropic deviatoric directional covariance loss (equivariant radial log-compression!)
    # Scaled by 5.0 so normalized anisotropic loss magnitude matches isotropic & localization terms
    w_aniso_a = torch.where(is_active, 1.0, 0.10)
    dev_diff = radial_log_compress_tensor(out["C_dev_hat"]) - radial_log_compress_tensor(C_dev_gt)
    frob2 = torch.sum(dev_diff * dev_diff, dim=(-2, -1))
    l_aniso = 5.0 * torch.sum(frob2 * w_aniso_a) / w_aniso_a.sum().clamp(min=1.0)

    # 4. Region-level occupancy entropy H / ln(2) with aleatoric uncertainty (E5_nodist & E5 ONLY!)
    if model_name in ("E5_nodist", "E5"):
        y_ent = batch["entropy_norm"].float()
        err_ent = F.smooth_l1_loss(out["ent_mu"], y_ent, beta=0.2, reduction="none")
        l_ent = torch.mean(0.5 * (torch.exp(-out["ent_logvar"]) * err_ent + 0.15 * out["ent_logvar"]) + 0.5 * err_ent)
        w_ent = 0.5
    else:
        l_ent = torch.tensor(0.0, device=dr.device)
        w_ent = 0.0

    # 5. D3 Teacher Representation Distillation (128-dim, E5 ONLY!)
    if model_name == "E5":
        z_t = batch["d3_rep"].float()
        z_s = out["distill_vec"].float()
        cos_loss = 1.0 - F.cosine_similarity(z_s, z_t, dim=-1).mean()
        z_sn = F.layer_norm(z_s, (z_s.size(-1),))
        z_tn = F.layer_norm(z_t, (z_t.size(-1),))
        l_dist = cos_loss + 0.5 * F.smooth_l1_loss(z_sn, z_tn, beta=0.5)
        w_dist = 0.5
    else:
        l_dist = torch.tensor(0.0, device=dr.device)
        w_dist = 0.0

    total = 1.0 * l_loc + 1.0 * l_disp + 1.0 * l_iso + 2.0 * l_aniso + w_ent * l_ent + w_dist * l_dist
    return total, {
        "loc": float(l_loc.item()),
        "disp": float(l_disp.item()),
        "iso": float(l_iso.item()),
        "aniso": float(l_aniso.item()),
        "ent": float(l_ent.item()),
        "dist": float(l_dist.item()),
    }


def main():
    parser = argparse.ArgumentParser(description="Pretrain Phase-2 matched crystal encoder suite.")
    parser.add_argument("--model", required=True, choices=["E6", "E7", "E8", "E5_nodist", "E5"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max-edges", type=int, default=220000)
    parser.add_argument("--pre-dir", default="/data/disorderGNN/phase2/pretrain_data")
    parser.add_argument("--out-root", default="/data/disorderGNN/phase2/pretrained_models")
    args = parser.parse_args()

    seed_everything(args.seed)
    t0 = time.time()
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    pre_dir = Path(args.pre_dir).resolve()
    out_dir = Path(args.out_root).resolve() / args.model / f"seed_{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    is_ssl = args.model in ("E6", "E7")
    if args.model == "E6":
        df = pq.read_table(pre_dir / "e6_ordered_index.parquet").to_pandas()
        store = SingleCrystalStore(pre_dir / "e6_ordered_graphs.npz", is_disordered=False)
        d3_reps = None
    else:
        df = pq.read_table(pre_dir / "flex_disordered_index.parquet").to_pandas()
        store = SingleCrystalStore(pre_dir / "flex_disordered_graphs.npz", is_disordered=True)
        if args.model == "E5":
            with np.load(pre_dir / "d3_teacher_reps.npz", allow_pickle=False) as d3z:
                # Use matched seed D3 teacher rep (or seed 42 fallback)
                k = f"d3_rep_s{args.seed}" if f"d3_rep_s{args.seed}" in d3z else "d3_rep_s42"
                d3_reps = d3z[k]
        else:
            d3_reps = None

    df_tr = df[df["split"] == "train"].reset_index(drop=True)
    df_va = df[df["split"] == "val"].reset_index(drop=True)

    mode = "ssl" if is_ssl else "flex"
    ds_tr = PretrainDataset(df_tr, store, mode=mode, d3_reps=d3_reps, ssl_eval_seed=None)
    ds_va = PretrainDataset(df_va, store, mode=mode, d3_reps=d3_reps, ssl_eval_seed=999 if is_ssl else None)

    model = (CrystalSSLModel() if is_ssl else DisorderNetFlexModel()).to(device)
    n_tot = sum(p.numel() for p in model.parameters())
    n_enc = sum(p.numel() for p in model.encoder.parameters())
    print(f"[{args.model} s{args.seed}] device={device} | train={len(df_tr):,} | val={len(df_va):,} | enc_params={n_enc:,} | tot_params={n_tot:,}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    warmup = 3
    def lr_lambda(ep):
        if ep < warmup:
            return float(ep + 1) / float(warmup)
        prog = float(ep - warmup) / max(1.0, float(args.epochs - warmup))
        return max(0.02, 0.5 * (1.0 + math.cos(math.pi * prog)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    va_sampler = DynamicEdgeBatchSampler(ds_va.edge_counts, max_edges=args.max_edges, max_batch_size=128, shuffle=False, seed=0)
    va_loader = DataLoader(ds_va, batch_sampler=va_sampler, num_workers=4, collate_fn=ds_va.collate, pin_memory=True)

    best_val = float("inf")
    best_ep = 0
    best_metrics = {}
    ckpt_path = out_dir / "best_pretrained.pt"

    for ep in range(1, args.epochs + 1):
        ep_t0 = time.time()
        model.train()
        tr_sampler = DynamicEdgeBatchSampler(ds_tr.edge_counts, max_edges=args.max_edges, max_batch_size=128, shuffle=True, seed=args.seed * 100 + ep)
        tr_loader = DataLoader(ds_tr, batch_sampler=tr_sampler, num_workers=4, collate_fn=ds_tr.collate, pin_memory=True)

        tr_sum, tr_n = 0.0, 0
        for batch in tr_loader:
            bs = batch["batch_size"]
            b_dev = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            if is_ssl:
                eps_h, z_l = model(b_dev)
                loss, _, _ = compute_ssl_loss(eps_h, z_l, b_dev)
            else:
                out = model(b_dev)
                loss, _ = compute_flex_loss(out, b_dev, args.model)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_sum += float(loss.item()) * bs
            tr_n += bs
        scheduler.step()

        # Validation + rich diagnostic metrics
        model.eval()
        va_sum, va_n = 0.0, 0
        diag = {}
        if is_ssl:
            den_sum, cls_acc_hit, cls_cnt = 0.0, 0, 0
            with torch.no_grad():
                for batch in va_loader:
                    bs = batch["batch_size"]
                    b_dev = move_batch(batch, device)
                    eps_h, z_l = model(b_dev)
                    loss, ld, _ = compute_ssl_loss(eps_h, z_l, b_dev)
                    va_sum += float(loss.item()) * bs
                    den_sum += float(ld.item()) * bs
                    va_n += bs
                    m = b_dev["ssl_mask"]
                    if torch.any(m):
                        pred_z = z_l[m].argmax(dim=-1)
                        cls_acc_hit += int((pred_z == b_dev["ssl_z_true"][m]).sum().item())
                        cls_cnt += int(m.sum().item())
            va_loss = va_sum / max(1, va_n)
            diag = {"val_denoise": round(den_sum / max(1, va_n), 4), "val_mask_acc": round(cls_acc_hit / max(1, cls_cnt), 4)}
            diag_str = f"den={diag['val_denoise']:.4f} maskAcc={diag['val_mask_acc']*100:.1f}%"
        else:
            loc_y, loc_p = [], []
            tr_y, tr_p = [], []
            ent_y, ent_p = [], []
            dir_cos_list = []
            parts_acc = {k: 0.0 for k in ("loc", "disp", "iso", "aniso", "ent", "dist")}
            with torch.no_grad():
                for batch in va_loader:
                    bs = batch["batch_size"]
                    b_dev = move_batch(batch, device)
                    out = model(b_dev)
                    loss, parts = compute_flex_loss(out, b_dev, args.model)
                    va_sum += float(loss.item()) * bs
                    va_n += bs
                    for k, v in parts.items():
                        parts_acc[k] += v * bs

                    dr = b_dev["disp_vec"].float()
                    dmag = torch.sqrt(torch.sum(dr * dr, dim=-1) + 1e-10)
                    act = b_dev["is_dis_target"].bool() | (dmag > 0.05)
                    loc_y.append(act.cpu().numpy())
                    loc_p.append(torch.sigmoid(out["loc_logit"]).cpu().numpy())
                    fac = torch.full_like(dmag, 0.25) if args.model == "E8" else b_dev["occ_prod"].float()
                    tr_y.append(torch.log1p(fac * dmag * dmag).cpu().numpy())
                    tr_p.append(torch.log1p(out["tr_hat"].clamp(min=0.0)).cpu().numpy())
                    if args.model in ("E5_nodist", "E5"):
                        ent_y.append(b_dev["entropy_norm"].cpu().numpy())
                        ent_p.append(out["ent_mu"].cpu().numpy())

                    # Principal displacement direction alignment |v_max(C_hat) . dr_hat| on displaced atoms (>0.3 A)
                    big = dmag > 0.30
                    if torch.any(big):
                        C_b = out["C_hat"][big]
                        _, evecs = torch.linalg.eigh(C_b)
                        v_max = evecs[:, :, -1]  # top eigenvector of predicted PSD covariance!
                        u_gt = dr[big] / dmag[big].unsqueeze(-1)
                        cos_v = torch.abs(torch.sum(v_max * u_gt, dim=-1)).cpu().numpy()
                        dir_cos_list.append(cos_v)

            va_loss = va_sum / max(1, va_n)
            ly = np.concatenate(loc_y).astype(int)
            lp = np.concatenate(loc_p)
            ty = np.concatenate(tr_y)
            tp = np.concatenate(tr_p)
            dcos = float(np.mean(np.concatenate(dir_cos_list))) if dir_cos_list else 0.0
            loc_auc = float(roc_auc_score(ly, lp))
            tr_r = float(pearsonr(ty, tp)[0])
            ent_r = float(pearsonr(np.concatenate(ent_y), np.concatenate(ent_p))[0]) if ent_y else 0.0
            diag = {
                "loc_auroc": round(loc_auc, 4),
                "cov_trace_r": round(tr_r, 4),
                "cov_top_dir_cos": round(dcos, 4),  # random 3D unit vector baseline = 0.5000!
                "ent_r": round(ent_r, 4),
                **{f"loss_{k}": round(v / max(1, va_n), 4) for k, v in parts_acc.items()},
            }
            diag_str = f"locAUC={loc_auc:.4f} trR={tr_r:.4f} dirCos={dcos:.4f} anisoL={diag['loss_aniso']:.4f} entR={ent_r:.4f}"

        star = ""
        if va_loss < best_val:
            best_val = va_loss
            best_ep = ep
            best_metrics = diag
            star = "*"
            torch.save(
                {
                    "model_name": args.model,
                    "seed": args.seed,
                    "epoch": ep,
                    "val_loss": va_loss,
                    "val_diagnostics": diag,
                    "encoder_state_dict": model.encoder.state_dict(),
                    "model_state_dict": model.state_dict(),
                },
                ckpt_path,
            )

        print(
            f"[{args.model} s{args.seed}] ep={ep:02d}/{args.epochs} ({time.time()-ep_t0:.1f}s) "
            f"trL={tr_sum/max(1,tr_n):.4f} vaL={va_loss:.4f}{star} | {diag_str}",
            flush=True,
        )

    summary = {
        "model": args.model,
        "seed": args.seed,
        "n_train": int(len(df_tr)),
        "n_val": int(len(df_va)),
        "epochs": args.epochs,
        "best_epoch": best_ep,
        "best_val_loss": round(float(best_val), 5),
        "best_val_diagnostics": best_metrics,
        "elapsed_seconds": round(time.time() - t0, 2),
        "checkpoint": str(ckpt_path),
    }
    with open(out_dir / "pretrain_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[{args.model} s{args.seed}] PRETRAINING COMPLETE ({(time.time()-t0)/60:.1f} min, best_ep={best_ep}) -> {ckpt_path}", flush=True)


if __name__ == "__main__":
    main()
