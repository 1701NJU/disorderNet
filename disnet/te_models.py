#!/usr/bin/env python3
"""
Phase 2 Anisotropic Thermal Expansion Dataset, Graph Store & SE(3)-Equivariant
Neumann-Symmetrized PaiNN Predictor (`disnet/te_models.py`)

Supports identical architecture across:
  - E1: Randomly initialized PaiNNBackbone (full training)
  - E2: Phase-1 D3 pre-trained PaiNNBackbone (FROZEN encoder, head-only training)
  - E3: Phase-1 D3 pre-trained PaiNNBackbone (full fine-tuning)
  - (Future E5 / E_ord: DisorderNet-Flex & Ordered-Crystal pre-trained encoders)

Key physics guarantees:
  1. Single-structure ordinary CIF input ONLY (is_dis = 0 everywhere; ZERO disorder info!)
  2. Exact SO(3) equivariance of predicted 3x3 symmetric thermal expansion tensor:
       alpha_hat(R X) = R alpha_hat(X) R^T
  3. Exact Neumann's Principle crystal symmetry enforcement via point-group averaging:
       alpha_hat = (1/|G|) sum_{g in G} R_g alpha_mol R_g^T
"""

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torch_scatter import scatter_add, scatter_mean

from disnet.models import TemperatureEncoder, scatter_softmax
from disnet.painn import PaiNNBackbone

SCALE_MK = 100.0  # Scale MK^-1 targets by 1/100 so regression targets are O(1)

TIER_WEIGHTS = {
    "tier_1_gold": 1.0,
    "tier_2_multiT_clean": 1.0,
    "tier_3_twoT_clean": 0.65,
    "tier_4_noisy_extreme": 0.15,
}


class TEGraphStore:
    """In-memory CSR cache for single-structure periodic thermal expansion crystal graphs."""

    def __init__(self, npz_path: Path):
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
            self.pg_ptr = d["pg_ptr"]
            self.pg_rots = d["pg_rots"]
            self.alpha_tensor = d["alpha_tensor"]


class ThermalExpansionDataset(Dataset):
    def __init__(self, df: pd.DataFrame, store: TEGraphStore, use_tier_weights: bool = True):
        self.df = df.reset_index(drop=True)
        self.store = store
        self.sample_idx = self.df["sample_idx"].to_numpy(dtype=np.int64)
        self.temp_K = self.df["t_min_K"].fillna(150.0).to_numpy(dtype=np.float32)
        self.y_scalars = self.df[["pub_alpha_V", "pub_alpha_min", "pub_alpha_mid", "pub_alpha_max"]].to_numpy(dtype=np.float32)
        self.tensor_valid = self.df["tensor_valid"].to_numpy(dtype=np.bool_)
        if use_tier_weights:
            self.weights = np.array(
                [TIER_WEIGHTS.get(t, 0.5) for t in self.df["quality_tier"]], dtype=np.float32
            )
        else:
            self.weights = np.ones(len(self.df), dtype=np.float32)

        g = self.sample_idx
        cov_c = self.store.cov_ptr[g + 1] - self.store.cov_ptr[g]
        intra_c = self.store.intra_ptr[g + 1] - self.store.intra_ptr[g]
        inter_c = self.store.inter_ptr[g + 1] - self.store.inter_ptr[g]
        self.edge_counts = 2 * (cov_c + intra_c + inter_c)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> int:
        return idx

    def collate(self, batch_indices: List[int]) -> Dict[str, torch.Tensor]:
        st = self.store
        B = len(batch_indices)

        z_list, is_env_list, pos_list = [], [], []
        tgt_idx_list, tgt_batch_list = [], []
        e_src, e_dst, e_type, e_bo = [], [], [], []
        pg_rots_list, pg_batch_list = [], []

        y_sc = np.empty((B, 4), dtype=np.float32)
        y_ten = np.empty((B, 3, 3), dtype=np.float32)
        t_val = np.empty(B, dtype=np.bool_)
        w_arr = np.empty(B, dtype=np.float32)
        temps = np.empty(B, dtype=np.float32)

        node_offset = 0
        for b_i, idx in enumerate(batch_indices):
            g = int(self.sample_idx[idx])
            y_sc[b_i] = self.y_scalars[idx]
            y_ten[b_i] = st.alpha_tensor[g]
            t_val[b_i] = self.tensor_valid[idx]
            w_arr[b_i] = self.weights[idx]
            temps[b_i] = self.temp_K[idx]

            h0, h1 = int(st.hnode_ptr[g]), int(st.hnode_ptr[g + 1])
            nh = h1 - h0
            hz = st.heavy_z[h0:h1]
            hp = st.heavy_pos[h0:h1]

            e0, e1 = int(st.enode_ptr[g]), int(st.enode_ptr[g + 1])
            ne = e1 - e0
            ez = st.env_z[e0:e1]
            ep = st.env_pos[e0:e1]

            n_tot = nh + ne
            if ne > 0:
                z_list.append(np.concatenate([hz, ez]))
                env_flag = np.zeros(n_tot, dtype=np.int64)
                env_flag[nh:] = 1
                is_env_list.append(env_flag)
                pos_list.append(np.concatenate([hp, ep], axis=0))
            else:
                z_list.append(hz)
                is_env_list.append(np.zeros(nh, dtype=np.int64))
                pos_list.append(hp)

            tgt_idx_list.append(np.arange(node_offset, node_offset + nh, dtype=np.int64))
            tgt_batch_list.append(np.full(nh, b_i, dtype=np.int64))

            # Covalent edges (edge_type=0, edge_bo=1..7)
            c0, c1 = int(st.cov_ptr[g]), int(st.cov_ptr[g + 1])
            if c1 > c0:
                cu = st.cov_u[c0:c1].astype(np.int64)
                cv = st.cov_v[c0:c1].astype(np.int64)
                cbt = st.cov_bt[c0:c1].astype(np.int64)
                s = np.concatenate([cu, cv]) + node_offset
                d = np.concatenate([cv, cu]) + node_offset
                e_src.append(s); e_dst.append(d)
                e_type.append(np.zeros(len(s), dtype=np.int64))
                e_bo.append(np.concatenate([cbt, cbt]))

            # Intramolecular non-bonded edges (edge_type=1, edge_bo=0)
            i0, i1 = int(st.intra_ptr[g]), int(st.intra_ptr[g + 1])
            if i1 > i0:
                iu = st.intra_u[i0:i1].astype(np.int64)
                iv = st.intra_v[i0:i1].astype(np.int64)
                s = np.concatenate([iu, iv]) + node_offset
                d = np.concatenate([iv, iu]) + node_offset
                e_src.append(s); e_dst.append(d)
                e_type.append(np.ones(len(s), dtype=np.int64))
                e_bo.append(np.zeros(len(s), dtype=np.int64))

            # Intermolecular periodic edges (edge_type=2, edge_bo=0)
            x0, x1 = int(st.inter_ptr[g]), int(st.inter_ptr[g + 1])
            if ne > 0 and x1 > x0:
                xu = st.inter_u[x0:x1].astype(np.int64)
                xe = st.inter_e[x0:x1].astype(np.int64) + nh
                s = np.concatenate([xu, xe]) + node_offset
                d = np.concatenate([xe, xu]) + node_offset
                e_src.append(s); e_dst.append(d)
                e_type.append(np.full(len(s), 2, dtype=np.int64))
                e_bo.append(np.zeros(len(s), dtype=np.int64))

            # Crystal point-group operators for exact Neumann symmetrization
            p0, p1 = int(st.pg_ptr[g]), int(st.pg_ptr[g + 1])
            pg_r = st.pg_rots[p0:p1]
            pg_rots_list.append(pg_r)
            pg_batch_list.append(np.full(len(pg_r), b_i, dtype=np.int64))

            node_offset += n_tot

        z_all = np.concatenate(z_list).astype(np.int64)
        is_env_all = np.concatenate(is_env_list)
        # CRITICAL: Zero disorder labels for ordinary single-structure CIF input!
        is_dis_all = np.zeros_like(is_env_all)

        if e_src:
            ei = np.stack([np.concatenate(e_src), np.concatenate(e_dst)], axis=0)
            et = np.concatenate(e_type)
            eb = np.concatenate(e_bo)
        else:
            ei = np.zeros((2, 0), dtype=np.int64)
            et = np.zeros((0,), dtype=np.int64)
            eb = np.zeros((0,), dtype=np.int64)

        return {
            "batch_size": B,
            "z": torch.from_numpy(z_all),
            "is_env": torch.from_numpy(is_env_all),
            "is_dis": torch.from_numpy(is_dis_all),
            "pos": torch.from_numpy(np.concatenate(pos_list, axis=0)),
            "edge_index": torch.from_numpy(ei),
            "edge_type": torch.from_numpy(et),
            "edge_bo": torch.from_numpy(eb),
            "target_idx": torch.from_numpy(np.concatenate(tgt_idx_list)),
            "target_batch": torch.from_numpy(np.concatenate(tgt_batch_list)),
            "pg_rots": torch.from_numpy(np.concatenate(pg_rots_list, axis=0)),
            "pg_batch": torch.from_numpy(np.concatenate(pg_batch_list)),
            "temp_K": torch.from_numpy(temps),
            "y_scalars": torch.from_numpy(y_sc),
            "y_tensor": torch.from_numpy(y_ten),
            "tensor_valid": torch.from_numpy(t_val),
            "sample_weight": torch.from_numpy(w_arr),
        }


class ThermalExpansionPaiNN(nn.Module):
    """
    Single-structure crystal encoder (PaiNNBackbone) + exact SO(3)-equivariant,
    Neumann-symmetrized 3x3 thermal expansion tensor & scalar principal-axis head.
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        num_layers: int = 4,
        num_rbf: int = 32,
        cutoff: float = 6.0,
        tensor_channels: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.encoder = PaiNNBackbone(
            hidden_dim=hidden_dim, num_layers=num_layers, num_rbf=num_rbf, cutoff=cutoff
        )
        self.temp_enc = TemperatureEncoder(hidden_dim)

        # Invariant atom fusion (scalar s + SE(3)-invariant vector norm ||v||)
        self.v_norm_proj = nn.Linear(hidden_dim, hidden_dim)
        self.atom_norm = nn.LayerNorm(hidden_dim)
        self.atom_attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        # Equivariant traceless symmetric tensor branch (U, W linear with bias=False -> exact SO(3))
        self.tensor_U = nn.Linear(hidden_dim, tensor_channels, bias=False)
        self.tensor_W = nn.Linear(hidden_dim, tensor_channels, bias=False)
        self.tensor_gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, tensor_channels),
        )

        # Crystal-level invariant fusion (attn + mean + std-proxy + T)
        self.crys_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )

        # Trace head for isotropic part of 3x3 tensor (units: 100 MK^-1)
        self.trace_head = nn.Linear(hidden_dim, 1)

        # Smooth SO(3)-invariant scalar head conditioned on tensor invariants (trace, sqrt(J2), cbrt(J3))
        # Outputs [alpha_V, alpha_min, alpha_mid, alpha_max] in units of 100 MK^-1
        self.scalar_head = nn.Sequential(
            nn.Linear(hidden_dim + 3, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 4),
        )

    def load_d3_encoder(self, ckpt_path: Path, freeze: bool = False):
        """Load ONLY the single-structure PaiNNBackbone weights from a trained Phase-1 D3 checkpoint."""
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ckpt["model_state_dict"]
        enc_sd = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
        missing, unexpected = self.encoder.load_state_dict(enc_sd, strict=True)
        assert not missing and not unexpected, f"Encoder mismatch: missing={missing}, unexpected={unexpected}"
        self.freeze_encoder = bool(freeze)
        if freeze:
            for p in self.encoder.parameters():
                p.requires_grad = False
            self.encoder.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if getattr(self, "freeze_encoder", False):
            self.encoder.eval()
        return self

    def forward(self, batch: Dict[str, torch.Tensor]):
        bs = batch["batch_size"]
        t_idx = batch["target_idx"]
        t_batch = batch["target_batch"]

        if getattr(self, "freeze_encoder", False):
            with torch.no_grad():
                s_all, v_all = self.encoder(
                    batch["z"], batch["is_env"], batch["is_dis"],
                    batch["pos"], batch["edge_index"], batch["edge_type"], batch["edge_bo"],
                )
            s_tgt = s_all[t_idx].detach()
            v_tgt = v_all[t_idx].detach()
        else:
            s_all, v_all = self.encoder(
                batch["z"], batch["is_env"], batch["is_dis"],
                batch["pos"], batch["edge_index"], batch["edge_type"], batch["edge_bo"],
            )
            s_tgt = s_all[t_idx]
            v_tgt = v_all[t_idx]

        # 1. Atom-level invariant representation
        v_f = v_tgt.float()
        v_norm = torch.sqrt(torch.sum(v_f ** 2, dim=1) + 1e-8)  # (Nt, D)
        h = self.atom_norm(s_tgt.float() + self.v_norm_proj(v_norm))  # (Nt, D)
        attn_w = scatter_softmax(self.atom_attn(h).squeeze(-1), t_batch, bs)  # (Nt,)

        h_attn = scatter_add(h * attn_w.unsqueeze(-1), t_batch, dim=0, dim_size=bs)
        h_mean = scatter_mean(h, t_batch, dim=0, dim_size=bs)
        t_feat = self.temp_enc(batch["temp_K"])
        z_crys = self.crys_mlp(torch.cat([h_attn, h_mean, t_feat], dim=-1))  # (B, D)

        # 2. Exact SO(3)-equivariant traceless symmetric deviatoric tensor per atom
        U = self.tensor_U(v_f)  # (Nt, 3, C)
        W = self.tensor_W(v_f)  # (Nt, 3, C)
        u_norm = torch.sqrt(torch.sum(U ** 2, dim=1, keepdim=True) + 1e-8)
        w_norm = torch.sqrt(torch.sum(W ** 2, dim=1, keepdim=True) + 1e-8)
        U_b = U / (1.0 + u_norm)
        W_b = W / (1.0 + w_norm)

        g_w = self.tensor_gate(h)  # (Nt, C)
        # Outer product summed over channels -> (Nt, 3, 3)
        M_atom = torch.einsum("nc,nic,njc->nij", g_w, U_b, W_b)
        D_atom = 0.5 * (M_atom + M_atom.transpose(-1, -2))
        eye3 = torch.eye(3, device=h.device, dtype=torch.float32)
        tr_atom = D_atom[:, 0, 0] + D_atom[:, 1, 1] + D_atom[:, 2, 2]
        D_atom = D_atom - (tr_atom / 3.0).view(-1, 1, 1) * eye3.unsqueeze(0)

        # Attention pool deviatoric tensor over central molecule -> (B, 3, 3)
        D_mol = scatter_add(D_atom * attn_w.view(-1, 1, 1), t_batch, dim=0, dim_size=bs)

        alpha_v_ten = self.trace_head(z_crys).squeeze(-1)  # (B,) in units of 100 MK^-1
        alpha_mol = (alpha_v_ten / 3.0).view(bs, 1, 1) * eye3.unsqueeze(0) + D_mol

        # 3. Exact Neumann's Principle point-group symmetrization: avg_g R_g alpha_mol R_g^T
        pg_rots = batch["pg_rots"].float()  # (N_pg, 3, 3)
        pg_batch = batch["pg_batch"]        # (N_pg,)
        alpha_rot = torch.einsum("gij,gjk,glk->gil", pg_rots, alpha_mol[pg_batch], pg_rots)
        alpha_sym = scatter_mean(alpha_rot, pg_batch, dim=0, dim_size=bs)
        alpha_sym = 0.5 * (alpha_sym + alpha_sym.transpose(-1, -2))  # (B, 3, 3)

        # 4. Smooth polynomial invariants of the Neumann-symmetrized deviatoric tensor (ZERO eigvalsh backward!)
        tr_sym = alpha_sym[:, 0, 0] + alpha_sym[:, 1, 1] + alpha_sym[:, 2, 2]
        D_sym = alpha_sym - (tr_sym / 3.0).view(bs, 1, 1) * eye3.unsqueeze(0)
        J2 = 0.5 * torch.sum(D_sym * D_sym, dim=(-2, -1))  # >= 0
        s_aniso = torch.sqrt(J2 + 1e-6)
        det_D = torch.linalg.det(D_sym)
        cbrt_J3 = torch.sign(det_D) * torch.pow(torch.abs(det_D) + 1e-9, 1.0 / 3.0)

        inv_feats = torch.stack([tr_sym, s_aniso, cbrt_J3], dim=-1)  # (B, 3)
        scalars_hat = self.scalar_head(torch.cat([z_crys, inv_feats], dim=-1))  # (B, 4) in units of 100 MK^-1

        return scalars_hat, alpha_sym
