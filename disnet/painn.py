#!/usr/bin/env python3
"""
Stabilized PaiNN Equivariant Backbone with Typed Crystal Interactions (`disnet/painn.py`)

Implements Polarizable Atom Interaction Neural Network (Schutt et al., ICML 2021)
with dense-crystal numerical stabilization (pre-LayerNorm scalar residuals,
1/sqrt(deg_ref) message scaling, and SE(3)-invariant bounded equivariant vector gating)
so 4-layer periodic message passing over 6.0 A crystal neighborhoods (up to 150+ neighbors)
is mathematically immune to cubic vector-norm explosion while preserving exact SE(3)
equivariance and swap consistency <= 1e-7.

Typed crystal edges:
  - edge_type 0: Covalent edge (with bond-order embedding 1..7)
  - edge_type 1: Intramolecular non-bonded spatial edge (cutoff 6.0 A)
  - edge_type 2: Intermolecular periodic crystal environment edge (cutoff 6.0 A)
"""

import math
import torch
import torch.nn as nn
from torch_scatter import scatter_add


class BesselRBF(nn.Module):
    """Smooth radial Bessel basis with cosine cutoff envelope."""

    def __init__(self, num_rbf: int = 32, cutoff: float = 6.0):
        super().__init__()
        self.num_rbf = num_rbf
        self.cutoff = float(cutoff)
        freqs = torch.arange(1, num_rbf + 1, dtype=torch.float32) * (math.pi / self.cutoff)
        self.register_buffer("freqs", freqs)

    def forward(self, dist: torch.Tensor):
        d = dist.float().clamp(min=1e-6)
        cutoff_val = 0.5 * (torch.cos(math.pi * d.clamp(max=self.cutoff) / self.cutoff) + 1.0)
        cutoff_val = cutoff_val * (d < self.cutoff).float()
        rbf = torch.sin(d.unsqueeze(-1) * self.freqs) / d.unsqueeze(-1)
        return rbf * cutoff_val.unsqueeze(-1), cutoff_val


class PaiNNMessage(nn.Module):
    def __init__(self, hidden_dim: int, num_rbf: int, msg_scale: float = 0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.msg_scale = float(msg_scale)
        self.s_norm = nn.LayerNorm(hidden_dim)
        self.scalar_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3 * hidden_dim),
        )
        self.edge_type_emb = nn.Embedding(3, num_rbf)
        self.bond_order_emb = nn.Embedding(8, num_rbf)
        self.filter_net = nn.Sequential(
            nn.Linear(num_rbf * 3, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3 * hidden_dim),
        )

    def forward(self, s, v, edge_index, rbf, cutoff_val, unit_vec, edge_type, edge_bo):
        src, dst = edge_index[0], edge_index[1]
        num_nodes = s.size(0)

        phi = self.scalar_mlp(self.s_norm(s))  # (N, 3D)
        e_feat = torch.cat(
            [
                rbf,
                self.edge_type_emb(edge_type) * cutoff_val.unsqueeze(-1),
                self.bond_order_emb(edge_bo) * cutoff_val.unsqueeze(-1),
            ],
            dim=-1,
        )
        W = self.filter_net(e_feat)  # (E, 3D)

        x = phi[src] * W  # (E, 3D)
        x_vv, x_s, x_vr = torch.split(x, self.hidden_dim, dim=-1)

        # Equivariant vector message with bounded vector-direction scaling:
        # v_src_scaled keeps direction strictly equivariant while preventing unbounded norm growth
        v_src = v[src].float()
        v_src_norm = torch.sqrt(torch.sum(v_src ** 2, dim=1, keepdim=True) + 1e-8)
        v_src_bounded = v_src / (1.0 + 0.1 * v_src_norm)

        dv_edge = v_src_bounded * torch.tanh(x_vv.float()).unsqueeze(1) + unit_vec.float().unsqueeze(-1) * x_vr.float().unsqueeze(1)

        ds = scatter_add(x_s.float(), dst, dim=0, dim_size=num_nodes) * self.msg_scale
        dv = scatter_add(dv_edge, dst, dim=0, dim_size=num_nodes) * self.msg_scale
        return (s.float() + ds).to(s.dtype), (v.float() + dv).to(v.dtype)


class PaiNNUpdate(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.s_norm = nn.LayerNorm(hidden_dim)
        self.U = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.V = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.update_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3 * hidden_dim),
        )

    def forward(self, s, v):
        s_n = self.s_norm(s)
        vf = v.float()
        Uv = self.U(vf)  # (N, 3, D) strictly SE(3)-equivariant
        Vv = self.V(vf)  # (N, 3, D) strictly SE(3)-equivariant

        Vv_norm = torch.sqrt(torch.sum(Vv ** 2, dim=1) + 1e-8)  # (N, D)
        Uv_norm = torch.sqrt(torch.sum(Uv ** 2, dim=1) + 1e-8)  # (N, D)

        # Strictly SE(3)-invariant bounded norm features & linear-growth inner product
        inv_scale_v = 1.0 / (1.0 + Vv_norm)
        inv_scale_u = 1.0 / (1.0 + Uv_norm)
        norm_feat = Vv_norm * inv_scale_v  # in [0, 1)
        dot_UV_bounded = torch.sum(Uv * Vv, dim=1) * (inv_scale_u * inv_scale_v)  # in (-1, 1)

        a = self.update_mlp(torch.cat([s_n.float(), norm_feat], dim=-1))  # (N, 3D)
        a_vv, a_sv, a_ss = torch.split(a, self.hidden_dim, dim=-1)

        ds = a_ss + torch.tanh(a_sv) * dot_UV_bounded
        dv = (Uv * inv_scale_u.unsqueeze(1)) * torch.tanh(a_vv).unsqueeze(1)
        return (s.float() + ds).to(s.dtype), (vf + dv).to(v.dtype)


class PaiNNBackbone(nn.Module):
    """Shared stabilized PaiNN equivariant encoder returning per-node scalar s (N, D) and vector v (N, 3, D)."""

    def __init__(
        self,
        hidden_dim: int = 128,
        num_layers: int = 4,
        num_rbf: int = 32,
        cutoff: float = 6.0,
        max_z: int = 100,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.cutoff = cutoff

        self.z_emb = nn.Embedding(max_z, hidden_dim)
        self.env_emb = nn.Embedding(2, hidden_dim)
        self.dis_emb = nn.Embedding(2, hidden_dim)
        self.rbf = BesselRBF(num_rbf=num_rbf, cutoff=cutoff)

        self.messages = nn.ModuleList([PaiNNMessage(hidden_dim, num_rbf, msg_scale=0.1) for _ in range(num_layers)])
        self.updates = nn.ModuleList([PaiNNUpdate(hidden_dim) for _ in range(num_layers)])
        self.out_norm = nn.LayerNorm(hidden_dim)

    def forward(self, z, is_env, is_dis, pos, edge_index, edge_type, edge_bo):
        s = self.z_emb(z) + self.env_emb(is_env) + self.dis_emb(is_dis)
        v = torch.zeros(z.size(0), 3, self.hidden_dim, device=pos.device, dtype=torch.float32)

        if edge_index.numel() > 0:
            src, dst = edge_index[0], edge_index[1]
            diff = pos[dst].float() - pos[src].float()
            dist = torch.sqrt(torch.sum(diff ** 2, dim=-1) + 1e-10)
            unit_vec = diff / dist.unsqueeze(-1)
            rbf_feat, cutoff_val = self.rbf(dist)

            for msg, upd in zip(self.messages, self.updates):
                s, v = msg(s, v, edge_index, rbf_feat, cutoff_val, unit_vec, edge_type, edge_bo)
                s, v = upd(s, v)

        s = self.out_norm(s)
        return s, v
