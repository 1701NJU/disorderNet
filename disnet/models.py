#!/usr/bin/env python3
"""
Phase 1 Neural Model Suite (`disnet/models.py`)

Unified implementation of all six neural models under strictly controlled hyperparameters:
  - B3: PaiNN (isolated) + Dual-Conformer Encoder (graph-level pooling, antisymmetric head)
  - B4: Periodic PaiNN + Dual-Conformer Encoder (adds 6.0 A periodic crystal environment)
  - B5: Periodic PaiNN + DeepSets (permutation-invariant conformer-set aggregation + antisymmetric head)
  - D1: DisorderNet without crystal environment (isolated PaiNN + Module B Atomic Differential)
  - D2: DisorderNet without temperature (periodic PaiNN + Module B Atomic Differential, no T)
  - D3: Full DisorderNet V1 (periodic 3-edge PaiNN + Module B Atomic Differential + T + Module D)

Every model structurally guarantees exact conformer-swap antisymmetry:
    d_AB(A, B) = -d_AB(B, A),   p_hat_A(A, B) = 1 - p_hat_A(B, A)
to floating-point precision (<= 1e-6).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_add, scatter_mean

from disnet.painn import BesselRBF, PaiNNBackbone


def scatter_softmax(scores: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    # Numerically stable FP32 scatter softmax over graph nodes
    s = scores.float()
    # Subtract per-graph max via simple loop-free max? Use torch.zeros + scatter_reduce('amax')
    max_per_g = torch.full((dim_size,), -1e9, device=s.device, dtype=torch.float32)
    max_per_g.scatter_reduce_(0, index, s, reduce="amax", include_self=False)
    exp_s = torch.exp((s - max_per_g[index]).clamp(min=-30.0, max=0.0))
    denom = scatter_add(exp_s, index, dim=0, dim_size=dim_size).clamp(min=1e-12)
    return exp_s / denom[index]


class TemperatureEncoder(nn.Module):
    """Smooth physical temperature encoding (T/300, 300/T, log(T/300)) -> hidden_dim."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.SiLU(),
        )

    def forward(self, temp_K: torch.Tensor) -> torch.Tensor:
        t = temp_K.float().clamp(min=20.0, max=600.0)
        feats = torch.stack([t / 300.0, 300.0 / t, torch.log(t / 300.0)], dim=-1)
        return self.net(feats)


class TargetRegionPool(nn.Module):
    """
    Pools per-atom target representations into a crystal-level conformer vector by
    combining disordered-atom mean/sum pooling and learned attention pooling over all target atoms.
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.out_proj = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, s_tgt, v_tgt, is_dis_tgt, target_batch, batch_size: int):
        # Enrich scalar features with SE(3)-invariant vector norms
        v_norm = torch.sqrt(torch.sum(v_tgt.float() ** 2, dim=1) + 1e-8)
        h = s_tgt.float() + self.v_proj(v_norm)

        # 1) Attention pool over all target atoms
        w = scatter_softmax(self.attn(h).squeeze(-1), target_batch, batch_size)
        h_attn = scatter_add(h * w.unsqueeze(-1), target_batch, dim=0, dim_size=batch_size)

        # 2) Disordered-atom mean & sum pool (focuses directly on competing atoms)
        dis_mask = is_dis_tgt.float().unsqueeze(-1)
        h_dis_sum = scatter_add(h * dis_mask, target_batch, dim=0, dim_size=batch_size)
        dis_cnt = scatter_add(dis_mask, target_batch, dim=0, dim_size=batch_size).clamp(min=1.0)
        h_dis_mean = h_dis_sum / dis_cnt
        h_dis_scaled = h_dis_sum / torch.sqrt(dis_cnt)

        return self.out_proj(torch.cat([h_attn, h_dis_mean, h_dis_scaled], dim=-1))


class DualConformerPaiNN(nn.Module):
    """
    B3 (use_crystal_env=False) and B4 (use_crystal_env=True):
    Shared PaiNN encodes conformer A and conformer B independently -> graph embeddings z_A, z_B ->
    antisymmetric score d_AB = g(z_A, T) - g(z_B, T).
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        num_layers: int = 4,
        num_rbf: int = 32,
        cutoff: float = 6.0,
        use_temperature: bool = True,
    ):
        super().__init__()
        self.use_temperature = use_temperature
        self.encoder = PaiNNBackbone(hidden_dim=hidden_dim, num_layers=num_layers, num_rbf=num_rbf, cutoff=cutoff)
        self.pool = TargetRegionPool(hidden_dim)
        self.temp_enc = TemperatureEncoder(hidden_dim) if use_temperature else None
        in_dim = hidden_dim * 2 if use_temperature else hidden_dim
        self.score_head = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, batch):
        t_idx = batch["target_idx"]
        t_batch = batch["target_batch"]
        bs = batch["batch_size"]
        is_dis_tgt = batch["is_dis"][t_idx]

        sA, vA = self.encoder(
            batch["z"], batch["is_env"], batch["is_dis"],
            batch["pos_A"], batch["edge_index_A"], batch["edge_type_A"], batch["edge_bo_A"],
        )
        sB, vB = self.encoder(
            batch["z"], batch["is_env"], batch["is_dis"],
            batch["pos_B"], batch["edge_index_B"], batch["edge_type_B"], batch["edge_bo_B"],
        )

        zA = self.pool(sA[t_idx], vA[t_idx], is_dis_tgt, t_batch, bs)
        zB = self.pool(sB[t_idx], vB[t_idx], is_dis_tgt, t_batch, bs)

        if self.use_temperature:
            t_feat = self.temp_enc(batch["temp_K"])
            gA = self.score_head(torch.cat([zA, t_feat], dim=-1)).squeeze(-1)
            gB = self.score_head(torch.cat([zB, t_feat], dim=-1)).squeeze(-1)
        else:
            gA = self.score_head(zA).squeeze(-1)
            gB = self.score_head(zB).squeeze(-1)

        # Strictly antisymmetric logit: d_AB = g(A) - g(B)
        return (gA - gB).float()


class DeepSetsPeriodicPaiNN(nn.Module):
    """
    B5: Periodic PaiNN + DeepSets conformer-set interaction.
    Builds permutation-invariant set context z_set = phi(z_A) + phi(z_B),
    then scores g(z_A, z_set, T) - g(z_B, z_set, T).
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        num_layers: int = 4,
        num_rbf: int = 32,
        cutoff: float = 6.0,
        use_temperature: bool = True,
    ):
        super().__init__()
        self.use_temperature = use_temperature
        self.encoder = PaiNNBackbone(hidden_dim=hidden_dim, num_layers=num_layers, num_rbf=num_rbf, cutoff=cutoff)
        self.pool = TargetRegionPool(hidden_dim)
        self.temp_enc = TemperatureEncoder(hidden_dim) if use_temperature else None
        self.set_phi = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        in_dim = hidden_dim * (3 if use_temperature else 2)
        self.rho_head = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, batch):
        t_idx = batch["target_idx"]
        t_batch = batch["target_batch"]
        bs = batch["batch_size"]
        is_dis_tgt = batch["is_dis"][t_idx]

        sA, vA = self.encoder(
            batch["z"], batch["is_env"], batch["is_dis"],
            batch["pos_A"], batch["edge_index_A"], batch["edge_type_A"], batch["edge_bo_A"],
        )
        sB, vB = self.encoder(
            batch["z"], batch["is_env"], batch["is_dis"],
            batch["pos_B"], batch["edge_index_B"], batch["edge_type_B"], batch["edge_bo_B"],
        )

        zA = self.pool(sA[t_idx], vA[t_idx], is_dis_tgt, t_batch, bs)
        zB = self.pool(sB[t_idx], vB[t_idx], is_dis_tgt, t_batch, bs)

        # Permutation-invariant set context
        z_set = self.set_phi(zA) + self.set_phi(zB)

        if self.use_temperature:
            t_feat = self.temp_enc(batch["temp_K"])
            gA = self.rho_head(torch.cat([zA, z_set, t_feat], dim=-1)).squeeze(-1)
            gB = self.rho_head(torch.cat([zB, z_set, t_feat], dim=-1)).squeeze(-1)
        else:
            gA = self.rho_head(torch.cat([zA, z_set], dim=-1)).squeeze(-1)
            gB = self.rho_head(torch.cat([zB, z_set], dim=-1)).squeeze(-1)

        return (gA - gB).float()


class DifferentialGraphLayer(nn.Module):
    """Shared-topology message passing layer over aligned target covalent graph propagating conformational diffs."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.bo_emb = nn.Embedding(8, 16)
        self.edge_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 16 + 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, h, edge_index, edge_bt, db_len, mean_b_len):
        if edge_index.numel() == 0:
            return h
        src, dst = edge_index[0], edge_index[1]
        num_nodes = h.size(0)
        e_in = torch.cat([h[src], h[dst], self.bo_emb(edge_bt), db_len.unsqueeze(-1), mean_b_len.unsqueeze(-1)], dim=-1)
        m = self.edge_mlp(e_in)
        agg = scatter_mean(m.float(), dst, dim=0, dim_size=num_nodes)
        return self.norm(h + self.node_mlp(torch.cat([h, agg], dim=-1)))


class DisorderNetV1(nn.Module):
    """
    Shared-Topology Differential Equivariant GNN (DisorderNet V1):
      - D1: use_crystal_env=False (via dataset), use_temperature=True
      - D2: use_crystal_env=True,                use_temperature=False
      - D3: use_crystal_env=True,                use_temperature=True  (Full DisorderNet V1)

    Architecture:
      Module A: Shared PaiNN equivariant encoder -> (s_i^A, v_i^A), (s_i^B, v_i^B)
      Module B: Atomic-level conformational differential layer utilizing exact 1-to-1 atom alignment:
                ds_i = s_i^B - s_i^A, dr_i = r_i^B - r_i^A, ||v_i^A||, ||v_i^B||, ||v_i^B - v_i^A||,
                <v_i^A, v_i^B>, <v_i^A, dr_hat_i>, <v_i^B, dr_hat_i>, RBF(||dr_i||)
                followed by 2-layer shared-topology differential message passing.
      Module C: Periodic 3-edge-type crystal environment encoded identically inside Module A.
      Module D: Exact antisymmetric probability head:
                d_AB = g_theta(A, B, E, T) - g_theta(B, A, E, T),  p_hat_A = sigmoid(d_AB).
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        num_layers: int = 4,
        num_rbf: int = 32,
        cutoff: float = 6.0,
        use_temperature: bool = True,
        diff_layers: int = 2,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.use_temperature = use_temperature

        self.encoder = PaiNNBackbone(hidden_dim=hidden_dim, num_layers=num_layers, num_rbf=num_rbf, cutoff=cutoff)
        self.disp_rbf = BesselRBF(num_rbf=16, cutoff=6.0)

        # Atomic-level differential projection:
        # s1 (D), s2 (D), s2-s1 (D), ||v1|| (D), ||v2|| (D), ||v2-v1|| (D),
        # <v1, v2> (D), <v1, u_dr> (D), <v2, u_dr> (D), disp_rbf (16), disp_norm (1), is_dis (1)
        diff_in_dim = hidden_dim * 9 + 16 + 2
        self.diff_proj = nn.Sequential(
            nn.Linear(diff_in_dim, hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
        )

        self.diff_mp = nn.ModuleList([DifferentialGraphLayer(hidden_dim) for _ in range(diff_layers)])

        self.attn_gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        self.temp_enc = TemperatureEncoder(hidden_dim) if use_temperature else None
        readout_in = hidden_dim * (4 if use_temperature else 3)
        self.score_head = nn.Sequential(
            nn.Linear(readout_in, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def _score_ordered_pair(
        self,
        s1, v1, pos1,
        s2, v2, pos2,
        is_dis_tgt, cov_ei, cov_bt, t_batch, batch_size: int, t_feat,
    ):
        # All critical differential invariants computed in FP32
        s1f, s2f = s1.float(), s2.float()
        v1f, v2f = v1.float(), v2.float()
        dr = pos2.float() - pos1.float()  # (Nt, 3)
        dr_norm = torch.sqrt(torch.sum(dr ** 2, dim=-1) + 1e-10)  # (Nt,)
        has_move = (dr_norm > 1e-3).float().unsqueeze(-1)
        u_dr = (dr / dr_norm.unsqueeze(-1)) * has_move  # safe 0 unit vector for static atoms

        dr_rbf, _ = self.disp_rbf(dr_norm)  # (Nt, 16)

        v1_norm = torch.sqrt(torch.sum(v1f ** 2, dim=1) + 1e-8)
        v2_norm = torch.sqrt(torch.sum(v2f ** 2, dim=1) + 1e-8)
        dv_norm = torch.sqrt(torch.sum((v2f - v1f) ** 2, dim=1) + 1e-8)
        v1_dot_v2 = torch.sum(v1f * v2f, dim=1)
        v1_dot_dr = torch.sum(v1f * u_dr.unsqueeze(-1), dim=1)
        v2_dot_dr = torch.sum(v2f * u_dr.unsqueeze(-1), dim=1)

        node_in = torch.cat(
            [
                s1f, s2f, s2f - s1f,
                v1_norm, v2_norm, dv_norm,
                v1_dot_v2, v1_dot_dr, v2_dot_dr,
                dr_rbf,
                dr_norm.clamp(max=6.0).unsqueeze(-1) / 6.0,
                is_dis_tgt.float().unsqueeze(-1),
            ],
            dim=-1,
        )
        h = self.diff_proj(node_in)

        # Compute bond-length difference along shared covalent edges
        if cov_ei.numel() > 0:
            eu, ev = cov_ei[0], cov_ei[1]
            b1 = torch.sqrt(torch.sum((pos1[eu].float() - pos1[ev].float()) ** 2, dim=-1) + 1e-10)
            b2 = torch.sqrt(torch.sum((pos2[eu].float() - pos2[ev].float()) ** 2, dim=-1) + 1e-10)
            db_len = (b2 - b1).clamp(-1.0, 1.0)
            mean_b_len = 0.5 * (b1 + b2)
        else:
            db_len = torch.zeros(0, device=h.device)
            mean_b_len = torch.zeros(0, device=h.device)

        for layer in self.diff_mp:
            h = layer(h, cov_ei, cov_bt, db_len, mean_b_len)

        # Readout: attention over all target atoms + disordered-region mean & sqrt-scaled sum
        w = scatter_softmax(self.attn_gate(h).squeeze(-1), t_batch, batch_size)
        h_attn = scatter_add(h * w.unsqueeze(-1), t_batch, dim=0, dim_size=batch_size)

        dis_m = is_dis_tgt.float().unsqueeze(-1)
        h_dis_sum = scatter_add(h * dis_m, t_batch, dim=0, dim_size=batch_size)
        dis_cnt = scatter_add(dis_m, t_batch, dim=0, dim_size=batch_size).clamp(min=1.0)
        h_dis_mean = h_dis_sum / dis_cnt
        h_dis_scaled = h_dis_sum / torch.sqrt(dis_cnt)

        if self.use_temperature:
            g_in = torch.cat([h_attn, h_dis_mean, h_dis_scaled, t_feat], dim=-1)
        else:
            g_in = torch.cat([h_attn, h_dis_mean, h_dis_scaled], dim=-1)
        return self.score_head(g_in).squeeze(-1)

    def forward(self, batch):
        t_idx = batch["target_idx"]
        t_batch = batch["target_batch"]
        bs = batch["batch_size"]
        is_dis_tgt = batch["is_dis"][t_idx]
        cov_ei = batch["cov_tgt_edge_index"]
        cov_bt = batch["cov_tgt_bt"]

        # Encode A and B ONCE with shared PaiNN backbone
        sA_all, vA_all = self.encoder(
            batch["z"], batch["is_env"], batch["is_dis"],
            batch["pos_A"], batch["edge_index_A"], batch["edge_type_A"], batch["edge_bo_A"],
        )
        sB_all, vB_all = self.encoder(
            batch["z"], batch["is_env"], batch["is_dis"],
            batch["pos_B"], batch["edge_index_B"], batch["edge_type_B"], batch["edge_bo_B"],
        )

        sA, vA, posA = sA_all[t_idx], vA_all[t_idx], batch["pos_A"][t_idx]
        sB, vB, posB = sB_all[t_idx], vB_all[t_idx], batch["pos_B"][t_idx]

        t_feat = self.temp_enc(batch["temp_K"]) if self.use_temperature else None

        # Module D: Exact antisymmetric scoring d_AB = g(A, B) - g(B, A)
        g_AB = self._score_ordered_pair(sA, vA, posA, sB, vB, posB, is_dis_tgt, cov_ei, cov_bt, t_batch, bs, t_feat)
        g_BA = self._score_ordered_pair(sB, vB, posB, sA, vA, posA, is_dis_tgt, cov_ei, cov_bt, t_batch, bs, t_feat)
        return (g_AB - g_BA).float()


def build_model(model_name: str, hidden_dim: int = 128, num_layers: int = 4, num_rbf: int = 32, cutoff: float = 6.0):
    name = model_name.upper()
    if name in ("B3", "B4"):
        return DualConformerPaiNN(hidden_dim=hidden_dim, num_layers=num_layers, num_rbf=num_rbf, cutoff=cutoff, use_temperature=True)
    if name == "B5":
        return DeepSetsPeriodicPaiNN(hidden_dim=hidden_dim, num_layers=num_layers, num_rbf=num_rbf, cutoff=cutoff, use_temperature=True)
    if name == "D1":
        return DisorderNetV1(hidden_dim=hidden_dim, num_layers=num_layers, num_rbf=num_rbf, cutoff=cutoff, use_temperature=True)
    if name == "D2":
        return DisorderNetV1(hidden_dim=hidden_dim, num_layers=num_layers, num_rbf=num_rbf, cutoff=cutoff, use_temperature=False)
    if name == "D3":
        return DisorderNetV1(hidden_dim=hidden_dim, num_layers=num_layers, num_rbf=num_rbf, cutoff=cutoff, use_temperature=True)
    raise ValueError(f"Unknown model_name: {model_name}")


def model_uses_crystal_env(model_name: str) -> bool:
    return model_name.upper() in ("B4", "B5", "D2", "D3")
