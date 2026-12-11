#!/usr/bin/env python3
"""
Phase 2 DisorderNet-Flex Architecture & Matched Pretraining Control Suite
(`disnet/flex_models.py`)

Implements:
  1. `FlexPaiNNBackbone`: Pure single-structure 4-layer stabilized SE(3)-equivariant PaiNN
     with ZERO disorder input (`is_dis` completely removed; `z_emb + env_emb` only).
     Shared identically by:
       - E1_flex  : Random init (scratch baseline, exact architecture parity)
       - E6       : Ordered-crystal SSL pretraining (3D denoising + masked atom type)
       - E7       : Disordered-crystal single-conformer SSL pretraining (identical SSL)
       - E8       : Geometric fluctuation pretraining (loc + disp + equal-weight C_geo)
       - E5_nodist: Experimental occupancy fluctuation pretraining (loc + disp + C_exp + entropy)
       - E5       : Full DisorderNet-Flex (loc + disp + C_exp + entropy + D3 distillation)
  2. `CrystalSSLModel`: Equivariant 3D coordinate denoising + masked atom-type pretraining (E6, E7).
  3. `DisorderNetFlexModel`: Configurational Fluctuation Learning operator with:
       - Exact PSD & SO(3)-equivariant covariance head: C_hat_i = a_i I + sum_m u_{im} u_{im}^T
       - Explicit isotropic trace + radially log-compressed anisotropic deviatoric losses
       - PU-aware localization + uncertainty-aware displacement & occupancy entropy heads
       - Swap-invariant 128-dim D3 teacher representation distillation (optional)
  4. `FlexThermalExpansionModel`: Identical SO(3)-equivariant + Neumann-symmetrized 3x3
     thermal expansion predictor wrapping `FlexPaiNNBackbone`.
"""

from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_add, scatter_mean

from disnet.models import TemperatureEncoder, scatter_softmax
from disnet.painn import BesselRBF, PaiNNMessage, PaiNNUpdate

MASK_Z_TOKEN = 101  # Reserved token for masked-atom SSL (valid atomic numbers: 1..100)


class FlexPaiNNBackbone(nn.Module):
    """
    Pure single-structure stabilized PaiNN backbone (ZERO `is_dis` input channel!).
    Exact same 4-layer equivariant message/update ops as Phase-1 D3.
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        num_layers: int = 4,
        num_rbf: int = 32,
        cutoff: float = 6.0,
        max_z: int = 102,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.cutoff = cutoff

        self.z_emb = nn.Embedding(max_z, hidden_dim)
        self.env_emb = nn.Embedding(2, hidden_dim)
        self.rbf = BesselRBF(num_rbf=num_rbf, cutoff=cutoff)

        self.messages = nn.ModuleList([PaiNNMessage(hidden_dim, num_rbf, msg_scale=0.1) for _ in range(num_layers)])
        self.updates = nn.ModuleList([PaiNNUpdate(hidden_dim) for _ in range(num_layers)])
        self.out_norm = nn.LayerNorm(hidden_dim)

    def forward(self, z, is_env, pos, edge_index, edge_type, edge_bo):
        s = self.z_emb(z) + self.env_emb(is_env)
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


class CrystalSSLModel(nn.Module):
    """
    Matched 3D Crystal Self-Supervised Pretraining (E6 Ordered & E7 Disordered-SSL):
      - Equivariant 3D coordinate denoising (trains vector channels v_i + scalar channels s_i)
      - Masked atom-type prediction (trains chemical-environment scalar channels s_i)
    """

    def __init__(self, hidden_dim: int = 128, num_layers: int = 4, num_rbf: int = 32, cutoff: float = 6.0):
        super().__init__()
        self.encoder = FlexPaiNNBackbone(hidden_dim=hidden_dim, num_layers=num_layers, num_rbf=num_rbf, cutoff=cutoff)
        self.v_norm_proj = nn.Linear(hidden_dim, hidden_dim)
        self.atom_norm = nn.LayerNorm(hidden_dim)
        # Strictly SO(3)-equivariant denoising vector head
        self.denoise_U = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.denoise_gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.denoise_out = nn.Linear(hidden_dim, 1, bias=False)
        # Masked atom type classifier (Z in 0..99)
        self.mask_cls = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 100),
        )

    def forward(self, batch: Dict[str, torch.Tensor]):
        s_all, v_all = self.encoder(
            batch["z"], batch["is_env"], batch["pos"],
            batch["edge_index"], batch["edge_type"], batch["edge_bo"],
        )
        t_idx = batch["target_idx"]
        s_t = s_all[t_idx].float()
        v_t = v_all[t_idx].float()
        v_norm = torch.sqrt(torch.sum(v_t ** 2, dim=1) + 1e-8)
        h_t = self.atom_norm(s_t + self.v_norm_proj(v_norm))

        # Equivariant predicted noise vector (Nt, 3)
        U = self.denoise_U(v_t)  # (Nt, 3, D)
        u_n = torch.sqrt(torch.sum(U ** 2, dim=1, keepdim=True) + 1e-8)
        U_b = U / (1.0 + 0.1 * u_n)
        g = self.denoise_gate(h_t).unsqueeze(1)  # (Nt, 1, D)
        eps_hat = self.denoise_out(U_b * g).squeeze(-1)  # (Nt, 3)

        z_logits = self.mask_cls(h_t)  # (Nt, 100)
        return eps_hat, z_logits


def radial_log_compress_tensor(D: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Strictly SO(3)-equivariant radial log-compression of traceless symmetric 3x3 tensors:
        phi(D) = (log(1 + ||D||_F) / (||D||_F + eps)) * D
    Preserves exact principal-axis eigenvectors while preventing large-amplitude outliers
    from dominating anisotropic covariance training.
    """
    frob = torch.sqrt(torch.sum(D * D, dim=(-2, -1)) + eps * eps)  # (...,)
    scale = torch.log1p(frob) / (frob + eps)
    return D * scale.unsqueeze(-1).unsqueeze(-1)


class DisorderNetFlexModel(nn.Module):
    """
    Configurational Fluctuation Learning Student (`E8`, `E5_nodist`, `E5`):
    Single-structure crystal encoder -> per-atom disorder localization, displacement magnitude
    (with aleatoric uncertainty), exact PSD SO(3)-equivariant conformational covariance tensor
    C_hat_i = a_i I + sum_m u_{im} u_{im}^T, region occupancy entropy (with uncertainty),
    and 128-dim D3 teacher distillation embedding.
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        num_layers: int = 4,
        num_rbf: int = 32,
        cutoff: float = 6.0,
        cov_rank: int = 16,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.cov_rank = cov_rank
        self.encoder = FlexPaiNNBackbone(hidden_dim=hidden_dim, num_layers=num_layers, num_rbf=num_rbf, cutoff=cutoff)
        self.temp_enc = TemperatureEncoder(hidden_dim)

        self.v_norm_proj = nn.Linear(hidden_dim, hidden_dim)
        self.atom_norm = nn.LayerNorm(hidden_dim)

        # Task 1: Disorder localization (per-atom logit)
        self.loc_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        # Task 2: Displacement magnitude log(1 + ||dr_i||) with aleatoric uncertainty (mu, log_var)
        self.disp_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 2),
        )

        # Task 3: Exact PSD & SO(3)-equivariant covariance tensor head
        # C_hat_i = a_i I + sum_{m=1}^M u_{im} u_{im}^T  (a_i >= 0, u_{im} equivariant)
        self.cov_iso_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.cov_U = nn.Linear(hidden_dim, cov_rank, bias=False)
        self.cov_gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, cov_rank),
        )

        # Crystal-level pooling for Tasks 4 & 5
        self.crys_attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.crys_proj = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )

        # Task 4: Normalized occupancy entropy H / ln(2) in [0, 1] with aleatoric uncertainty (mu, log_var)
        self.entropy_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 2),
        )

        # Task 5: 128-dim D3 swap-invariant representation distillation head
        self.distill_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        bs = batch["batch_size"]
        t_idx = batch["target_idx"]
        t_batch = batch["target_batch"]

        s_all, v_all = self.encoder(
            batch["z"], batch["is_env"], batch["pos"],
            batch["edge_index"], batch["edge_type"], batch["edge_bo"],
        )
        s_t = s_all[t_idx].float()
        v_t = v_all[t_idx].float()
        v_norm = torch.sqrt(torch.sum(v_t ** 2, dim=1) + 1e-8)
        h_t = self.atom_norm(s_t + self.v_norm_proj(v_norm))  # (Nt, D)

        # 1. Localization logit
        loc_logit = self.loc_head(h_t).squeeze(-1)  # (Nt,)

        # 2. Displacement magnitude log(1 + ||dr||) + uncertainty
        disp_out = self.disp_head(h_t)
        disp_mu = F.softplus(disp_out[:, 0])
        disp_logvar = disp_out[:, 1].clamp(min=-4.0, max=3.0)

        # 3. Exact PSD SO(3)-equivariant conformational covariance:
        #    C_hat_i = a_i I_3 + sum_{m=1}^M u_{im} u_{im}^T
        a_i = F.softplus(self.cov_iso_head(h_t).squeeze(-1) - 2.0)  # (Nt,) >= 0, small initial prior
        U_raw = self.cov_U(v_t)  # (Nt, 3, M) strictly equivariant
        U_norm = torch.sqrt(torch.sum(U_raw ** 2, dim=1, keepdim=True) + 1e-8)
        g_m = F.softplus(self.cov_gate(h_t) - 1.0)  # (Nt, M) >= 0
        u_vec = (U_raw / (1.0 + U_norm)) * g_m.unsqueeze(1)  # (Nt, 3, M)

        eye3 = torch.eye(3, device=h_t.device, dtype=torch.float32)
        C_rank = torch.einsum("nim,njm->nij", u_vec, u_vec)  # (Nt, 3, 3) PSD by construction
        C_hat = a_i.view(-1, 1, 1) * eye3.unsqueeze(0) + C_rank  # (Nt, 3, 3) strictly PSD!
        C_hat = 0.5 * (C_hat + C_hat.transpose(-1, -2))

        tr_hat = C_hat[:, 0, 0] + C_hat[:, 1, 1] + C_hat[:, 2, 2]  # >= 0
        C_dev_hat = C_hat - (tr_hat / 3.0).view(-1, 1, 1) * eye3.unsqueeze(0)

        # 4 & 5. Region-level crystal pooling (using predicted localization weights + learned attn)
        w_attn = scatter_softmax(self.crys_attn(h_t).squeeze(-1), t_batch, bs)
        h_attn = scatter_add(h_t * w_attn.unsqueeze(-1), t_batch, dim=0, dim_size=bs)
        h_mean = scatter_mean(h_t, t_batch, dim=0, dim_size=bs)
        t_feat = self.temp_enc(batch["temp_K"])
        z_crys = self.crys_proj(torch.cat([h_attn, h_mean, t_feat], dim=-1))  # (B, D)

        ent_out = self.entropy_head(z_crys)
        ent_mu = torch.sigmoid(ent_out[:, 0])
        ent_logvar = ent_out[:, 1].clamp(min=-4.0, max=2.0)

        distill_vec = self.distill_head(z_crys)  # (B, 128)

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


class FlexThermalExpansionModel(nn.Module):
    """
    Downstream SO(3)-equivariant + Neumann-symmetrized 3x3 thermal expansion predictor
    wrapping `FlexPaiNNBackbone` (identical downstream capacity for E1_flex, E6, E7, E8, E5_nodist, E5).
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
        self.encoder = FlexPaiNNBackbone(hidden_dim=hidden_dim, num_layers=num_layers, num_rbf=num_rbf, cutoff=cutoff)
        self.temp_enc = TemperatureEncoder(hidden_dim)

        self.v_norm_proj = nn.Linear(hidden_dim, hidden_dim)
        self.atom_norm = nn.LayerNorm(hidden_dim)
        self.atom_attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        self.tensor_U = nn.Linear(hidden_dim, tensor_channels, bias=False)
        self.tensor_W = nn.Linear(hidden_dim, tensor_channels, bias=False)
        self.tensor_gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, tensor_channels),
        )

        self.crys_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.trace_head = nn.Linear(hidden_dim, 1)
        self.scalar_head = nn.Sequential(
            nn.Linear(hidden_dim + 3, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 4),
        )
        self.freeze_encoder = False

    def load_pretrained_encoder(self, ckpt_path: Path, freeze: bool = False):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ckpt["encoder_state_dict"] if "encoder_state_dict" in ckpt else {
            k[len("encoder."):]: v for k, v in ckpt["model_state_dict"].items() if k.startswith("encoder.")
        }
        missing, unexpected = self.encoder.load_state_dict(sd, strict=True)
        assert not missing and not unexpected, f"Flex encoder mismatch: missing={missing}, unexpected={unexpected}"
        self.freeze_encoder = bool(freeze)
        if freeze:
            for p in self.encoder.parameters():
                p.requires_grad = False
            self.encoder.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def forward(self, batch: Dict[str, torch.Tensor]):
        bs = batch["batch_size"]
        t_idx = batch["target_idx"]
        t_batch = batch["target_batch"]

        if self.freeze_encoder:
            with torch.no_grad():
                s_all, v_all = self.encoder(
                    batch["z"], batch["is_env"], batch["pos"],
                    batch["edge_index"], batch["edge_type"], batch["edge_bo"],
                )
            s_tgt, v_tgt = s_all[t_idx].detach(), v_all[t_idx].detach()
        else:
            s_all, v_all = self.encoder(
                batch["z"], batch["is_env"], batch["pos"],
                batch["edge_index"], batch["edge_type"], batch["edge_bo"],
            )
            s_tgt, v_tgt = s_all[t_idx], v_all[t_idx]

        v_f = v_tgt.float()
        v_norm = torch.sqrt(torch.sum(v_f ** 2, dim=1) + 1e-8)
        h = self.atom_norm(s_tgt.float() + self.v_norm_proj(v_norm))
        attn_w = scatter_softmax(self.atom_attn(h).squeeze(-1), t_batch, bs)

        h_attn = scatter_add(h * attn_w.unsqueeze(-1), t_batch, dim=0, dim_size=bs)
        h_mean = scatter_mean(h, t_batch, dim=0, dim_size=bs)
        t_feat = self.temp_enc(batch["temp_K"])
        z_crys = self.crys_mlp(torch.cat([h_attn, h_mean, t_feat], dim=-1))

        U = self.tensor_U(v_f)
        W = self.tensor_W(v_f)
        U_b = U / (1.0 + torch.sqrt(torch.sum(U ** 2, dim=1, keepdim=True) + 1e-8))
        W_b = W / (1.0 + torch.sqrt(torch.sum(W ** 2, dim=1, keepdim=True) + 1e-8))
        g_w = self.tensor_gate(h)

        M_atom = torch.einsum("nc,nic,njc->nij", g_w, U_b, W_b)
        D_atom = 0.5 * (M_atom + M_atom.transpose(-1, -2))
        eye3 = torch.eye(3, device=h.device, dtype=torch.float32)
        tr_atom = D_atom[:, 0, 0] + D_atom[:, 1, 1] + D_atom[:, 2, 2]
        D_atom = D_atom - (tr_atom / 3.0).view(-1, 1, 1) * eye3.unsqueeze(0)

        D_mol = scatter_add(D_atom * attn_w.view(-1, 1, 1), t_batch, dim=0, dim_size=bs)
        alpha_v_ten = self.trace_head(z_crys).squeeze(-1)
        alpha_mol = (alpha_v_ten / 3.0).view(bs, 1, 1) * eye3.unsqueeze(0) + D_mol

        pg_rots = batch["pg_rots"].float()
        pg_batch = batch["pg_batch"]
        alpha_rot = torch.einsum("gij,gjk,glk->gil", pg_rots, alpha_mol[pg_batch], pg_rots)
        alpha_sym = scatter_mean(alpha_rot, pg_batch, dim=0, dim_size=bs)
        alpha_sym = 0.5 * (alpha_sym + alpha_sym.transpose(-1, -2))

        tr_sym = alpha_sym[:, 0, 0] + alpha_sym[:, 1, 1] + alpha_sym[:, 2, 2]
        D_sym = alpha_sym - (tr_sym / 3.0).view(bs, 1, 1) * eye3.unsqueeze(0)
        J2 = 0.5 * torch.sum(D_sym * D_sym, dim=(-2, -1))
        s_aniso = torch.sqrt(J2 + 1e-6)
        det_D = torch.linalg.det(D_sym)
        cbrt_J3 = torch.sign(det_D) * torch.pow(torch.abs(det_D) + 1e-9, 1.0 / 3.0)

        inv_feats = torch.stack([tr_sym, s_aniso, cbrt_J3], dim=-1)
        scalars_hat = self.scalar_head(torch.cat([z_crys, inv_feats], dim=-1))
        return scalars_hat, alpha_sym
