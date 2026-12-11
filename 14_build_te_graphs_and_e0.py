#!/usr/bin/env python3
"""
Phase 2 Step 2: Build Periodic 3-Edge Crystal Graph Cache & E0 Crystal Descriptors
(14_build_te_graphs_and_e0.py)

Builds for every crystal in `/data/disorderGNN/phase2/thermal_expansion/te_index.parquet`:
  1. `te_graphs.npz`: Single-structure periodic 3-edge crystal graph cache matching D3's
     PaiNNBackbone (6.0 A cutoff, covalent edge_type=0 with bond orders, intramolecular
     non-bonded edge_type=1, intermolecular periodic edge_type=2; ZERO disorder labels!).
  2. `te_e0_features.parquet`: Comprehensive physics-informed crystal + molecular + 3D
     periodic packing + point-group-symmetrized contact-stiffness-tensor anisotropy
     descriptors for the E0 (XGBoost) baseline.
"""

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

CUTOFF = 6.0

VDW_LUT = np.full(100, 1.80, dtype=np.float32)
for _z, _r in {
    1: 1.20, 5: 1.92, 6: 1.70, 7: 1.55, 8: 1.52, 9: 1.47, 14: 2.10, 15: 1.80,
    16: 1.80, 17: 1.75, 26: 2.00, 27: 2.00, 28: 1.63, 29: 1.40, 30: 1.39,
    33: 1.85, 34: 1.90, 35: 1.85, 53: 1.98,
}.items():
    VDW_LUT[_z] = _r


def build_periodic_env(mol_pos: np.ndarray, p1_z: np.ndarray, p1_frac: np.ndarray, H0: np.ndarray, cutoff: float = 6.0):
    """Exact same periodic 6.0 A bounding-box environment builder as Phase 1 (`08_build_phase1_graphs.py`)."""
    if len(p1_z) == 0 or len(mol_pos) == 0:
        return np.zeros((0,), dtype=np.uint8), np.zeros((0, 3), dtype=np.float32)

    H = H0.astype(np.float64)
    try:
        invH = np.linalg.inv(H)
        mol_f = mol_pos.astype(np.float64) @ invH.T
        fmin = mol_f.min(axis=0)
        fmax = mol_f.max(axis=0)
        pad_f = (cutoff + 0.25) * np.linalg.norm(invH, axis=1)
    except np.linalg.LinAlgError:
        return np.zeros((0,), dtype=np.uint8), np.zeros((0, 3), dtype=np.float32)

    lo = np.maximum(np.floor(fmin - pad_f).astype(int), np.floor(fmin).astype(int) - 3)
    hi = np.minimum(np.floor(fmax + pad_f).astype(int), np.floor(fmax).astype(int) + 3)

    shifts = np.stack(
        np.meshgrid(
            np.arange(lo[0], hi[0] + 1),
            np.arange(lo[1], hi[1] + 1),
            np.arange(lo[2], hi[2] + 1),
            indexing="ij",
        ),
        axis=-1,
    ).reshape(-1, 3)

    p1_f = np.mod(p1_frac.astype(np.float64), 1.0)
    sup_f = (p1_f[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
    sup_z = np.tile(p1_z, len(shifts))
    sup_c = sup_f @ H.T

    t_c = mol_pos.astype(np.float64)
    cmin = t_c.min(axis=0) - (cutoff + 0.15)
    cmax = t_c.max(axis=0) + (cutoff + 0.15)
    in_box = np.all((sup_c >= cmin) & (sup_c <= cmax), axis=1)
    sup_c = sup_c[in_box]
    sup_z = sup_z[in_box]
    if len(sup_c) == 0:
        return np.zeros((0,), dtype=np.uint8), np.zeros((0, 3), dtype=np.float32)

    d_to_t, _ = cKDTree(t_c).query(sup_c, k=1)
    ext_mask = (d_to_t >= 0.25) & (d_to_t <= cutoff)
    ext_c = sup_c[ext_mask]
    ext_z = sup_z[ext_mask]

    if len(ext_c) > 1:
        pairs = cKDTree(ext_c).query_pairs(0.15)
        if pairs:
            drop = set()
            for a_i, b_i in pairs:
                if a_i not in drop:
                    drop.add(b_i)
            keep = np.array([k for k in range(len(ext_c)) if k not in drop], dtype=np.int64)
            ext_c = ext_c[keep]
            ext_z = ext_z[keep]

    return ext_z.astype(np.uint8), ext_c.astype(np.float32)


def compute_3d_packing_descriptors(mol_z, mol_pos, env_z, env_pos, inter_u, inter_e, pg_rots):
    """
    Compute 3D crystal packing & directional stiffness-proxy contact tensor descriptors
    for the E0 XGBoost baseline (zero disorder information).
    """
    nh = max(1, len(mol_z))
    out = {
        "n_env_atoms": int(len(env_z)),
        "env_per_heavy": float(len(env_z) / nh),
        "n_inter_6A_per_heavy": 0.0,
        "n_inter_5A_per_heavy": 0.0,
        "n_inter_4A_per_heavy": 0.0,
        "n_inter_35A_per_heavy": 0.0,
        "inter_min_dist": 6.0,
        "inter_vdw_min": 2.0,
        "inter_vdw_p05": 2.0,
        "inter_vdw_p10": 2.0,
        "inter_vdw_p25": 2.0,
        "inter_vdw_median": 2.0,
        "inter_vdw_mean": 2.0,
        "inter_vdw_std": 0.0,
        "inter_frac_lt_095": 0.0,
        "inter_frac_lt_105": 0.0,
        "inter_hbond_contacts_per_heavy": 0.0,
        "inter_lj_rep_per_heavy": 0.0,
        "inter_lj_att_per_heavy": 0.0,
        "inter_lj_net_per_heavy": 0.0,
        "stiff_eig1": 0.0,
        "stiff_eig2": 0.0,
        "stiff_eig3": 0.0,
        "stiff_trace": 0.0,
        "stiff_aniso_ratio": 1.0,
        "stiff_aniso_spread": 0.0,
        "inv_stiff_eig1": 0.0,
        "inv_stiff_eig3": 0.0,
    }

    if len(inter_u) == 0 or len(env_pos) == 0:
        return out

    vec = env_pos[inter_e].astype(np.float64) - mol_pos[inter_u].astype(np.float64)
    d = np.linalg.norm(vec, axis=-1)
    d_safe = np.maximum(d, 0.5)
    zu = mol_z[inter_u]
    ze = env_z[inter_e]
    rsum = (VDW_LUT[zu] + VDW_LUT[ze]).astype(np.float64)
    rat = d_safe / rsum
    inv_r = rsum / d_safe
    rep = np.minimum(inv_r ** 12, 100.0)
    att = inv_r ** 6

    out["n_inter_6A_per_heavy"] = float(len(d) / nh)
    out["n_inter_5A_per_heavy"] = float(np.sum(d < 5.0) / nh)
    out["n_inter_4A_per_heavy"] = float(np.sum(d < 4.0) / nh)
    out["n_inter_35A_per_heavy"] = float(np.sum(d < 3.5) / nh)
    out["inter_min_dist"] = float(np.min(d))
    out["inter_vdw_min"] = float(np.min(rat))
    out["inter_vdw_p05"] = float(np.percentile(rat, 5))
    out["inter_vdw_p10"] = float(np.percentile(rat, 10))
    out["inter_vdw_p25"] = float(np.percentile(rat, 25))
    out["inter_vdw_median"] = float(np.median(rat))
    out["inter_vdw_mean"] = float(np.mean(rat))
    out["inter_vdw_std"] = float(np.std(rat))
    out["inter_frac_lt_095"] = float(np.mean(rat < 0.95))
    out["inter_frac_lt_105"] = float(np.mean(rat < 1.05))

    # Directional O/N...O/N hydrogen-bond contact proxy (< 3.2 A)
    hb_mask = ((zu == 7) | (zu == 8)) & ((ze == 7) | (ze == 8)) & (d < 3.2)
    out["inter_hbond_contacts_per_heavy"] = float(np.sum(hb_mask) / nh)

    out["inter_lj_rep_per_heavy"] = float(np.sum(rep) / nh)
    out["inter_lj_att_per_heavy"] = float(np.sum(att) / nh)
    out["inter_lj_net_per_heavy"] = float(np.sum(att - 0.5 * rep) / nh)

    # Point-group-symmetrized directional intermolecular stiffness-proxy tensor:
    # K = (1/N_mol) sum w_ij * u_ij u_ij^T with stronger weight on H-bonds & close contacts
    u_vec = vec / d_safe[:, None]
    w_contact = np.minimum(inv_r ** 6, 20.0) * np.where(hb_mask, 3.0, 1.0)
    K_mol = np.einsum("e,ei,ej->ij", w_contact, u_vec, u_vec) / nh
    pg = pg_rots.astype(np.float64)
    K_sym = np.einsum("gij,jk,glk->il", pg, K_mol, pg) / len(pg)
    K_sym = 0.5 * (K_sym + K_sym.T)
    keigs = np.sort(np.linalg.eigvalsh(K_sym))
    out["stiff_eig1"] = float(keigs[0])
    out["stiff_eig2"] = float(keigs[1])
    out["stiff_eig3"] = float(keigs[2])
    out["stiff_trace"] = float(np.sum(keigs))
    out["stiff_aniso_ratio"] = float((keigs[2] + 1e-4) / (keigs[0] + 1e-4))
    out["stiff_aniso_spread"] = float(keigs[2] - keigs[0])
    out["inv_stiff_eig1"] = float(1.0 / (keigs[0] + 0.05))
    out["inv_stiff_eig3"] = float(1.0 / (keigs[2] + 0.05))
    return out


def main():
    t0 = time.time()
    te_dir = Path("/data/disorderGNN/phase2/thermal_expansion")
    df = pq.read_table(te_dir / "te_index.parquet").to_pandas()
    raw = np.load(te_dir / "te_raw_structures.npz", allow_pickle=False)

    mol_z_all = raw["mol_z"]
    mol_pos_all = raw["mol_pos"]
    mol_ptr = raw["mol_ptr"]
    ei_all = raw["edge_index"]
    bt_all = raw["bond_type"]
    e_ptr = raw["e_ptr"]
    p1_z_all = raw["p1_z"]
    p1_frac_all = raw["p1_frac"]
    p1_ptr = raw["p1_ptr"]
    pg_rots_all = raw["pg_rots"]
    pg_ptr = raw["pg_ptr"]
    H0_all = raw["H0"]
    alpha_tensor_all = raw["alpha_tensor"]

    N = len(df)
    print(f"[14_build_te_graphs] Building 6.0 A periodic graphs & E0 descriptors for {N} crystals...")

    hnode_ptr, enode_ptr = [0], [0]
    cov_ptr, intra_ptr, inter_ptr = [0], [0], [0]
    buf_hz, buf_hpos = [], []
    buf_ez, buf_epos = [], []
    buf_cu, buf_cv, buf_cbt = [], [], []
    buf_iu, buf_iv = [], []
    buf_xu, buf_xe = [], []

    e0_rows = []
    csys_vocab = ["triclinic", "monoclinic", "orthorhombic", "tetragonal", "trigonal", "hexagonal", "cubic"]

    for i in range(N):
        if (i + 1) % 1000 == 0:
            print(f"  built {i+1}/{N} ({time.time()-t0:.1f}s)...", flush=True)

        m0, m1 = int(mol_ptr[i]), int(mol_ptr[i + 1])
        hz = mol_z_all[m0:m1]
        hpos = mol_pos_all[m0:m1]
        nh = len(hz)

        ec0, ec1 = int(e_ptr[i]), int(e_ptr[i + 1])
        if ec1 > ec0:
            ei = ei_all[:, ec0:ec1]
            bt = bt_all[ec0:ec1]
            undir = ei[0] < ei[1]
            cu = ei[0, undir].astype(np.uint16)
            cv = ei[1, undir].astype(np.uint16)
            cbt = bt[undir].astype(np.uint8)
        else:
            cu = np.zeros((0,), dtype=np.uint16)
            cv = np.zeros((0,), dtype=np.uint16)
            cbt = np.zeros((0,), dtype=np.uint8)

        cov_set = set(zip(cu.tolist(), cv.tolist()))

        # Intramolecular non-bonded spatial edges (< 6.0 A, excluding covalent bonds)
        iu_l, iv_l = [], []
        if nh > 1:
            for u, v in sorted(cKDTree(hpos.astype(np.float64)).query_pairs(CUTOFF)):
                if (u, v) not in cov_set:
                    iu_l.append(u)
                    iv_l.append(v)
        iu = np.array(iu_l, dtype=np.uint16)
        iv = np.array(iv_l, dtype=np.uint16)

        # Periodic 6.0 A crystal environment
        p0, p1 = int(p1_ptr[i]), int(p1_ptr[i + 1])
        ez, epos = build_periodic_env(hpos, p1_z_all[p0:p1], p1_frac_all[p0:p1], H0_all[i], cutoff=CUTOFF)

        if len(ez) > 0:
            nbs_list = cKDTree(epos.astype(np.float64)).query_ball_point(hpos.astype(np.float64), r=CUTOFF)
            xu_l, xe_l = [], []
            for u_i, nbs in enumerate(nbs_list):
                if nbs:
                    xu_l.extend([u_i] * len(nbs))
                    xe_l.extend(nbs)
            xu = np.array(xu_l, dtype=np.uint16)
            xe = np.array(xe_l, dtype=np.uint16)
        else:
            xu = np.zeros((0,), dtype=np.uint16)
            xe = np.zeros((0,), dtype=np.uint16)

        buf_hz.append(hz); buf_hpos.append(hpos); hnode_ptr.append(hnode_ptr[-1] + nh)
        buf_ez.append(ez); buf_epos.append(epos); enode_ptr.append(enode_ptr[-1] + len(ez))
        buf_cu.append(cu); buf_cv.append(cv); buf_cbt.append(cbt); cov_ptr.append(cov_ptr[-1] + len(cu))
        buf_iu.append(iu); buf_iv.append(iv); intra_ptr.append(intra_ptr[-1] + len(iu))
        buf_xu.append(xu); buf_xe.append(xe); inter_ptr.append(inter_ptr[-1] + len(xu))

        # E0 Tabular Crystal Descriptors
        pg0, pg1 = int(pg_ptr[i]), int(pg_ptr[i + 1])
        pack = compute_3d_packing_descriptors(hz, hpos, ez, epos, xu, xe, pg_rots_all[pg0:pg1])

        row = df.iloc[i]
        a, b, c = float(row["cell_a"]), float(row["cell_b"]), float(row["cell_c"])
        al, be, ga = float(row["cell_alpha"]), float(row["cell_beta"]), float(row["cell_gamma"])
        vol = max(float(row["cell_volume"]), 1.0)
        z_arr = hz.astype(np.int32)
        e0_rec = {
            "sample_idx": i,
            "sample_id": row["sample_id"],
            "t_min_K": float(row["t_min_K"]),
            "cell_a": a, "cell_b": b, "cell_c": c,
            "cell_alpha": al, "cell_beta": be, "cell_gamma": ga,
            "cell_min_len": min(a, b, c),
            "cell_max_len": max(a, b, c),
            "cell_aspect_ratio": max(a, b, c) / max(min(a, b, c), 0.1),
            "cell_angle_dev": abs(al - 90.0) + abs(be - 90.0) + abs(ga - 90.0),
            "cell_volume": vol,
            "vol_per_heavy": vol / max(float(row["n_p1_heavy"]), 1.0),
            "density_calc": float(row["density_calc"]) if np.isfinite(row["density_calc"]) else 1.35,
            "z_value": float(row["z_value"]) if np.isfinite(row["z_value"]) else 4.0,
            "z_prime": float(row["z_prime"]) if np.isfinite(row["z_prime"]) else 1.0,
            "n_pg_ops": float(row["n_pg_ops"]),
            "is_centrosymmetric": float(row["is_centrosymmetric"]),
            "n_heavy": float(nh),
            "mol_weight": float(row["mol_weight"]),
            "n_rot_bonds": float(row["n_rot_bonds"]),
            "rot_per_heavy": float(row["n_rot_bonds"]) / max(nh, 1),
            "n_rings": float(row["n_rings"]),
            "rings_per_heavy": float(row["n_rings"]) / max(nh, 1),
            "arom_frac": float(row["arom_frac"]),
            "n_hbd": float(row["n_hbd"]),
            "n_hba": float(row["n_hba"]),
            "hbd_density": float(row["n_hbd"]) / max(nh, 1),
            "hba_density": float(row["n_hba"]) / max(nh, 1),
            "heavy_packing_frac": float(row["heavy_packing_frac"]),
            "n_intra_6A_per_heavy": float(len(iu) / max(nh, 1)),
            "cov_deg_mean": float(2 * len(cu) / max(nh, 1)),
            # Elemental fractions
            "frac_C": float(np.mean(z_arr == 6)),
            "frac_N": float(np.mean(z_arr == 7)),
            "frac_O": float(np.mean(z_arr == 8)),
            "frac_F": float(np.mean(z_arr == 9)),
            "frac_S": float(np.mean(z_arr == 16)),
            "frac_Cl": float(np.mean(z_arr == 17)),
            "frac_Br": float(np.mean(z_arr == 35)),
            "frac_I": float(np.mean(z_arr == 53)),
            "frac_P": float(np.mean(z_arr == 15)),
            "frac_halogen": float(np.mean(np.isin(z_arr, [9, 17, 35, 53]))),
            "mean_Z": float(np.mean(z_arr)),
        }
        cs_low = str(row["crystal_system"]).lower()
        for cs in csys_vocab:
            e0_rec[f"csys_{cs}"] = 1.0 if cs_low == cs else 0.0
        e0_rec.update(pack)
        e0_rows.append(e0_rec)

    def cat_or(lst, tail, dtype):
        return np.concatenate(lst, axis=0) if lst else np.zeros((0,) + tail, dtype=dtype)

    np.savez(
        te_dir / "te_graphs.npz",
        hnode_ptr=np.array(hnode_ptr, dtype=np.int64),
        heavy_z=cat_or(buf_hz, (), np.uint8),
        heavy_pos=cat_or(buf_hpos, (3,), np.float32),
        enode_ptr=np.array(enode_ptr, dtype=np.int64),
        env_z=cat_or(buf_ez, (), np.uint8),
        env_pos=cat_or(buf_epos, (3,), np.float32),
        cov_ptr=np.array(cov_ptr, dtype=np.int64),
        cov_u=cat_or(buf_cu, (), np.uint16),
        cov_v=cat_or(buf_cv, (), np.uint16),
        cov_bt=cat_or(buf_cbt, (), np.uint8),
        intra_ptr=np.array(intra_ptr, dtype=np.int64),
        intra_u=cat_or(buf_iu, (), np.uint16),
        intra_v=cat_or(buf_iv, (), np.uint16),
        inter_ptr=np.array(inter_ptr, dtype=np.int64),
        inter_u=cat_or(buf_xu, (), np.uint16),
        inter_e=cat_or(buf_xe, (), np.uint16),
        pg_ptr=pg_ptr,
        pg_rots=pg_rots_all,
        alpha_tensor=alpha_tensor_all,
    )

    e0_df = pd.DataFrame(e0_rows)
    pq.write_table(pa.Table.from_pandas(e0_df, preserve_index=False), te_dir / "te_e0_features.parquet")

    g_mb = (te_dir / "te_graphs.npz").stat().st_size / 1e6
    print(f"[14_build_te_graphs] Done in {time.time()-t0:.1f}s!")
    print(f"  te_graphs.npz: {g_mb:.1f} MB | mean_mol_atoms={hnode_ptr[-1]/N:.1f}, mean_env_atoms={enode_ptr[-1]/N:.1f}, mean_inter_edges={inter_ptr[-1]/N:.1f}")
    print(f"  te_e0_features.parquet: {len(e0_df)} rows x {len(e0_df.columns)-2} numerical crystal descriptors")


if __name__ == "__main__":
    main()
