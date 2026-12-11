#!/usr/bin/env python3
"""
CSD-Disorder V1 Dataset Loader (`dataset_loader.py`)

Lightweight, zero-CCDC-dependency reader for `/data/disorderGNN/dataset_v1`.
Supports:
  - Filtering by split, organic/organometallic, single-assembly 2-state, non-degenerate, motif, etc.
  - O(1) loading of shared heavy-atom topology graph + aligned multi-conformer 3D coordinates [K, Nh, 3]
  - Loading full all-atom (incl. H) conformer coordinates
  - Lossless P1 periodic unit-cell reconstruction from (asu, symops, cell_matrix) with
    special-position deduplication for periodic GNN / MACE / DFT workflows
"""

from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pyarrow.parquet as pq


def reconstruct_p1_unit_cell(
    asu_z: np.ndarray,
    asu_frac: np.ndarray,
    asu_is_dis: np.ndarray,
    symop_rot: np.ndarray,
    symop_tran: np.ndarray,
    cell_matrix: np.ndarray,
    dedup_tol_A: float = 0.10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Reconstruct the deduplicated P1 unit cell from asymmetric-unit coordinates
    and space-group symmetry operators.

    Returns:
      p1_z       : (N_p1,) uint8 atomic numbers
      p1_frac    : (N_p1, 3) float32 wrapped fractional coordinates in [0, 1)
      p1_cart    : (N_p1, 3) float32 Cartesian coordinates in Angstrom
      p1_is_dis  : (N_p1,) bool mask indicating atoms belonging to the disordered assembly
    """
    if len(asu_z) == 0 or len(symop_rot) == 0:
        return (
            np.zeros((0,), dtype=np.uint8),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0,), dtype=np.bool_),
        )

    S = len(symop_rot)
    N = len(asu_z)
    # Apply all S symmetry operators: (S, N, 3)
    rot_f = symop_rot.astype(np.float64)
    all_frac = np.einsum("sij,nj->sni", rot_f, asu_frac.astype(np.float64)) + symop_tran[:, None, :].astype(np.float64)
    all_frac = np.mod(all_frac, 1.0)
    all_frac = all_frac.reshape(S * N, 3)
    all_z = np.tile(asu_z, S)
    all_dis = np.tile(asu_is_dis, S)

    # Fast spatial deduplication for special-position atoms (atoms mapped onto themselves)
    orth = cell_matrix.astype(np.float64)
    # Quantize to 0.02 A grid? Safer: exact periodic distance check only when S > 1
    if S == 1:
        p1_frac = all_frac.astype(np.float32)
        p1_cart = (all_frac @ orth.T).astype(np.float32)
        return all_z, p1_frac, p1_cart, all_dis

    # Greedy deduplication grouped by atomic number (very fast for typical P1 cells <= 2000 atoms)
    keep_indices: List[int] = []
    for z_val in np.unique(all_z):
        idxs = np.nonzero(all_z == z_val)[0]
        f_sub = all_frac[idxs]
        kept_local: List[int] = []
        kept_fracs: List[np.ndarray] = []
        for pos_i, fi in enumerate(f_sub):
            if not kept_fracs:
                kept_local.append(idxs[pos_i])
                kept_fracs.append(fi)
                continue
            kf = np.asarray(kept_fracs)
            df = kf - fi[None, :]
            df -= np.round(df)
            d = np.linalg.norm(df @ orth.T, axis=-1)
            if np.min(d) >= dedup_tol_A:
                kept_local.append(idxs[pos_i])
                kept_fracs.append(fi)
        keep_indices.extend(kept_local)

    keep_arr = np.array(sorted(keep_indices), dtype=np.int64)
    p1_frac = all_frac[keep_arr].astype(np.float32)
    p1_cart = (all_frac[keep_arr] @ orth.T).astype(np.float32)
    return all_z[keep_arr], p1_frac, p1_cart, all_dis[keep_arr]


class CSDDisorderV1Dataset:
    """Random-access reader over sharded CSD-Disorder V1 `.npz` files + master Parquet index."""

    def __init__(
        self,
        root_dir: str = "/data/disorderGNN/dataset_v1",
        index_file: Optional[str] = None,
        split: Optional[str] = None,
        organic_only: bool = False,
        non_degenerate_only: bool = False,
        single_assembly_2state_only: bool = False,
        main_mol_or_ligand_only: bool = False,
        primary_dedup_only: bool = False,
        max_r_factor: Optional[float] = None,
        require_temperature: bool = False,
        cache_shards: int = 8,
    ):
        self.root_dir = Path(root_dir).resolve()
        self.shards_dir = self.root_dir / "shards"
        if index_file is None:
            cand = self.root_dir / "v1_assemblies_index.parquet"
            if not cand.exists():
                cand = self.root_dir / "v1_assemblies_raw.parquet"
            index_path = cand
        else:
            index_path = Path(index_file)

        df = pq.read_table(index_path).to_pandas()
        if split is not None and "split" in df.columns:
            df = df[df["split"] == split]
        if organic_only:
            df = df[df["is_organic"]]
        if non_degenerate_only:
            df = df[df["is_non_degenerate_occ"]]
        if single_assembly_2state_only:
            df = df[(df["entry_n_assemblies"] == 1) & (df["n_conformers"] == 2)]
        if main_mol_or_ligand_only:
            df = df[~df["is_solvent_or_counterion_only"]]
        if primary_dedup_only and "is_primary_dedup" in df.columns:
            df = df[df["is_primary_dedup"]]
        if max_r_factor is not None:
            df = df[df["r_factor"].notna() & (df["r_factor"] <= max_r_factor)]
        if require_temperature:
            df = df[df["temperature_K"].notna()]

        self.df = df.reset_index(drop=True)
        self._load_shard = lru_cache(maxsize=cache_shards)(self._load_shard_uncached)

    def _load_shard_uncached(self, shard_id: int) -> Dict[str, np.ndarray]:
        path = self.shards_dir / f"v1_shard_{int(shard_id):03d}.npz"
        with np.load(path, allow_pickle=False) as data:
            return {k: data[k] for k in data.files}

    def __len__(self) -> int:
        return len(self.df)

    def get_record(self, idx: int, include_all_atoms: bool = True, include_asu: bool = True, bidirectional_edges: bool = True) -> Dict:
        row = self.df.iloc[idx]
        shard_id = int(row["shard_id"])
        i = int(row["idx_in_shard"])
        sh = self._load_shard(shard_id)

        k_conf = int(sh["n_conformers"][i])
        c0, c1 = int(sh["conf_ptr"][i]), int(sh["conf_ptr"][i + 1])
        occs = sh["occupancies"][c0:c1]

        hn0, hn1 = int(sh["heavy_node_ptr"][i]), int(sh["heavy_node_ptr"][i + 1])
        nh = hn1 - hn0
        he0, he1 = int(sh["heavy_edge_ptr"][i]), int(sh["heavy_edge_ptr"][i + 1])
        hc0, hc1 = int(sh["heavy_coord_ptr"][i]), int(sh["heavy_coord_ptr"][i + 1])

        ei = sh["heavy_edge_index"][:, he0:he1]
        bt = sh["heavy_bond_type"][he0:he1]
        if bidirectional_edges and ei.shape[1] > 0:
            ei = np.concatenate([ei, ei[::-1]], axis=1)
            bt = np.concatenate([bt, bt], axis=0)

        s0, s1 = int(sh["symop_ptr"][i]), int(sh["symop_ptr"][i + 1])

        out = {
            "sample_id": str(sh["sample_id"][i]),
            "refcode": str(sh["refcode"][i]),
            "assembly_id": int(sh["assembly_id"][i]),
            "n_conformers": k_conf,
            "occupancies": occs,
            "temperature_K": float(sh["temperature_K"][i]),
            "delta_G_kcal": None if row["delta_G_kcal"] is None else float(row["delta_G_kcal"]),
            "cell_lengths": sh["cell_lengths"][i],
            "cell_angles": sh["cell_angles"][i],
            "cell_matrix": sh["cell_matrix"][i],
            "spacegroup_number": int(sh["spacegroup_number"][i]),
            "z_prime": float(sh["z_prime"][i]),
            "symop_rot": sh["symop_rot"][s0:s1],
            "symop_tran": sh["symop_tran"][s0:s1],
            "heavy_z": sh["heavy_z"][hn0:hn1],
            "heavy_is_disordered": sh["heavy_is_disordered"][hn0:hn1],
            "heavy_component_id": sh["heavy_component_id"][hn0:hn1],
            "heavy_edge_index": ei,
            "heavy_bond_type": bt,
            "heavy_frac_coords": sh["heavy_frac_coords"][hc0:hc1].reshape(k_conf, nh, 3),
            "heavy_cart_coords": sh["heavy_cart_coords"][hc0:hc1].reshape(k_conf, nh, 3),
            "meta": row.to_dict(),
        }

        if include_all_atoms:
            all_list = []
            for gk in range(c0, c1):
                a0, a1 = int(sh["all_conf_ptr"][gk]), int(sh["all_conf_ptr"][gk + 1])
                all_list.append(
                    {
                        "z": sh["all_z"][a0:a1],
                        "is_disordered": sh["all_is_disordered"][a0:a1],
                        "frac_coords": sh["all_frac_coords"][a0:a1],
                        "cart_coords": sh["all_cart_coords"][a0:a1],
                    }
                )
            out["all_atoms_per_conformer"] = all_list

        if include_asu:
            asu_list = []
            for gk in range(c0, c1):
                u0, u1 = int(sh["asu_conf_ptr"][gk]), int(sh["asu_conf_ptr"][gk + 1])
                asu_list.append(
                    {
                        "z": sh["asu_z"][u0:u1],
                        "is_disordered": sh["asu_is_disordered"][u0:u1],
                        "frac_coords": sh["asu_frac_coords"][u0:u1],
                    }
                )
            out["asu_per_conformer"] = asu_list

        return out

    def get_p1_unit_cells(self, idx: int) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        rec = self.get_record(idx, include_all_atoms=False, include_asu=True, bidirectional_edges=False)
        return [
            reconstruct_p1_unit_cell(
                asu["z"],
                asu["frac_coords"],
                asu["is_disordered"],
                rec["symop_rot"],
                rec["symop_tran"],
                rec["cell_matrix"],
            )
            for asu in rec["asu_per_conformer"]
        ]
