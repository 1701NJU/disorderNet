#!/usr/bin/env python3
"""
In-Memory Graph Dataset & Dynamic Edge-Budget Batching (`disnet/data.py`)

Loads `phase1/graph_cache/phase1_graphs.npz` once into RAM and serves fast
edge-budgeted batches for isolated (`use_crystal_env=False`) or periodic
3-edge-type (`use_crystal_env=True`) PaiNN / DisorderNet models.

Guarantees:
  - Training batches randomly swap conformer order (A, B) <-> (B, A) with p = 0.5 per crystal.
  - Evaluation supports deterministic canonical `(A, B)` (`eval_swap`) AND exact reversed
    `(B, A)` (`invert_eval_order=True`) to audit conformer-swap consistency error <= 1e-6.
  - Dynamic batch sizing caps total directed edges per batch rather than fixed crystal count.
"""

from pathlib import Path
from typing import Dict, Iterator, List, Optional

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset, Sampler


class Phase1GraphStore:
    """Shared in-memory CSR store for all Phase-1 precomputed crystal graphs."""

    def __init__(self, npz_path: str = "/data/disorderGNN/phase1/graph_cache/phase1_graphs.npz"):
        with np.load(npz_path, allow_pickle=False) as d:
            self.hnode_ptr = d["hnode_ptr"]
            self.heavy_z = d["heavy_z"]
            self.heavy_is_dis = d["heavy_is_dis"]
            self.heavy_is_moved = d["heavy_is_moved"]
            self.heavy_cart0 = d["heavy_cart0"]
            self.heavy_cart1 = d["heavy_cart1"]

            self.enode_ptr = d["enode_ptr"]
            self.env_z = d["env_z"]
            self.env_cart = d["env_cart"]

            self.cov_ptr = d["cov_ptr"]
            self.cov_u = d["cov_u"]
            self.cov_v = d["cov_v"]
            self.cov_bt = d["cov_bt"]

            self.intra0_ptr = d["intra0_ptr"]
            self.intra0_u = d["intra0_u"]
            self.intra0_v = d["intra0_v"]

            self.intra1_ptr = d["intra1_ptr"]
            self.intra1_u = d["intra1_u"]
            self.intra1_v = d["intra1_v"]

            self.inter0_ptr = d["inter0_ptr"]
            self.inter0_u = d["inter0_u"]
            self.inter0_e = d["inter0_e"]

            self.inter1_ptr = d["inter1_ptr"]
            self.inter1_u = d["inter1_u"]
            self.inter1_e = d["inter1_e"]


class DynamicEdgeBatchSampler(Sampler[List[int]]):
    """
    Groups sample indices into variable-size batches capped by `max_edges`
    (total directed edges across both conformers A and B) and `max_batch_size`.
    """

    def __init__(
        self,
        edge_counts: np.ndarray,
        max_edges: int = 100000,
        max_batch_size: int = 128,
        shuffle: bool = True,
        seed: int = 42,
    ):
        self.edge_counts = np.asarray(edge_counts, dtype=np.int64)
        self.max_edges = int(max_edges)
        self.max_batch_size = int(max_batch_size)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def _build_batches(self) -> List[List[int]]:
        n = len(self.edge_counts)
        if self.shuffle:
            rng = np.random.default_rng(self.seed + self.epoch * 1009)
            # Mega-bucket shuffle by approximate edge count for low variance & high GPU occupancy
            order = np.argsort(self.edge_counts)
            bucket_sz = 2048
            indices = []
            for start in range(0, n, bucket_sz):
                b = order[start : start + bucket_sz].copy()
                rng.shuffle(b)
                indices.append(b)
            rng.shuffle(indices)
            perm = np.concatenate(indices) if indices else np.arange(n)
        else:
            perm = np.arange(n)

        batches: List[List[int]] = []
        cur: List[int] = []
        cur_edges = 0
        for idx in perm.tolist():
            ec = int(self.edge_counts[idx])
            if cur and (cur_edges + ec > self.max_edges or len(cur) >= self.max_batch_size):
                batches.append(cur)
                cur = [idx]
                cur_edges = ec
            else:
                cur.append(idx)
                cur_edges += ec
        if cur:
            batches.append(cur)

        if self.shuffle:
            rng = np.random.default_rng(self.seed + self.epoch * 7919 + 17)
            rng.shuffle(batches)
        return batches

    def __iter__(self) -> Iterator[List[int]]:
        return iter(self._build_batches())

    def __len__(self) -> int:
        return len(self._build_batches())


class DisorderPairDataset(Dataset):
    """Dataset wrapper returning lightweight index tuples; actual tensor assembly happens in collate_fn."""

    def __init__(
        self,
        df: pd.DataFrame,
        store: Phase1GraphStore,
        use_crystal_env: bool = True,
        random_swap: bool = False,
        invert_eval_order: bool = False,
    ):
        self.df = df.reset_index(drop=True)
        self.store = store
        self.use_crystal_env = bool(use_crystal_env)
        self.random_swap = bool(random_swap)
        self.invert_eval_order = bool(invert_eval_order)

        self.graph_idx = self.df["graph_idx"].to_numpy(dtype=np.int64)
        self.eval_swap = self.df["eval_swap"].to_numpy(dtype=np.bool_)
        self.p_A = self.df["p_A"].to_numpy(dtype=np.float32)
        self.temp_K = self.df["temperature_K"].fillna(150.0).to_numpy(dtype=np.float32)

        # Compute exact per-sample directed edge count for dynamic batching
        g = self.graph_idx
        cov_cnt = self.store.cov_ptr[g + 1] - self.store.cov_ptr[g]
        intra_cnt = (self.store.intra0_ptr[g + 1] - self.store.intra0_ptr[g]) + (
            self.store.intra1_ptr[g + 1] - self.store.intra1_ptr[g]
        )
        if self.use_crystal_env:
            inter_cnt = (self.store.inter0_ptr[g + 1] - self.store.inter0_ptr[g]) + (
                self.store.inter1_ptr[g + 1] - self.store.inter1_ptr[g]
            )
            self.edge_counts = 4 * cov_cnt + 2 * intra_cnt + 2 * inter_cnt
        else:
            self.edge_counts = 4 * cov_cnt + 2 * intra_cnt

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> int:
        return idx

    def collate(self, batch_indices: List[int]) -> Dict[str, torch.Tensor]:
        st = self.store
        B = len(batch_indices)
        use_env = self.use_crystal_env

        # Determine swap orientation per sample in batch:
        #   swap_flag == False => A = slot 0, B = slot 1
        #   swap_flag == True  => A = slot 1, B = slot 0
        # Remember self.p_A corresponds to orientation `self.eval_swap[idx]`.
        # If final swap_flag != self.eval_swap[idx], target y_A = 1 - self.p_A[idx]!
        z_list = []
        is_env_list = []
        is_dis_list = []
        pos_A_list = []
        pos_B_list = []
        node_batch_list = []
        target_global_idx_list = []
        target_batch_list = []

        # Shared covalent edges indexed over TARGET-ONLY compacted indices [0 .. sum_Nh - 1]
        cov_tgt_u_list = []
        cov_tgt_v_list = []
        cov_tgt_bt_list = []

        # Full conformer edges (for PaiNN encoder) indexed over [0 .. sum_(Nh+Ne) - 1]
        eA_src, eA_dst, eA_type, eA_bo = [], [], [], []
        eB_src, eB_dst, eB_type, eB_bo = [], [], [], []

        y_A = np.empty(B, dtype=np.float32)
        temps = np.empty(B, dtype=np.float32)

        node_offset = 0
        tgt_offset = 0

        for b_i, idx in enumerate(batch_indices):
            g = int(self.graph_idx[idx])
            base_swap = bool(self.eval_swap[idx])
            if self.random_swap:
                do_flip = bool(np.random.random() < 0.5)
            else:
                do_flip = self.invert_eval_order

            use_swap = base_swap ^ do_flip
            y_A[b_i] = (1.0 - self.p_A[idx]) if do_flip else self.p_A[idx]
            temps[b_i] = self.temp_K[idx]

            hn0, hn1 = int(st.hnode_ptr[g]), int(st.hnode_ptr[g + 1])
            nh = hn1 - hn0
            hz = st.heavy_z[hn0:hn1]
            hdis = st.heavy_is_dis[hn0:hn1] | st.heavy_is_moved[hn0:hn1]
            c0 = st.heavy_cart0[hn0:hn1]
            c1 = st.heavy_cart1[hn0:hn1]

            if not use_swap:
                pos_tA, pos_tB = c0, c1
            else:
                pos_tA, pos_tB = c1, c0

            if use_env:
                en0, en1 = int(st.enode_ptr[g]), int(st.enode_ptr[g + 1])
                ne = en1 - en0
                ez = st.env_z[en0:en1]
                ec = st.env_cart[en0:en1]
            else:
                ne = 0

            n_tot = nh + ne
            if ne > 0:
                z_list.append(np.concatenate([hz, ez]))
                is_env_arr = np.zeros(n_tot, dtype=np.int64)
                is_env_arr[nh:] = 1
                is_env_list.append(is_env_arr)
                is_dis_arr = np.zeros(n_tot, dtype=np.int64)
                is_dis_arr[:nh] = hdis.astype(np.int64)
                is_dis_list.append(is_dis_arr)
                pos_A_list.append(np.concatenate([pos_tA, ec], axis=0))
                pos_B_list.append(np.concatenate([pos_tB, ec], axis=0))
            else:
                z_list.append(hz)
                is_env_list.append(np.zeros(nh, dtype=np.int64))
                is_dis_list.append(hdis.astype(np.int64))
                pos_A_list.append(pos_tA)
                pos_B_list.append(pos_tB)

            node_batch_list.append(np.full(n_tot, b_i, dtype=np.int64))
            target_global_idx_list.append(np.arange(node_offset, node_offset + nh, dtype=np.int64))
            target_batch_list.append(np.full(nh, b_i, dtype=np.int64))

            # Covalent edges (shared by A & B; bidirectional)
            cp0, cp1 = int(st.cov_ptr[g]), int(st.cov_ptr[g + 1])
            if cp1 > cp0:
                cu = st.cov_u[cp0:cp1].astype(np.int64)
                cv = st.cov_v[cp0:cp1].astype(np.int64)
                cbt = st.cov_bt[cp0:cp1].astype(np.int64)
                # Target-only covalent edges for Module B differential MP
                cov_tgt_u_list.append(np.concatenate([cu, cv]) + tgt_offset)
                cov_tgt_v_list.append(np.concatenate([cv, cu]) + tgt_offset)
                cov_tgt_bt_list.append(np.concatenate([cbt, cbt]))
                # Full-graph covalent edges
                s_cov = np.concatenate([cu, cv]) + node_offset
                d_cov = np.concatenate([cv, cu]) + node_offset
                t_cov = np.zeros(len(s_cov), dtype=np.int64)
                b_cov = np.concatenate([cbt, cbt])
                eA_src.append(s_cov); eA_dst.append(d_cov); eA_type.append(t_cov); eA_bo.append(b_cov)
                eB_src.append(s_cov); eB_dst.append(d_cov); eB_type.append(t_cov); eB_bo.append(b_cov)

            # Intra-spatial edges (slot 0 vs slot 1)
            i0a, i0b = int(st.intra0_ptr[g]), int(st.intra0_ptr[g + 1])
            i1a, i1b = int(st.intra1_ptr[g]), int(st.intra1_ptr[g + 1])
            iu0, iv0 = st.intra0_u[i0a:i0b].astype(np.int64), st.intra0_v[i0a:i0b].astype(np.int64)
            iu1, iv1 = st.intra1_u[i1a:i1b].astype(np.int64), st.intra1_v[i1a:i1b].astype(np.int64)
            if not use_swap:
                iuA, ivA, iuB, ivB = iu0, iv0, iu1, iv1
            else:
                iuA, ivA, iuB, ivB = iu1, iv1, iu0, iv0

            if len(iuA) > 0:
                s = np.concatenate([iuA, ivA]) + node_offset
                d = np.concatenate([ivA, iuA]) + node_offset
                eA_src.append(s); eA_dst.append(d)
                eA_type.append(np.ones(len(s), dtype=np.int64))
                eA_bo.append(np.zeros(len(s), dtype=np.int64))
            if len(iuB) > 0:
                s = np.concatenate([iuB, ivB]) + node_offset
                d = np.concatenate([ivB, iuB]) + node_offset
                eB_src.append(s); eB_dst.append(d)
                eB_type.append(np.ones(len(s), dtype=np.int64))
                eB_bo.append(np.zeros(len(s), dtype=np.int64))

            # Inter-periodic edges (bidirectional target <-> env)
            if use_env and ne > 0:
                x0a, x0b = int(st.inter0_ptr[g]), int(st.inter0_ptr[g + 1])
                x1a, x1b = int(st.inter1_ptr[g]), int(st.inter1_ptr[g + 1])
                xu0, xe0 = st.inter0_u[x0a:x0b].astype(np.int64), st.inter0_e[x0a:x0b].astype(np.int64) + nh
                xu1, xe1 = st.inter1_u[x1a:x1b].astype(np.int64), st.inter1_e[x1a:x1b].astype(np.int64) + nh
                if not use_swap:
                    xuA, xeA, xuB, xeB = xu0, xe0, xu1, xe1
                else:
                    xuA, xeA, xuB, xeB = xu1, xe1, xu0, xe0

                if len(xuA) > 0:
                    s = np.concatenate([xeA, xuA]) + node_offset
                    d = np.concatenate([xuA, xeA]) + node_offset
                    eA_src.append(s); eA_dst.append(d)
                    eA_type.append(np.full(len(s), 2, dtype=np.int64))
                    eA_bo.append(np.zeros(len(s), dtype=np.int64))
                if len(xuB) > 0:
                    s = np.concatenate([xeB, xuB]) + node_offset
                    d = np.concatenate([xuB, xeB]) + node_offset
                    eB_src.append(s); eB_dst.append(d)
                    eB_type.append(np.full(len(s), 2, dtype=np.int64))
                    eB_bo.append(np.zeros(len(s), dtype=np.int64))

            node_offset += n_tot
            tgt_offset += nh

        def cat_i64(lst):
            return torch.from_numpy(np.concatenate(lst, axis=0)) if lst else torch.zeros(0, dtype=torch.long)

        edge_index_A = torch.stack([cat_i64(eA_src), cat_i64(eA_dst)], dim=0)
        edge_index_B = torch.stack([cat_i64(eB_src), cat_i64(eB_dst)], dim=0)
        cov_tgt_ei = torch.stack([cat_i64(cov_tgt_u_list), cat_i64(cov_tgt_v_list)], dim=0)

        return {
            "z": torch.from_numpy(np.concatenate(z_list, axis=0)).long().clamp(0, 99),
            "is_env": torch.from_numpy(np.concatenate(is_env_list, axis=0)).long(),
            "is_dis": torch.from_numpy(np.concatenate(is_dis_list, axis=0)).long(),
            "pos_A": torch.from_numpy(np.concatenate(pos_A_list, axis=0)),
            "pos_B": torch.from_numpy(np.concatenate(pos_B_list, axis=0)),
            "node_batch": torch.from_numpy(np.concatenate(node_batch_list, axis=0)),
            "target_idx": torch.from_numpy(np.concatenate(target_global_idx_list, axis=0)),
            "target_batch": torch.from_numpy(np.concatenate(target_batch_list, axis=0)),
            "edge_index_A": edge_index_A,
            "edge_type_A": cat_i64(eA_type),
            "edge_bo_A": cat_i64(eA_bo).clamp(0, 7),
            "edge_index_B": edge_index_B,
            "edge_type_B": cat_i64(eB_type),
            "edge_bo_B": cat_i64(eB_bo).clamp(0, 7),
            "cov_tgt_edge_index": cov_tgt_ei,
            "cov_tgt_bt": cat_i64(cov_tgt_bt_list).clamp(0, 7),
            "temp_K": torch.from_numpy(temps),
            "y_A": torch.from_numpy(y_A),
            "batch_size": B,
        }
