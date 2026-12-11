#!/usr/bin/env python3
"""
Parallel 3-GPU orchestrator for Phase 3 E9 Hybrid Pretraining Suite (30_launch_e9_suite.py).
  GPU 0: E9c (25 ep) -> E9b --lam 1.0 (15 ep)
  GPU 1: E9b --lam 0.1 (15 ep) -> E9a --lam 0.3 (30 ep)
  GPU 2: E9b --lam 0.3 (15 ep)
"""

import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PY = "/data/miniconda3/envs/1701/bin/python"
SCRIPT = "/data/disorderGNN/29_train_e9_hybrid.py"
LOG_DIR = Path("/data/disorderGNN/phase2/logs/e9_pretrain")
LOG_DIR.mkdir(parents=True, exist_ok=True)


def run_job(tag: str, variant: str, lam: float, gpu: int, epochs: int):
    log_path = LOG_DIR / f"{tag}_s42.log"
    cmd = [
        PY, "-u", SCRIPT,
        "--variant", variant,
        "--lam", str(lam),
        "--seed", "42",
        "--gpu", str(gpu),
        "--epochs", str(epochs),
    ]
    env = dict(os.environ)
    env["PYTHONPATH"] = "/data/disorderGNN"
    t0 = time.time()
    print(f"[LAUNCH] {tag} on GPU {gpu} ({epochs} ep) -> {log_path}", flush=True)
    with open(log_path, "w", encoding="utf-8") as lf:
        rc = subprocess.call(cmd, cwd="/data/disorderGNN", env=env, stdout=lf, stderr=subprocess.STDOUT)
    dt = (time.time() - t0) / 60.0
    print(f"[DONE]   {tag} on GPU {gpu} rc={rc} ({dt:.1f} min)", flush=True)
    if rc != 0:
        raise RuntimeError(f"{tag} failed with rc={rc}; see {log_path}")


def gpu0_worker():
    run_job("E9c", "E9c", 0.3, 0, 25)
    run_job("E9b_lam1p0", "E9b", 1.0, 0, 15)


def gpu1_worker():
    run_job("E9b_lam0p1", "E9b", 0.1, 1, 15)
    run_job("E9a_lam0p3", "E9a", 0.3, 1, 30)


def gpu2_worker():
    run_job("E9b_lam0p3", "E9b", 0.3, 2, 15)


def main():
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(gpu0_worker), ex.submit(gpu1_worker), ex.submit(gpu2_worker)]
        for f in futs:
            f.result()
    print(f"\nALL E9 PRETRAINING COMPLETE in {(time.time() - t0)/60.0:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
