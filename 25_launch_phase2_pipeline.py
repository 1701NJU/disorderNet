#!/usr/bin/env python3
"""
Phase 2 Route A 3-GPU Master Orchestrator (25_launch_phase2_pipeline.py)

Stage 1 — Pretrain all 5 Matched 59k Models (30 epochs, seed 42, 0.00% downstream leakage):
  - Wave 1 (parallel on GPUs 0, 1, 2): E6 (Ordered SSL), E7 (Disordered SSL), E8 (Geo Cov)
  - Wave 2 (parallel on GPUs 0, 1):    E5_nodist (Occ Cov + Entropy), E5 (Full DisorderNet-Flex)

Stage 2 — Downstream Thermal Expansion Transfer & Few-Shot Learning Curve (3 GPUs):
  - Full 100% fine-tuning (3 seeds: 42, 123, 2026) for {E1_flex, E6, E7, E8, E5_nodist, E5}
  - Full 100% frozen-encoder probe (3 seeds) for {E6, E7, E8, E5_nodist, E5}
  - Few-shot learning curve {5%, 10%, 25%, 50%} x 3 seeds for {E1_flex, E6, E7, E8, E5_nodist, E5}

Stage 3 — Run complete cluster-bootstrap evaluation (`24_evaluate_phase2_complete.py`).
Supports automatic resume (skips any job whose summary JSON already exists).
"""

import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

PY = sys.executable
PRE_ROOT = Path("/data/disorderGNN/phase2/pretrained_models")
TE_ROOT = Path("/data/disorderGNN/phase2/thermal_expansion/phase2_runs")


def run_job(gpu: int, cmd: list, log_path: Path, label: str):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"[GPU {gpu}] START {label}", flush=True)
    with open(log_path, "w", encoding="utf-8") as lf:
        p = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)
    dt = (time.time() - t0) / 60.0
    st = "ok" if p.returncode == 0 else f"FAILED(rc={p.returncode})"
    print(f"[GPU {gpu}] DONE  {label} ({dt:.1f} min) -> {st}", flush=True)
    return p.returncode


def run_queue_on_gpus(jobs: list, gpus: list):
    q = queue.Queue()
    for j in jobs:
        q.put(j)
    failures = []

    def worker(gpu):
        while True:
            try:
                label, done_file, log_path, cmd_tpl = q.get_nowait()
            except queue.Empty:
                return
            if done_file.exists():
                print(f"[GPU {gpu}] SKIP  {label} (cached)", flush=True)
                q.task_done()
                continue
            cmd = [c.replace("__GPU__", str(gpu)) for c in cmd_tpl]
            rc = run_job(gpu, cmd, log_path, label)
            if rc != 0:
                failures.append((label, rc))
            q.task_done()

    threads = [threading.Thread(target=worker, args=(g,), daemon=False) for g in gpus]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    return failures


def main():
    t_all = time.time()
    print("=== PHASE 2 STAGE 1: PRETRAINING 5 MATCHED 59K MODELS (E6, E7, E8, E5_nodist, E5) ===", flush=True)
    pre_jobs = []
    for m in ["E6", "E7", "E8", "E5_nodist", "E5"]:
        out_dir = PRE_ROOT / m / "seed_42"
        pre_jobs.append((
            f"PRETRAIN {m} s42",
            out_dir / "pretrain_summary.json",
            out_dir / "pretrain.log",
            [PY, "/data/disorderGNN/20_pretrain_flex_suite.py", "--model", m, "--seed", "42", "--gpu", "__GPU__", "--epochs", "30"],
        ))
    fail1 = run_queue_on_gpus(pre_jobs, [0, 1, 2])
    if fail1:
        print("Stage 1 failures:", fail1)
        sys.exit(1)

    print(f"\n=== PHASE 2 STAGE 2: DOWNSTREAM THERMAL EXPANSION + FROZEN PROBE + FEW-SHOT ({(time.time()-t_all)/60:.1f} min elapsed) ===", flush=True)
    ds_jobs = []
    models_all = ["E1_flex", "E6", "E7", "E8", "E5_nodist", "E5"]
    seeds = [42, 123, 2026]

    # 2a) 100% full fine-tuning (highest priority!)
    for s in seeds:
        for m in models_all:
            out_d = TE_ROOT / m / "frac_100" / f"seed_{s}"
            ds_jobs.append((
                f"TE-FT {m} 100% s{s}",
                out_d / "run_summary.json",
                out_d / "train.log",
                [PY, "/data/disorderGNN/22_train_eval_flex_te.py", "--model", m, "--seed", str(s), "--frac", "1.0", "--gpu", "__GPU__", "--epochs", "120", "--patience", "20"],
            ))

    # 2b) 100% frozen-encoder probe (pure representation test!)
    for s in seeds:
        for m in ["E6", "E7", "E8", "E5_nodist", "E5"]:
            out_d = TE_ROOT / f"{m}_frz" / "frac_100" / f"seed_{s}"
            ds_jobs.append((
                f"TE-FRZ {m} 100% s{s}",
                out_d / "run_summary.json",
                out_d / "train.log",
                [PY, "/data/disorderGNN/22_train_eval_flex_te.py", "--model", m, "--seed", str(s), "--frac", "1.0", "--freeze", "--gpu", "__GPU__", "--epochs", "120", "--patience", "20"],
            ))

    # 2c) Few-shot learning curve: {5%, 10%, 25%, 50%} x 3 seeds
    for frac in [0.05, 0.10, 0.25, 0.50]:
        ftag = f"frac_{int(round(frac*100)):03d}"
        for s in seeds:
            for m in models_all:
                out_d = TE_ROOT / m / ftag / f"seed_{s}"
                ds_jobs.append((
                    f"TE-FS {m} {ftag} s{s}",
                    out_d / "run_summary.json",
                    out_d / "train.log",
                    [PY, "/data/disorderGNN/22_train_eval_flex_te.py", "--model", m, "--seed", str(s), "--frac", str(frac), "--gpu", "__GPU__", "--epochs", "120", "--patience", "20"],
                ))

    fail2 = run_queue_on_gpus(ds_jobs, [0, 1, 2])
    if fail2:
        print("Stage 2 failures:", fail2)
        sys.exit(1)

    print(f"\n=== PHASE 2 STAGE 3: FINAL COMPLETE EVALUATION & CLUSTER BOOTSTRAP ({(time.time()-t_all)/60:.1f} min elapsed) ===", flush=True)
    rc3 = subprocess.run([PY, "/data/disorderGNN/24_evaluate_phase2_complete.py", "--seeds", "42", "123", "2026", "--n-boot", "1000"]).returncode
    print(f"\n[Phase 2 Master] ALL STAGES COMPLETE in {(time.time()-t_all)/60:.1f} min (rc3={rc3})", flush=True)
    if rc3 != 0:
        sys.exit(rc3)


if __name__ == "__main__":
    main()
