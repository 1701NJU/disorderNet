#!/usr/bin/env python3
"""
3-GPU Parallel Orchestrator for the Phase 1 Neural Benchmark Matrix
(12_launch_phase1_matrix.py)

Schedules {B3, B4, B5, D1, D2, D3} x {seeds} across available GPUs (default 0,1,2)
with one dedicated process per GPU, automatic resume (skips runs with existing
`run_summary.json`), and per-run logs.
"""

import argparse
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path


def worker(gpu_id: int, job_queue: queue.Queue, extra_args: list, results: list, phase1_dir: Path):
    py = sys.executable
    while True:
        try:
            model, seed = job_queue.get_nowait()
        except queue.Empty:
            return

        out_dir = phase1_dir / "runs" / model / f"seed_{seed}"
        out_dir.mkdir(parents=True, exist_ok=True)
        done_file = out_dir / "run_summary.json"
        if done_file.exists():
            print(f"[GPU {gpu_id}] SKIP {model} seed={seed} (already complete)", flush=True)
            results.append((model, seed, 0, 0.0, "cached"))
            job_queue.task_done()
            continue

        log_path = out_dir / "train.log"
        cmd = [
            py,
            "/data/disorderGNN/10_train_neural.py",
            "--model", model,
            "--seed", str(seed),
            "--gpu", str(gpu_id),
            "--phase1-dir", str(phase1_dir),
        ] + extra_args

        t0 = time.time()
        print(f"[GPU {gpu_id}] START {model} seed={seed} -> {log_path}", flush=True)
        with open(log_path, "w", encoding="utf-8") as lf:
            proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)
        dt = time.time() - t0
        status = "ok" if proc.returncode == 0 else f"FAILED(rc={proc.returncode})"
        print(f"[GPU {gpu_id}] DONE  {model} seed={seed} ({dt/60:.1f} min) -> {status}", flush=True)
        results.append((model, seed, proc.returncode, dt, status))
        job_queue.task_done()


def main():
    parser = argparse.ArgumentParser(description="Launch Phase-1 neural benchmark matrix across GPUs.")
    parser.add_argument("--models", nargs="+", default=["D3", "B4", "D2", "D1", "B3", "B5"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    parser.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--phase1-dir", default="/data/disorderGNN/phase1")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--max-edges", type=int, default=None)
    args = parser.parse_args()

    p1_dir = Path(args.phase1_dir).resolve()
    extra = ["--epochs", str(args.epochs), "--patience", str(args.patience)]
    if args.max_edges is not None:
        extra += ["--max-edges", str(args.max_edges)]

    # Order seed-first so all models complete seed 42 before moving to seed 123 and 2026
    q = queue.Queue()
    for seed in args.seeds:
        for model in args.models:
            q.put((model, seed))

    print(f"[launcher] Queued {q.qsize()} runs across GPUs {args.gpus}: models={args.models}, seeds={args.seeds}", flush=True)
    results = []
    threads = []
    t0 = time.time()
    for gpu_id in args.gpus:
        th = threading.Thread(target=worker, args=(gpu_id, q, extra, results, p1_dir), daemon=False)
        th.start()
        threads.append(th)

    for th in threads:
        th.join()

    n_fail = sum(1 for r in results if r[2] != 0)
    print(f"\n[launcher] ALL {len(results)} runs finished in {(time.time()-t0)/60:.1f} min (failures={n_fail})", flush=True)
    if n_fail > 0:
        for r in results:
            if r[2] != 0:
                print("  FAILED:", r)
        sys.exit(1)


if __name__ == "__main__":
    main()
