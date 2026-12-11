#!/usr/bin/env bash
# Helper wrapper to run Python scripts in /data/disorderGNN using the working
# CCDC 3.6.0 + Gemmi 0.6.7 + NetworkX environment (/data/miniconda3/envs/1701).
# Sets LD_LIBRARY_PATH so ccdc/_lib/_UtilitiesLib.so resolves libGL.so.1 cleanly.
set -euo pipefail
export LD_LIBRARY_PATH="/data/miniconda3/envs/1701/lib:${LD_LIBRARY_PATH:-}"
exec /data/miniconda3/envs/1701/bin/python "$@"
