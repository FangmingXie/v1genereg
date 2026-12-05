#!/bin/bash
set -euo pipefail

# Plan 11 E1 (plan 09 adapted): counts DeepSHAP at each condition of a FiLM model, Δ tracks for every pair,
# and TF-MoDISco on each (run_multitask_diff_interpret.py). Needs s20 (single-condition models, 30K regions).
# Default model: from-scratch film_all (its embedding interpolates best; plan 11 tier A results).
# Run from project root. MODE (default film_all), GPU (default 0).
MODE=${MODE:-film_all}
SAMPLES=("P8" "P14" "P21")
MEM_LIMIT_MB=16384

source /home/qlyu/miniforge3/etc/profile.d/conda.sh
conda activate chrombpnet_mt
export CUDA_VISIBLE_DEVICES=${GPU:-0}
export TF_FORCE_GPU_ALLOW_GROWTH=true
export TF_GPU_MEMORY_LIMIT_MB=$MEM_LIMIT_MB
echo "Using CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}; ${MODE}"

python scripts/run_multitask_diff_interpret.py --samples "${SAMPLES[@]}" --conditioning "$MODE"
echo "s24 done"
