#!/bin/bash
set -euo pipefail

# Plan 10: interpret a FiLM model — per timepoint: DeepSHAP profile scores on 30K peaks, TF-MoDISco,
# TOMTOM report, marginal footprints, per-task QC report (run_multitask_interpret.py).
# Each timepoint uses a single-condition copy of the model (condition baked in; see plan 10).
# Run from project root. MODE: film_all | film_output (default film_all). GPU: $GPU (default 2).
MODE=${MODE:-film_all}
SAMPLES=("P8" "P14" "P21")
MEM_LIMIT_MB=16384

source /home/qlyu/miniforge3/etc/profile.d/conda.sh
conda activate chrombpnet_mt
export CUDA_VISIBLE_DEVICES=${GPU:-2}
export TF_FORCE_GPU_ALLOW_GROWTH=true
export TF_GPU_MEMORY_LIMIT_MB=$MEM_LIMIT_MB
echo "Using CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}; interpreting ${MODE}"

python scripts/run_multitask_interpret.py --samples "${SAMPLES[@]}" --conditioning "$MODE"
echo "s20 done"
