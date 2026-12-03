#!/bin/bash
set -euo pipefail

# Control for the s17 FiLM warm-start test: continue training the λ=0 heads model for the same
# ≤5 epochs (patience 2, same lr and seed), so extra training alone can be compared with FiLM.
# Run from project root.
SAMPLES=("P8" "P14" "P21")

source /home/qlyu/miniforge3/etc/profile.d/conda.sh
conda activate chrombpnet_mt

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    export CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
        | sort -t',' -k2 -rn | head -1 | cut -d',' -f1 | tr -d ' ')
fi
echo "Using CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"

ARGS=(--samples "${SAMPLES[@]}" --conditioning heads --warm-start)
python scripts/run_multitask_train.py      "${ARGS[@]}"
python scripts/run_multitask_eval.py       "${ARGS[@]}"
python scripts/run_multitask_cross_eval.py "${ARGS[@]}"
