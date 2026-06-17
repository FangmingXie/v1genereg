#!/bin/bash
set -euo pipefail

# Ablation over temporal regularisation lambda values.
# Run from project root (same convention as s12/s13).
SAMPLES=("P8" "P14" "P21")
LAMBDAS=(0.0 0.01 0.1 1.0 10.0 100.0)

source /home/qlyu/miniforge3/etc/profile.d/conda.sh
conda activate chrombpnet_mt

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    export CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
        | sort -t',' -k2 -rn | head -1 | cut -d',' -f1 | tr -d ' ')
fi
echo "Using CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"

for LAM in "${LAMBDAS[@]}"; do
    echo "========== lambda=${LAM} =========="
    python scripts/run_multitask_train.py --samples "${SAMPLES[@]}" --lambda "$LAM"
    python scripts/run_multitask_eval.py  --samples "${SAMPLES[@]}" --lambda "$LAM"
done
