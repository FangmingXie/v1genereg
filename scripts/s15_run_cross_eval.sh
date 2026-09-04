#!/bin/bash
set -euo pipefail

source /home/qlyu/miniforge3/etc/profile.d/conda.sh
conda activate chrombpnet_mt

SCRIPT="scripts/run_multitask_cross_eval.py"
[[ -f "$SCRIPT" ]] || { echo "ERROR: $SCRIPT not found"; exit 1; }

# Select the GPU with the most free memory, unless caller already set CUDA_VISIBLE_DEVICES.
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    export CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
        | sort -t',' -k2 -rn \
        | head -1 \
        | cut -d',' -f1 \
        | tr -d ' ')
fi
echo "Using CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"

python "$SCRIPT" --samples P8 P21
