#!/bin/bash
set -euo pipefail

# Plan 10 warm-start test: fine-tune film_all from the trained λ=0 heads model (≤5 epochs),
# then evaluate it and the λ=0 baseline with the same cross-eval metrics.
# Run from project root.
SAMPLES=("P8" "P14" "P21")
MODELS_DIR="data/v1l23/chrombpnet_models"
BASELINE_CROSS="${MODELS_DIR}/multitask_$(IFS=_; echo "${SAMPLES[*]}")/evaluation/cross_eval_metrics.json"

source /home/qlyu/miniforge3/etc/profile.d/conda.sh
conda activate chrombpnet_mt

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    export CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
        | sort -t',' -k2 -rn | head -1 | cut -d',' -f1 | tr -d ' ')
fi
echo "Using CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"

ARGS=(--samples "${SAMPLES[@]}" --conditioning film_all --warm-start)
python scripts/run_multitask_train.py        "${ARGS[@]}"
python scripts/run_multitask_eval.py         "${ARGS[@]}"
python scripts/run_multitask_cross_eval.py   "${ARGS[@]}"
python scripts/run_multitask_film_inspect.py "${ARGS[@]}"

if [[ -f "$BASELINE_CROSS" ]]; then
    echo "Baseline cross-eval exists: $BASELINE_CROSS"
else
    python scripts/run_multitask_cross_eval.py --samples "${SAMPLES[@]}"
fi
