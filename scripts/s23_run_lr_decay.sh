#!/bin/bash
set -euo pipefail

# Plan 11 tier B: learning-rate decay (ReduceLROnPlateau, factor 0.5, patience 2) on one arm, seed 1234, fold 0:
#   ARM=heads    per-task heads from scratch (plan 05 settings + --lr-decay)
#   ARM=film_all film_all warm-started (5 epochs) from the standard seed-1234 heads model, + --lr-decay
# then eval and cross-eval (+ FiLM diagnostics). Compared against the 3-seed results of s21.
# Run from project root. ARM (required), GPU (default 1). Log: logs/s23_<tag>.log.
ARM=${ARM:?set ARM=heads or ARM=film_all}
SAMPLES=("P8" "P14" "P21")
declare -A ARM_ARGS=([heads]="" [film_all]="--conditioning film_all --warm-start")
declare -A TRAIN_MEM_LIMIT_MB=([heads]=12288 [film_all]=26624)
EVAL_MEM_LIMIT_MB=16384

source /home/qlyu/miniforge3/etc/profile.d/conda.sh
conda activate chrombpnet_mt
export CUDA_VISIBLE_DEVICES=${GPU:-1}
export TF_FORCE_GPU_ALLOW_GROWTH=true

[[ -v "ARM_ARGS[$ARM]" ]] || { echo "ERROR: ARM must be heads or film_all, got '$ARM'"; exit 1; }
read -r -a EXTRA <<< "${ARM_ARGS[$ARM]}"
ARGS=(--samples "${SAMPLES[@]}" --lr-decay "${EXTRA[@]}")
TAG=$(python -c "import sys, argparse; sys.path.insert(0, 'scripts'); \
from multitask_common import add_model_args, tag_from_args; \
print(tag_from_args(add_model_args(argparse.ArgumentParser()).parse_args(sys.argv[1:])))" "${ARGS[@]}" | tail -1)
echo "Using CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}; ${TAG} -> logs/s23_${TAG}.log"

{
    TF_GPU_MEMORY_LIMIT_MB=${TRAIN_MEM_LIMIT_MB[$ARM]} python scripts/run_multitask_train.py "${ARGS[@]}"
    export TF_GPU_MEMORY_LIMIT_MB=$EVAL_MEM_LIMIT_MB
    python scripts/run_multitask_eval.py       "${ARGS[@]}"
    python scripts/run_multitask_cross_eval.py "${ARGS[@]}"
    if [[ "$ARM" == film_all ]]; then
        python scripts/run_multitask_film_inspect.py "${ARGS[@]}"
    fi
} > "logs/s23_${TAG}.log" 2>&1
echo "s23 ${ARM} done"
