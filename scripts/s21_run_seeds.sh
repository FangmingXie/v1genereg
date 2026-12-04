#!/bin/bash
set -euo pipefail

# Plan 11 A4: confirm the FiLM gain over seeds and chromosome splits. For one seed and fold: train per-task
# heads (plan 05 settings), then warm-start film_all from it (5 epochs, as plan 10), each followed by eval and
# cross-eval (+ FiLM diagnostics). Seed 1234, fold 0 are the plan 05/10 models.
# Fold 1 (data/v1l23/splits/fold_1.json, written from fold 0's chromosome list): test chr2, chr7, chr11;
# valid chr10, chr18; train the rest. Fold 1 reuses the fold-0 bias model, whose training chromosomes include fold 1's test chromosomes (the bias
# model is frozen and trained on background only).
# Run from project root. SEED (required), FOLD (default 0), GPU (default 0). Log per model: logs/s21_<tag>.log.
SEED=${SEED:?set SEED, e.g. SEED=2}
FOLD=${FOLD:-0}
SAMPLES=("P8" "P14" "P21")
# Peak use measured in smoke runs: heads 7.4 GB, film_all 22.4 GB; caps add headroom.
HEADS_MEM_LIMIT_MB=12288
FILM_MEM_LIMIT_MB=26624
EVAL_MEM_LIMIT_MB=16384

source /home/qlyu/miniforge3/etc/profile.d/conda.sh
conda activate chrombpnet_mt
export CUDA_VISIBLE_DEVICES=${GPU:-0}
export TF_FORCE_GPU_ALLOW_GROWTH=true
echo "Using CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}; seed ${SEED}; fold ${FOLD}"

run_model () {  # $1 = memory cap for training, rest = model args
    local MEM=$1; shift
    local ARGS=(--samples "${SAMPLES[@]}" --seed "$SEED" --fold "$FOLD" "$@")
    local TAG
    TAG=$(python -c "import sys, argparse; sys.path.insert(0, 'scripts'); \
from multitask_common import add_model_args, tag_from_args; \
print(tag_from_args(add_model_args(argparse.ArgumentParser()).parse_args(sys.argv[1:])))" "${ARGS[@]}" | tail -1)
    echo "========== ${TAG} -> logs/s21_${TAG}.log =========="
    {
        TF_GPU_MEMORY_LIMIT_MB=$MEM python scripts/run_multitask_train.py "${ARGS[@]}"
        export TF_GPU_MEMORY_LIMIT_MB=$EVAL_MEM_LIMIT_MB
        python scripts/run_multitask_eval.py       "${ARGS[@]}"
        python scripts/run_multitask_cross_eval.py "${ARGS[@]}"
        if [[ " $* " == *" --conditioning film_all "* ]]; then
            python scripts/run_multitask_film_inspect.py "${ARGS[@]}"
        fi
        unset TF_GPU_MEMORY_LIMIT_MB
    } > "logs/s21_${TAG}.log" 2>&1
}

run_model "$HEADS_MEM_LIMIT_MB"
run_model "$FILM_MEM_LIMIT_MB" --conditioning film_all --warm-start
echo "s21 seed ${SEED} fold ${FOLD} done"
