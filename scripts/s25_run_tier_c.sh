#!/bin/bash
set -euo pipefail

# Plan 11 tier C1: one arm, 1 seed (1234), fold 0. Every arm is film_all warm-started (5 epochs) from the standard
# seed-1234 heads model, then eval, cross-eval and FiLM diagnostics. Compared against the A4 film_all seeds and
# the rerun noise (~0.01 delta r, plan 11 tier A results).
#   ARM=cw15 / cw30          counts loss weight 15 / 30 (default 7.1)
#   ARM=dl1 / dl3 / dl10     difference loss, weight mu = 1 / 3 / 10 (adjacent pairs, peaks only)
#   ARM=dl30 / dl100         larger mu: at mu = 10 the delta term is still only ~0.5% of the loss
#   ARM=dl100s2 / dl100s3    mu = 100 replicates, seed 2 / 3 (warm-started from that seed's heads model; pair with A4)
#   ARM=dl300 / dl1000       mu = 100 still rising: find where per-timepoint r starts to pay
#   ARM=dl100os2 / dl100os3  mu = 100 (adopted) + top 25% differential training peaks drawn 2 / 3 times per epoch
# Run from project root. ARM (required), GPU (default 2). Log: logs/s25_<tag>.log.
ARM=${ARM:?set ARM, e.g. ARM=cw15}
SAMPLES=("P8" "P14" "P21")
declare -A ARM_ARGS=([cw15]="--counts-weight 15" [cw30]="--counts-weight 30"
                     [dl1]="--delta-loss 1" [dl3]="--delta-loss 3" [dl10]="--delta-loss 10"
                     [dl30]="--delta-loss 30" [dl100]="--delta-loss 100" [dl100s2]="--delta-loss 100 --seed 2" [dl100s3]="--delta-loss 100 --seed 3"
                     [dl300]="--delta-loss 300" [dl1000]="--delta-loss 1000"
                     [dl100os2]="--delta-loss 100 --oversample-diff 2" [dl100os3]="--delta-loss 100 --oversample-diff 3")
TRAIN_MEM_LIMIT_MB=26624
EVAL_MEM_LIMIT_MB=16384

source /home/qlyu/miniforge3/etc/profile.d/conda.sh
conda activate chrombpnet_mt
export CUDA_VISIBLE_DEVICES=${GPU:-2}
# Reserve the whole memory cap when the model is built (before data loading) instead of growing on demand:
# on this shared machine other jobs otherwise take the memory while data loads, and training then fails.
export TF_FORCE_GPU_ALLOW_GROWTH=false

[[ -v "ARM_ARGS[$ARM]" ]] || { echo "ERROR: unknown ARM '$ARM'; known: ${!ARM_ARGS[*]}"; exit 1; }
read -r -a EXTRA <<< "${ARM_ARGS[$ARM]}"
ARGS=(--samples "${SAMPLES[@]}" --conditioning film_all --warm-start "${EXTRA[@]}")
TAG=$(python -c "import sys, argparse; sys.path.insert(0, 'scripts'); \
from multitask_common import add_model_args, tag_from_args; \
print(tag_from_args(add_model_args(argparse.ArgumentParser()).parse_args(sys.argv[1:])))" "${ARGS[@]}" | tail -1)
echo "Using CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}; ${TAG} -> logs/s25_${TAG}.log"

{
    TF_GPU_MEMORY_LIMIT_MB=$TRAIN_MEM_LIMIT_MB python scripts/run_multitask_train.py "${ARGS[@]}"
    export TF_GPU_MEMORY_LIMIT_MB=$EVAL_MEM_LIMIT_MB
    python scripts/run_multitask_eval.py         "${ARGS[@]}"
    python scripts/run_multitask_cross_eval.py   "${ARGS[@]}"
    python scripts/run_multitask_film_inspect.py "${ARGS[@]}"
} > "logs/s25_${TAG}.log" 2>&1
echo "s25 ${ARM} done"
