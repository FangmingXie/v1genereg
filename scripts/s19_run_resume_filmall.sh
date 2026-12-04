#!/bin/bash
set -euo pipefail

# Plan 10: continue the from-scratch film_all run (s16, stopped at the 12-epoch cap while still improving)
# for up to 20 more epochs (patience 5, as in the heads baseline), then re-evaluate.
# The epoch-12 evaluation is kept as evaluation_epoch12/.
# Run from project root. GPU: $GPU (default 3).
SAMPLES=("P8" "P14" "P21")
ARGS=(--samples "${SAMPLES[@]}" --conditioning film_all)
EXTRA_EPOCHS=20
EARLY_STOP=5
TRAIN_MEM_LIMIT_MB=26624
EVAL_MEM_LIMIT_MB=16384
RUN_DIR="data/v1l23/chrombpnet_models/multitask_filmall_P8_P14_P21"
PREV_EPOCHS=$(( $(wc -l < "${RUN_DIR}/models/multitask_chrombpnet.log") - 1 ))
PREV_EVAL="${RUN_DIR}/evaluation_epoch${PREV_EPOCHS}"

source /home/qlyu/miniforge3/etc/profile.d/conda.sh
conda activate chrombpnet_mt
export CUDA_VISIBLE_DEVICES=${GPU:-3}
export TF_FORCE_GPU_ALLOW_GROWTH=true
echo "Using CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}; resuming after epoch ${PREV_EPOCHS}"

if [[ -e "$PREV_EVAL" ]]; then
    echo "ERROR: $PREV_EVAL already exists; not overwriting"; exit 1
fi
mv "${RUN_DIR}/evaluation" "$PREV_EVAL"

TF_GPU_MEMORY_LIMIT_MB=$TRAIN_MEM_LIMIT_MB \
    python scripts/run_multitask_train.py "${ARGS[@]}" --resume --epochs "$EXTRA_EPOCHS" --early-stop "$EARLY_STOP"
export TF_GPU_MEMORY_LIMIT_MB=$EVAL_MEM_LIMIT_MB
python scripts/run_multitask_eval.py         "${ARGS[@]}"
python scripts/run_multitask_cross_eval.py   "${ARGS[@]}"
python scripts/run_multitask_film_inspect.py "${ARGS[@]}"
echo "s19 done"
