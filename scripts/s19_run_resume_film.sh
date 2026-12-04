#!/bin/bash
set -euo pipefail

# Plan 10: continue a from-scratch FiLM run from s16 (stopped at the 12-epoch cap) for up to 20 more
# epochs (patience 5, as in the heads baseline), then re-evaluate.
# The previous evaluation is kept as evaluation_epoch<N>/.
# Run from project root. MODE: film_all | film_output (default film_all). GPU: $GPU (default 3).
MODE=${MODE:-film_all}
SAMPLES=("P8" "P14" "P21")
ARGS=(--samples "${SAMPLES[@]}" --conditioning "$MODE")
EXTRA_EPOCHS=20
EARLY_STOP=5
# Peak use measured in smoke runs: film_all 22.4 GB, film_output 17.1 GB; caps add headroom.
declare -A TRAIN_MEM_LIMIT_MB=([film_all]=26624 [film_output]=20480)
EVAL_MEM_LIMIT_MB=16384

source /home/qlyu/miniforge3/etc/profile.d/conda.sh
conda activate chrombpnet_mt
export CUDA_VISIBLE_DEVICES=${GPU:-3}
export TF_FORCE_GPU_ALLOW_GROWTH=true

[[ -n "${TRAIN_MEM_LIMIT_MB[$MODE]:-}" ]] || { echo "ERROR: MODE must be film_all or film_output, got '$MODE'"; exit 1; }
TAG=$(python -c "import sys; sys.path.insert(0, 'scripts'); from multitask_common import make_model_tag; \
print(make_model_tag(sys.argv[1:-1], sys.argv[-1]))" "${SAMPLES[@]}" "$MODE" | tail -1)
RUN_DIR="data/v1l23/chrombpnet_models/${TAG}"
PREV_EPOCHS=$(( $(wc -l < "${RUN_DIR}/models/multitask_chrombpnet.log") - 1 ))
PREV_EVAL="${RUN_DIR}/evaluation_epoch${PREV_EPOCHS}"
echo "Using CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}; resuming ${TAG} after epoch ${PREV_EPOCHS}"

if [[ -e "$PREV_EVAL" ]]; then
    echo "ERROR: $PREV_EVAL already exists; not overwriting"; exit 1
fi
mv "${RUN_DIR}/evaluation" "$PREV_EVAL"

TF_GPU_MEMORY_LIMIT_MB=${TRAIN_MEM_LIMIT_MB[$MODE]} \
    python scripts/run_multitask_train.py "${ARGS[@]}" --resume --epochs "$EXTRA_EPOCHS" --early-stop "$EARLY_STOP"
export TF_GPU_MEMORY_LIMIT_MB=$EVAL_MEM_LIMIT_MB
python scripts/run_multitask_eval.py         "${ARGS[@]}"
python scripts/run_multitask_cross_eval.py   "${ARGS[@]}"
python scripts/run_multitask_film_inspect.py "${ARGS[@]}"
echo "s19 done"
