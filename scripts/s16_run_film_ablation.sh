#!/bin/bash
set -euo pipefail

# Plan 10: from-scratch FiLM ablation on P8/P14/P21 (seed 1234).
#   film_all then film_output, one after the other on one GPU, capped at 12 epochs (patience 3):
#   train + eval + cross-eval + FiLM diagnostics. Per-arm logs: logs/s16_<mode>.log.
#   Each arm has a hard GPU memory cap so other jobs can share the card.
#   Then cross-eval for the existing per-task-heads λ models (s14) that lack it, so every arm is
#   scored on the same differential-peak metrics.
# Run from project root. GPU: $GPU (default 2).
SAMPLES=("P8" "P14" "P21")
FILM_MODES=("film_all" "film_output")
# Peak use measured in smoke runs: film_all 22.4 GB, film_output 17.1 GB; caps add headroom.
declare -A MEM_LIMIT_MB=([film_all]=26624 [film_output]=20480)
EVAL_MEM_LIMIT_MB=16384
EPOCHS=12
EARLY_STOP=3
LAMBDAS=(0.0 0.01 0.1 1.0 10.0 100.0)
MODELS_DIR="data/v1l23/chrombpnet_models"

source /home/qlyu/miniforge3/etc/profile.d/conda.sh
conda activate chrombpnet_mt
export CUDA_VISIBLE_DEVICES=${GPU:-2}
echo "Using CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"

for MODE in "${FILM_MODES[@]}"; do
    echo "========== ${MODE} (cap ${MEM_LIMIT_MB[$MODE]} MB) -> logs/s16_${MODE}.log =========="
    ARGS=(--samples "${SAMPLES[@]}" --conditioning "$MODE")
    {
        TF_GPU_MEMORY_LIMIT_MB=${MEM_LIMIT_MB[$MODE]} \
            python scripts/run_multitask_train.py    "${ARGS[@]}" --epochs "$EPOCHS" --early-stop "$EARLY_STOP"
        export TF_GPU_MEMORY_LIMIT_MB=$EVAL_MEM_LIMIT_MB
        python scripts/run_multitask_eval.py         "${ARGS[@]}"
        python scripts/run_multitask_cross_eval.py   "${ARGS[@]}"
        python scripts/run_multitask_film_inspect.py "${ARGS[@]}"
        unset TF_GPU_MEMORY_LIMIT_MB
    } > "logs/s16_${MODE}.log" 2>&1
done

export TF_GPU_MEMORY_LIMIT_MB=$EVAL_MEM_LIMIT_MB
for LAM in "${LAMBDAS[@]}"; do
    TAG=$(python -c "import sys; sys.path.insert(0, 'scripts'); from multitask_common import make_model_tag; \
print(make_model_tag(sys.argv[1:-1], 'heads', float(sys.argv[-1])))" "${SAMPLES[@]}" "$LAM" | tail -1)
    if [[ -f "${MODELS_DIR}/${TAG}/evaluation/cross_eval_metrics.json" ]]; then
        echo "========== heads λ=${LAM}: cross-eval exists, skipping =========="
        continue
    fi
    echo "========== heads λ=${LAM}: cross-eval =========="
    python scripts/run_multitask_cross_eval.py --samples "${SAMPLES[@]}" --lambda "$LAM"
done
echo "s16 done"
