#!/bin/bash
set -euo pipefail

# Plan 10: FiLM-conditioned multitask ablation on P8/P14/P21 (seed 1234).
#   New arms (train + eval + cross-eval + FiLM diagnostics): film_output, film_all.
#   Existing per-task-heads arms (s14 λ ablation): cross-eval only, so all arms share the
#   same differential-peak metrics; pick the best λ from these.
# Run from project root.
SAMPLES=("P8" "P14" "P21")
FILM_MODES=("film_output" "film_all")
LAMBDAS=(0.0 0.01 0.1 1.0 10.0 100.0)
MODELS_DIR="data/v1l23/chrombpnet_models"

source /home/qlyu/miniforge3/etc/profile.d/conda.sh
conda activate chrombpnet_mt

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    export CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
        | sort -t',' -k2 -rn | head -1 | cut -d',' -f1 | tr -d ' ')
fi
echo "Using CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"

for MODE in "${FILM_MODES[@]}"; do
    echo "========== ${MODE} =========="
    ARGS=(--samples "${SAMPLES[@]}" --conditioning "$MODE")
    python scripts/run_multitask_train.py        "${ARGS[@]}"
    python scripts/run_multitask_eval.py         "${ARGS[@]}"
    python scripts/run_multitask_cross_eval.py   "${ARGS[@]}"
    python scripts/run_multitask_film_inspect.py "${ARGS[@]}"
done

for LAM in "${LAMBDAS[@]}"; do
    TAG=$(python -c "import sys; sys.path.insert(0, 'scripts'); from multitask_common import make_model_tag; \
print(make_model_tag(sys.argv[1:-1], 'heads', float(sys.argv[-1])))" "${SAMPLES[@]}" "$LAM")
    if [[ -f "${MODELS_DIR}/${TAG}/evaluation/cross_eval_metrics.json" ]]; then
        echo "========== heads λ=${LAM}: cross-eval exists, skipping =========="
        continue
    fi
    echo "========== heads λ=${LAM}: cross-eval =========="
    python scripts/run_multitask_cross_eval.py --samples "${SAMPLES[@]}" --lambda "$LAM"
done
