#!/bin/bash
set -euo pipefail

# Run from project root (same convention as s12).
SAMPLES=("P8" "P14" "P21")
TEMPORAL_LAM=0.1

# IMPORTANT: SAMPLES must be in chronological order — adjacency is derived by index.
STEPS=(
    run_multitask_train
    run_multitask_eval
    # run_multitask_interpret
    # run_multitask_make_html
)

source /home/qlyu/miniforge3/etc/profile.d/conda.sh
conda activate chrombpnet_mt

# Pre-flight: verify all scripts accept --lambda before starting training.
for STEP in "${STEPS[@]}"; do
    SCRIPT="scripts/${STEP}.py"
    [[ -f "$SCRIPT" ]] || { echo "ERROR: $SCRIPT not found"; exit 1; }
    python "$SCRIPT" --help 2>&1 | grep -q -- '--lambda' \
        || { echo "ERROR: $SCRIPT does not accept --lambda; update parse_args() first"; exit 1; }
done

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    export CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
        | sort -t',' -k2 -rn | head -1 | cut -d',' -f1 | tr -d ' ')
fi
echo "Using CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"

for STEP in "${STEPS[@]}"; do
    SCRIPT="scripts/${STEP}.py"
    echo "=== ${STEP} ==="
    # All steps receive --lambda so each reconstructs the correct MODEL_TAG (incl. _lam suffix)
    python "$SCRIPT" --samples "${SAMPLES[@]}" --lambda "${TEMPORAL_LAM}"
done
