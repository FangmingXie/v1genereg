#!/bin/bash
set -euo pipefail

# Plan 11 C2: difference-model baseline (counts-only trunk trained on adjacent log-count differences, peaks only),
# trained from scratch and scored like the multitask cross-eval. Compare with film_all warm dl100 (0.743 / 0.859).
# Run from project root. GPU (default 2), SEED (default 1234). Log: logs/s26_diffmodel_seed<SEED>.log.
SAMPLES=("P8" "P14" "P21")
SEED=${SEED:-1234}
MEM_LIMIT_MB=16384
LOG="logs/s26_diffmodel_seed${SEED}.log"

source /home/qlyu/miniforge3/etc/profile.d/conda.sh
conda activate chrombpnet_mt
export CUDA_VISIBLE_DEVICES=${GPU:-2}
export TF_FORCE_GPU_ALLOW_GROWTH=false   # reserve the cap up front (see s25)
export TF_GPU_MEMORY_LIMIT_MB=$MEM_LIMIT_MB

echo "Using CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}; seed ${SEED} -> ${LOG}"
python scripts/run_diff_model.py --samples "${SAMPLES[@]}" --seed "$SEED" > "$LOG" 2>&1
echo "s26 seed ${SEED} done"
