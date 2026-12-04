#!/bin/bash
set -euo pipefail

# Plan 11 A3: train a bias model on P8 background, to compare with the P21a bias model (bias_model_l23) that
# every model in plans 05-10 uses. Same settings as bias_model_l23 (archive/test01/u04.run_bias_l23.sh) except
# the fragments. Uses the original ChromBPNet env (as bias_model_l23 and the single-task models), not the
# multitask fork, whose data generators were changed for multiple tasks.
# Run from project root. GPU: $GPU (default 0).
PDIR="data/v1l23"
FRAGS="${PDIR}/fragments/atac_fragments_l23_P8_merged.tsv.gz"
GENOME="${PDIR}/ref/mm10.fa"
CHROM_SIZES="${PDIR}/ref/mm10.chrom.sizes"
PEAKS="${PDIR}/peaks/peaks_no_blacklist_10col.bed"
NONPEAKS="${PDIR}/peaks/output_negatives.bed"
SPLITS="${PDIR}/splits/fold_0.json"
OUTDIR="${PDIR}/bias_models/bias_model_l23_P8"
PREFIX="l23_P8"
BIAS_THRESHOLD_FACTOR=0.5

source /home/qlyu/miniforge3/etc/profile.d/conda.sh
conda activate chrombpnet
export CUDA_VISIBLE_DEVICES=${GPU:-0}
export TF_FORCE_GPU_ALLOW_GROWTH=true
echo "Using CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"

for f in "$FRAGS" "$GENOME" "$CHROM_SIZES" "$PEAKS" "$NONPEAKS" "$SPLITS"; do
    [[ -f "$f" ]] || { echo "ERROR: missing $f"; exit 1; }
done
[[ -e "$OUTDIR" ]] && { echo "ERROR: $OUTDIR exists; not overwriting"; exit 1; }

chrombpnet bias pipeline \
    -ifrag "$FRAGS" \
    -d "ATAC" \
    -g "$GENOME" \
    -c "$CHROM_SIZES" \
    -p "$PEAKS" \
    -n "$NONPEAKS" \
    -fl "$SPLITS" \
    -b "$BIAS_THRESHOLD_FACTOR" \
    -o "$OUTDIR" \
    -fp "$PREFIX"
echo "s22 done"
