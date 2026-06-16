#!/bin/bash

source /home/qlyu/miniforge3/etc/profile.d/conda.sh
conda activate chrombpnet

PDIR="data/v1l23"
SAMPLE="P12"

GENOME="${PDIR}/ref/mm10.fa"
CHROM_SIZES="${PDIR}/ref/mm10.chrom.sizes"
PEAKS="${PDIR}/peaks/peaks_no_blacklist_10col.bed"
NONPEAKS="${PDIR}/peaks/output_negatives.bed"
SPLITS="${PDIR}/splits/fold_0.json"
BIAS="${PDIR}/bias_models/bias_model_l23/models/l23_bias.h5"
FRAGS="${PDIR}/fragments/atac_fragments_l23_${SAMPLE}_merged.tsv.gz"
OUTDIR="${PDIR}/chrombpnet_models/${SAMPLE}"

[ -f "$FRAGS" ]  || { echo "ERROR: missing $FRAGS"; exit 1; }
[ -d "$OUTDIR" ] && { echo "SKIP: $OUTDIR exists"; exit 0; }

echo "=== Training ${SAMPLE} ==="
chrombpnet pipeline \
    -ifrag $FRAGS \
    -d "ATAC" \
    -g $GENOME -c $CHROM_SIZES \
    -p $PEAKS -n $NONPEAKS \
    -fl $SPLITS \
    -b $BIAS \
    -o $OUTDIR
