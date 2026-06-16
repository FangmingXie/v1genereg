#!/bin/bash

source /home/qlyu/miniforge3/etc/profile.d/conda.sh
conda activate chrombpnet

FRAGDIR="data/v1l23/fragments"

# P12: merge 3 replicates
OUT_P12="${FRAGDIR}/atac_fragments_l23_P12_merged.tsv.gz"
if [ -f "$OUT_P12" ]; then
    echo "EXISTS: $OUT_P12"
else
    zcat "${FRAGDIR}/atac_fragments_l23_P12a.tsv.gz" \
         "${FRAGDIR}/atac_fragments_l23_P12b.tsv.gz" \
         "${FRAGDIR}/atac_fragments_l23_P12c.tsv.gz" \
      | sort -k1,1 -k2,2n | bgzip > "$OUT_P12"
    tabix -p bed "$OUT_P12"
    echo "DONE: $OUT_P12"
fi
