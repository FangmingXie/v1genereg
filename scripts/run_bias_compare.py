"""Plan 11 A3: compare two bias models (trained on P21a and on P8 background) on the same test regions.

For a random subset of test-chromosome non-peaks and peaks: predicted log counts and profiles from each bias
model; reports r between the two models' log counts, median Jensen-Shannon distance between their profiles,
and each model's log-count r against observed counts of every sample (pooled bigwigs, non-peaks).
If the P21a model predicts P8 background as well as the P8 model does, one bias model for every age is fine.
"""
import os
import json
import numpy as np
import pandas as pd
import pyBigWig
import pyfaidx
from scipy.stats import pearsonr
from scipy.spatial.distance import jensenshannon

from multitask_common import register_custom_objects, MODELS_DIR, splits_file
from tensorflow.keras.models import load_model

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = "/data/qlyu/project/v1genereg"
DATA_DIR = os.path.join(PROJECT_ROOT, "data/v1l23")
GENOME   = os.path.join(DATA_DIR, "ref/mm10.fa")
PEAKS    = os.path.join(DATA_DIR, "peaks/peaks_no_blacklist_10col.bed")
NONPEAKS = os.path.join(DATA_DIR, "peaks/output_negatives.bed")
BIAS_MODELS = {
    "bias_P21a": os.path.join(DATA_DIR, "bias_models/bias_model_l23/models/l23_bias.h5"),
    "bias_P8":   os.path.join(DATA_DIR, "bias_models/bias_model_l23_P8/models/l23_P8_bias.h5"),
}
SAMPLES = ["P8", "P14", "P21"]
OUT_DIR = os.path.join(DATA_DIR, "bias_compare")
OUT_TSV = os.path.join(OUT_DIR, "bias_compare.tsv")

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
INPUTLEN, OUTPUTLEN = 2114, 1000
N_PER_SET = 5000
SEED = 1234
NARROWPEAK_SCHEMA = ["chr", "start", "end", "1", "2", "3", "4", "5", "6", "summit"]
ONEHOT = {'A': 0, 'C': 1, 'G': 2, 'T': 3}


def one_hot(seqs):
    x = np.zeros((len(seqs), INPUTLEN, 4), dtype=np.float32)
    for i, s in enumerate(seqs):
        for j, b in enumerate(s.upper()):
            k = ONEHOT.get(b)
            if k is not None:
                x[i, j, k] = 1.0
    return x


def sample_regions(bed, test_chroms, rng):
    df = pd.read_csv(bed, sep='\t', header=None, names=NARROWPEAK_SCHEMA)
    df = df[df['chr'].isin(test_chroms)]
    df = df.iloc[rng.choice(len(df), size=min(N_PER_SET, len(df)), replace=False)]
    return df['chr'].to_numpy(), (df['start'] + df['summit']).to_numpy()


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)
    test_chroms = json.load(open(splits_file(0)))['test']
    genome = pyfaidx.Fasta(GENOME)
    register_custom_objects()
    models = {k: load_model(v, compile=False) for k, v in BIAS_MODELS.items()}
    bws = {s: pyBigWig.open(os.path.join(MODELS_DIR, s, "auxiliary/data_unstranded.bw")) for s in SAMPLES}

    rows = []
    for set_name, bed in [("nonpeaks", NONPEAKS), ("peaks", PEAKS)]:
        chroms, centers = sample_regions(bed, test_chroms, rng)
        X = one_hot([str(genome[c][m - INPUTLEN // 2: m + INPUTLEN // 2]) for c, m in zip(chroms, centers)])
        pred = {k: m.predict(X, batch_size=128, verbose=0) for k, m in models.items()}
        logc = {k: p[1][:, 0] for k, p in pred.items()}
        prof = {k: softmax(p[0]) for k, p in pred.items()}
        obs = {s: np.log1p([np.nansum(bws[s].values(c, m - OUTPUTLEN // 2, m + OUTPUTLEN // 2))
                            for c, m in zip(chroms, centers)]) for s in SAMPLES}
        a, b = BIAS_MODELS
        jsd = np.array([jensenshannon(p, q) for p, q in zip(prof[a], prof[b])])
        row = {'region_set': set_name, 'n': len(centers),
               f'r_logcounts_{a}_vs_{b}': pearsonr(logc[a], logc[b])[0],
               f'median_JSD_profile_{a}_vs_{b}': float(np.median(jsd))}
        for k in BIAS_MODELS:
            for s in SAMPLES:
                row[f'r_{k}_vs_obs_{s}'] = pearsonr(logc[k], obs[s])[0]
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT_TSV, sep='\t', index=False, float_format='%.4f')
    print(df.T.to_string(header=False, float_format=lambda v: f'{v:.3f}'))
    print(f"\nWrote {OUT_TSV}")


if __name__ == '__main__':
    main()
