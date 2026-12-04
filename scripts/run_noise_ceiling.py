"""Plan 11 A1: replicate noise ceiling for the cross-eval Δ metrics, and sign agreement by count level.

Counts Tn5 insertions per replicate in the same 1000-bp windows the cross-eval scores (test chromosomes),
then:
  1. checks the replicate counts reproduce the pooled bigwig counts the models are trained on;
  2. split-half Δ reliability: r between Δ log counts from replicate half A (P8a, P14a, P21a) and half B
     (P8b, P14b, P21b), corrected to full depth with Spearman-Brown; ceiling ≈ sqrt(full-depth reliability);
  3. Δ sign agreement by mean-count quintile, for the replicate halves and for every model in MODEL_EVALS.
Δ is defined exactly as in run_multitask_cross_eval.py: log1p counts, difference, median-centred over peaks.
"""
import os
import gzip
import json
from multiprocessing import Pool
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = "/data/qlyu/project/v1genereg"
DATA_DIR     = os.path.join(PROJECT_ROOT, "data/v1l23")
MODELS_DIR   = os.path.join(DATA_DIR, "chrombpnet_models")
FRAG_DIR     = os.path.join(DATA_DIR, "fragments")
SPLITS       = os.path.join(DATA_DIR, "splits/fold_0.json")

# Region set and pooled observed counts: any cross-eval TSV (all use the same regions, in the same order).
REF_TSV = os.path.join(MODELS_DIR, "multitask_P8_P14_P21/evaluation/cross_eval_counts.tsv.gz")

# Models whose sign agreement is stratified by count (cross-eval TSVs).
MODEL_EVALS = {
    "heads":            os.path.join(MODELS_DIR, "multitask_P8_P14_P21/evaluation"),
    "heads_+5ep":       os.path.join(MODELS_DIR, "multitask_P8_P14_P21_warm/evaluation"),
    "film_all_warm":    os.path.join(MODELS_DIR, "multitask_filmall_P8_P14_P21_warm/evaluation"),
    "film_all_32ep":    os.path.join(MODELS_DIR, "multitask_filmall_P8_P14_P21/evaluation"),
    "film_output_12ep": os.path.join(MODELS_DIR, "multitask_filmout_P8_P14_P21/evaluation_epoch12"),
}

OUT_DIR          = os.path.join(DATA_DIR, "noise_ceiling")
REP_COUNTS_TSV   = os.path.join(OUT_DIR, "replicate_counts.tsv.gz")
CHECK_TSV        = os.path.join(OUT_DIR, "pooled_check.tsv")
CEILING_TSV      = os.path.join(OUT_DIR, "delta_ceiling.tsv")
SIGN_TSV         = os.path.join(OUT_DIR, "sign_agreement_by_count.tsv")

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
SAMPLES   = ["P8", "P14", "P21"]
REPLICATES = {"P8": ["a", "b", "c"], "P14": ["a", "b"], "P21": ["a", "b"]}
HALVES    = {"A": "a", "B": "b"}          # replicate letter used for each sample in each half
OUTPUTLEN = 1000
DIFF_QUANTILES = {"diff_peaks_top25": 0.75, "diff_peaks_top10": 0.90}
N_COUNT_BINS = 5
CHUNK_ROWS = 5_000_000


def frag_file(sample, rep):
    return os.path.join(FRAG_DIR, f"atac_fragments_l23_{sample}{rep}.tsv.gz")


def count_windows(args):
    """Insertions (both fragment ends, as chrombpnet's reads_to_bigwig) in each window [center-500, center+500)."""
    path, regions_by_chr = args
    cuts = {c: [] for c in regions_by_chr}
    for chunk in pd.read_csv(path, sep='\t', header=None, usecols=[0, 1, 2], names=['chr', 'start', 'end'],
                             dtype={'chr': str, 'start': np.int64, 'end': np.int64}, chunksize=CHUNK_ROWS):
        chunk = chunk[chunk['chr'].isin(cuts)]
        for c, g in chunk.groupby('chr'):
            cuts[c].append(g['start'].to_numpy())
            cuts[c].append(g['end'].to_numpy() - 1)
    out = {}
    for c, centers in regions_by_chr.items():
        if not cuts[c]:
            raise ValueError(f"{path}: no fragments on {c}")
        x = np.sort(np.concatenate(cuts[c]))
        lo = centers - OUTPUTLEN // 2
        out[c] = np.searchsorted(x, lo + OUTPUTLEN, side='left') - np.searchsorted(x, lo, side='left')
    print(f"counted {os.path.basename(path)}", flush=True)
    return path, out


def centred_delta(logc_i, logc_j, peak_idx):
    d = logc_i - logc_j
    return d - np.median(d[peak_idx])


def region_sets(pooled_log, peak_idx):
    """Same definition as run_multitask_cross_eval.py: differential sets ranked on |Δ| of task pair (0, 1)."""
    abs_delta = np.abs(centred_delta(pooled_log[SAMPLES[0]], pooled_log[SAMPLES[1]], peak_idx))
    sets = {"peaks": peak_idx}
    for name, q in DIFF_QUANTILES.items():
        thresh = np.quantile(abs_delta[peak_idx], q)
        sets[name] = peak_idx[abs_delta[peak_idx] >= thresh]
    return sets


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    test_chroms = json.load(open(SPLITS))['test']
    ref = pd.read_csv(REF_TSV, sep='\t')
    if not set(ref['chr']) <= set(test_chroms):
        raise ValueError(f"{REF_TSV} has regions outside the test chromosomes {test_chroms}")
    peak_idx = np.flatnonzero(ref['is_peak'].to_numpy() == 1)
    pooled_log = {s: ref[f'true_{s}'].to_numpy() for s in SAMPLES}

    # 1. Replicate counts (cached)
    if os.path.exists(REP_COUNTS_TSV):
        reps = pd.read_csv(REP_COUNTS_TSV, sep='\t')
        print(f"Loaded {REP_COUNTS_TSV}")
    else:
        regions_by_chr = {c: g['start'].to_numpy() for c, g in ref.groupby('chr', sort=False)}
        jobs = [(frag_file(s, r), regions_by_chr) for s in SAMPLES for r in REPLICATES[s]]
        for path, _ in jobs:
            if not os.path.exists(path):
                raise FileNotFoundError(path)
        with Pool(len(jobs)) as pool:
            results = dict(pool.map(count_windows, jobs))
        reps = ref[['chr', 'start', 'is_peak']].copy()
        for s in SAMPLES:
            for r in REPLICATES[s]:
                per_chr = results[frag_file(s, r)]
                col = np.empty(len(ref), dtype=np.int64)
                for c, g in ref.groupby('chr', sort=False):
                    col[g.index.to_numpy()] = per_chr[c]
                reps[f'{s}{r}'] = col
        reps.to_csv(REP_COUNTS_TSV, sep='\t', index=False, compression='gzip')
        print(f"Wrote {REP_COUNTS_TSV}")

    # 2. Check: summed replicates reproduce the pooled bigwig counts
    check = []
    for s in SAMPLES:
        summed = np.log1p(reps[[f'{s}{r}' for r in REPLICATES[s]]].sum(axis=1).to_numpy())
        check.append({'sample': s, 'replicates': ''.join(REPLICATES[s]),
                      'pearsonr_vs_pooled': pearsonr(summed, pooled_log[s])[0],
                      'median_abs_diff_log': float(np.median(np.abs(summed - pooled_log[s])))})
    check = pd.DataFrame(check)
    check.to_csv(CHECK_TSV, sep='\t', index=False)
    print(check.to_string(index=False))
    if (check['pearsonr_vs_pooled'] < 0.99).any():
        raise RuntimeError("Replicate counts do not reproduce the pooled bigwig counts; check REPLICATES and the "
                           "window definition before trusting the ceiling")

    # 3. Split-half Δ reliability and ceiling
    sets = region_sets(pooled_log, peak_idx)
    half_log = {h: {s: np.log1p(reps[f'{s}{letter}'].to_numpy()) for s in SAMPLES} for h, letter in HALVES.items()}
    pairs = [(i, j) for i in range(len(SAMPLES)) for j in range(i + 1, len(SAMPLES))]
    rows = []
    half_delta = {}
    for (i, j) in pairs:
        si, sj = SAMPLES[i], SAMPLES[j]
        dA = centred_delta(half_log['A'][si], half_log['A'][sj], peak_idx)
        dB = centred_delta(half_log['B'][si], half_log['B'][sj], peak_idx)
        half_delta[(i, j)] = (dA, dB)
        for name, idx in sets.items():
            r_half = pearsonr(dA[idx], dB[idx])[0]
            r_full = 2 * r_half / (1 + r_half)
            rows.append({'pair': f'{si}-{sj}', 'region_set': name, 'n': len(idx),
                         'r_split_half': r_half, 'reliability_full': r_full,
                         'delta_r_ceiling': np.sqrt(max(r_full, 0.0)),
                         'sign_agreement_split_half': float(np.mean(np.sign(dA[idx]) == np.sign(dB[idx])))})
    ceiling = pd.DataFrame(rows)
    ceiling.to_csv(CEILING_TSV, sep='\t', index=False, float_format='%.4f')
    print("\nΔ ceiling (differential sets are selected on pooled |Δ|, which shares noise with both halves, so "
          "their ceiling is optimistic):")
    print(ceiling.to_string(index=False, float_format='%.3f'))

    # 4. Sign agreement by mean-count quintile (peaks), replicate halves and models
    rows = []
    for (i, j) in pairs:
        si, sj = SAMPLES[i], SAMPLES[j]
        mean_log = 0.5 * (pooled_log[si] + pooled_log[sj])
        edges = np.quantile(mean_log[peak_idx], np.linspace(0, 1, N_COUNT_BINS + 1))
        bins = np.clip(np.searchsorted(edges, mean_log[peak_idx], side='right') - 1, 0, N_COUNT_BINS - 1)
        dtrue = centred_delta(pooled_log[si], pooled_log[sj], peak_idx)
        dA, dB = half_delta[(i, j)]
        sources = {'replicate_halves': (dA, dB)}
        for model, eval_dir in MODEL_EVALS.items():
            tsv = pd.read_csv(os.path.join(eval_dir, 'cross_eval_counts.tsv.gz'), sep='\t')
            if not (tsv['chr'].equals(ref['chr']) and tsv['start'].equals(ref['start'])):
                raise ValueError(f"{eval_dir}: regions differ from {REF_TSV}")
            dpred = centred_delta(tsv[f'pred_{si}'].to_numpy(), tsv[f'pred_{sj}'].to_numpy(), peak_idx)
            sources[model] = (dtrue, dpred)
        for src, (d1, d2) in sources.items():
            for b in range(N_COUNT_BINS):
                idx = peak_idx[bins == b]
                rows.append({'pair': f'{si}-{sj}', 'source': src, 'count_bin': b + 1,
                             'mean_log1p_counts': float(mean_log[idx].mean()), 'n': len(idx),
                             'sign_agreement': float(np.mean(np.sign(d1[idx]) == np.sign(d2[idx]))),
                             'pearsonr': pearsonr(d1[idx], d2[idx])[0]})
    sign = pd.DataFrame(rows)
    sign.to_csv(SIGN_TSV, sep='\t', index=False, float_format='%.4f')
    print("\nΔ sign agreement by mean-count quintile (peaks); rows: source, columns: quintile (1 = lowest):")
    for pair, g in sign.groupby('pair', sort=False):
        print(f"\n{pair}")
        print(g.pivot(index='source', columns='count_bin', values='sign_agreement')
               .loc[list(sources)].to_string(float_format='%.3f'))
    print(f"\nWrote {CHECK_TSV}\n      {CEILING_TSV}\n      {SIGN_TSV}")


if __name__ == '__main__':
    main()
