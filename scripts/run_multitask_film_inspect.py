"""Diagnostics for a FiLM-conditioned multitask model (plan 10).

1. Condition embeddings: cosine-distance matrix between trained conditions.
2. FiLM modulation per layer: how far each condition's scale/offset is from identity, and how much
   they differ across conditions, i.e. which layers actually carry the conditioning.
3. Interpolation: predict log-counts at held-out timepoints (P10, P12, P17) from embeddings
   interpolated between the trained neighbours, compared with the observed bigwigs and with
   output-space interpolation / nearest trained condition.
"""
import argparse
import os
import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
import tensorflow as tf

from multitask_common import (splits_file, tag_from_args, add_model_args, register_custom_objects,
                              load_multitask_model, PROJECT_ROOT, MODELS_DIR)
from tensorflow.keras.models import load_model
from chrombpnet.training.models.chrombpnet_with_bias_model import build_single_task_nobias
from chrombpnet.training.data_generators.batchgen_generator import ChromBPNetBatchGenerator

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PEAKS  = os.path.join(PROJECT_ROOT, "data/v1l23/peaks/peaks_no_blacklist_10col.bed")
GENOME = os.path.join(PROJECT_ROOT, "data/v1l23/ref/mm10.fa")

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
BATCH_SIZE = 64
INPUTLEN   = 2114
OUTPUTLEN  = 1000
HELD_OUT   = ['P10', 'P12', 'P17']   # interpolated between the nearest trained timepoints

NARROWPEAK_SCHEMA = ["chr", "start", "end", "1", "2", "3", "4", "5", "6", "summit"]


def parse_args():
    p = add_model_args(argparse.ArgumentParser())
    p.add_argument('--held-out', nargs='*', default=HELD_OUT,
                   help='timepoints to predict by interpolation (empty to skip)')
    args = p.parse_args()
    if args.conditioning == 'heads':
        raise ValueError("film_inspect needs a FiLM model: --conditioning film_all or film_output")
    return args


def age(sample):
    if not sample.startswith('P'):
        raise ValueError(f"Cannot parse age from sample name {sample!r} (expected 'P<days>')")
    return float(sample[1:])


# ---------------------------------------------------------------------------
# 1 + 2. Embeddings and FiLM modulation
# ---------------------------------------------------------------------------

def embedding_distances(emb, samples):
    unit = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    return pd.DataFrame(1.0 - unit @ unit.T, index=samples, columns=samples)


def film_modulation(inner, emb, samples):
    rows = []
    film_layers = [l for l in inner.layers if type(l).__name__ == 'FiLM']
    if not film_layers:
        raise ValueError("No FiLM layers found in model_wo_bias")
    for layer in film_layers:
        scale, offset = (t.numpy() for t in layer.scale_offset(tf.constant(emb)))  # [T, C]
        for t, s in enumerate(samples):
            rows.append({'layer': layer.name, 'condition': s,
                         'mean_abs_scale_minus_1': np.abs(scale[t] - 1).mean(),
                         'mean_abs_offset': np.abs(offset[t]).mean()})
        rows.append({'layer': layer.name, 'condition': 'across_conditions_sd',
                     'mean_abs_scale_minus_1': scale.std(axis=0).mean(),
                     'mean_abs_offset': offset.std(axis=0).mean()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3. Interpolation
# ---------------------------------------------------------------------------

def test_peak_generator(bw_files, splits_json):
    splits = json.load(open(splits_json))
    peaks = pd.read_csv(PEAKS, header=None, sep='\t', names=NARROWPEAK_SCHEMA)
    peaks = peaks[peaks['chr'].isin(splits['test'])]
    return ChromBPNetBatchGenerator(
        peak_regions=peaks, nonpeak_regions=None, genome_fasta=GENOME, batch_size=BATCH_SIZE,
        inputlen=INPUTLEN, outputlen=OUTPUTLEN, max_jitter=0, negative_sampling_ratio=1.0,
        cts_bw_files=bw_files, add_revcomp=False, return_coords=False, shuffle_at_epoch_start=False)


def predict_counts(nobias, bias, emb_layer, table, conditions, gen):
    """Predicted total log-counts (no-bias logsumexp bias) at every test peak, for each condition vector.
    The single-condition model reads row 0 of its embedding table, so each vector is written there."""
    seqs = [gen[i][0] for i in range(len(gen))]
    bias_counts = np.concatenate([bias.predict_on_batch(x)[1][:, 0] for x in seqs])
    preds = {}
    for name, c in conditions.items():
        t = table.copy()
        t[0] = c
        emb_layer.set_weights([t])
        nb = np.concatenate([nobias.predict_on_batch(x)[1] for x in seqs])
        preds[name] = np.logaddexp(nb, bias_counts)
    emb_layer.set_weights([table])
    return preds


def observed_counts(gen, n):
    obs = [[] for _ in range(n)]
    for i in range(len(gen)):
        targets = gen[i][1]
        for j in range(n):
            obs[j].append(targets[f'counts_task_{j}'][:, 0])
    return [np.concatenate(o) for o in obs]


def interpolation(model_params, nobias_h5, emb, samples, held_out, splits_json):
    ages = np.array([age(s) for s in samples])
    if np.any(np.diff(ages) <= 0):
        raise ValueError(f"--samples must be in increasing age order, got {samples}")

    targets = []
    for s in held_out:
        a = age(s)
        if s in samples or not (ages[0] < a < ages[-1]):
            raise ValueError(f"Held-out {s} must lie strictly between trained timepoints {samples}")
        r = int(np.searchsorted(ages, a))
        targets.append((s, r - 1, r, (a - ages[r - 1]) / (ages[r] - ages[r - 1])))

    nobias = build_single_task_nobias(model_params, len(samples), 0, nobias_h5)
    emb_layer = nobias.get_layer('wo_bias_condition_embedding')
    register_custom_objects()
    bias = load_model(model_params['bias_model_path'], compile=False)

    conditions = {s: emb[t] for t, s in enumerate(samples)}
    for s, l, r, alpha in targets:
        conditions[f'interp_{s}'] = (1 - alpha) * emb[l] + alpha * emb[r]

    obs_samples = samples + [t[0] for t in targets]
    gen = test_peak_generator([os.path.join(MODELS_DIR, s, "auxiliary/data_unstranded.bw") for s in obs_samples],
                              splits_json)
    obs = dict(zip(obs_samples, observed_counts(gen, len(obs_samples))))
    pred = predict_counts(nobias, bias, emb_layer, emb, conditions, gen)

    rows = []
    for s, l, r, alpha in targets:
        left, right = samples[l], samples[r]
        nearest = left if alpha <= 0.5 else right
        methods = {
            'embedding_interp': pred[f'interp_{s}'],
            'output_interp':    (1 - alpha) * pred[left] + alpha * pred[right],
            f'nearest_{nearest}': pred[nearest],
        }
        d_obs = obs[s] - obs[left]   # change since the earlier trained timepoint
        for m, p in methods.items():
            d_pred = p - pred[left]
            rows.append({
                'held_out': s, 'left': left, 'right': right, 'alpha': alpha, 'method': m,
                'pearsonr': pearsonr(obs[s], p)[0],
                'mse': np.mean((obs[s] - p) ** 2),
                'delta_pearsonr': pearsonr(d_obs, d_pred)[0] if np.std(d_pred) > 0 else np.nan,
                'delta_mse': np.mean((d_obs - d_pred) ** 2),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    SPLITS = splits_file(args.fold)
    MODEL_TAG   = tag_from_args(args)
    OUTDIR      = os.path.join(MODELS_DIR, MODEL_TAG)
    MODEL_H5    = os.path.join(OUTDIR, "models/multitask_chrombpnet.h5")
    NOBIAS_H5   = os.path.join(OUTDIR, "models/multitask_chrombpnet_nobias.h5")
    PARAMS_JSON = os.path.join(OUTDIR, "models/model_params.json")
    INSPECT_DIR = os.path.join(OUTDIR, "evaluation/film_inspect")
    DIST_TSV    = os.path.join(INSPECT_DIR, "embedding_cosine_distance.tsv")
    FILM_TSV    = os.path.join(INSPECT_DIR, "film_modulation.tsv")
    INTERP_TSV  = os.path.join(INSPECT_DIR, "interpolation_metrics.tsv")

    for p in [MODEL_H5, NOBIAS_H5, PARAMS_JSON]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing required input: {p}")
    model_params = json.load(open(PARAMS_JSON))
    if model_params['conditioning'] != args.conditioning or model_params['samples'] != args.samples:
        raise ValueError(f"{PARAMS_JSON} does not match --conditioning/--samples: {model_params}")
    os.makedirs(INSPECT_DIR, exist_ok=True)

    inner = load_multitask_model(MODEL_H5).get_layer('model_wo_bias')
    emb = inner.get_layer('wo_bias_condition_embedding').get_weights()[0]

    dist = embedding_distances(emb, args.samples)
    dist.to_csv(DIST_TSV, sep='\t')
    print("Embedding cosine distance:\n", dist.round(3), "\n")

    film = film_modulation(inner, emb, args.samples)
    film.to_csv(FILM_TSV, sep='\t', index=False)
    print("FiLM modulation (mean over channels):\n", film.round(4).to_string(index=False), "\n")

    if args.held_out:
        interp = interpolation(model_params, NOBIAS_H5, emb, args.samples, args.held_out, SPLITS)
        interp.to_csv(INTERP_TSV, sep='\t', index=False)
        print("Interpolation on test peaks:\n", interp.round(4).to_string(index=False))

    print(f"\nWrote {INSPECT_DIR}")


if __name__ == '__main__':
    main()
