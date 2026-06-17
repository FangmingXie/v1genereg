import argparse
import os
import sys
import json
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import get_custom_objects

sys.path.insert(0, '/data/qlyu/code/chrombpnet_multitask')

from chrombpnet.training.utils.losses import multinomial_nll
from chrombpnet.training.data_generators.batchgen_generator import ChromBPNetBatchGenerator
import chrombpnet.training.metrics as metrics

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = "/data/qlyu/project/v1genereg"

PEAKS    = os.path.join(PROJECT_ROOT, "data/v1l23/peaks/peaks_no_blacklist_10col.bed")
NONPEAKS = os.path.join(PROJECT_ROOT, "data/v1l23/peaks/output_negatives.bed")
SPLITS   = os.path.join(PROJECT_ROOT, "data/v1l23/splits/fold_0.json")
GENOME   = os.path.join(PROJECT_ROOT, "data/v1l23/ref/mm10.fa")

# ---------------------------------------------------------------------------
# Data / evaluation hyperparameters
# ---------------------------------------------------------------------------
BATCH_SIZE             = 64
INPUTLEN               = 2114
OUTPUTLEN              = 1000
NEGATIVE_SAMPLING_RATIO = 0.1

NARROWPEAK_SCHEMA = ["chr", "start", "end", "1", "2", "3", "4", "5", "6", "summit"]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_model_tag(samples, temporal_lam):
    tag = "multitask_" + "_".join(samples)
    if temporal_lam > 0.0:
        tag += f"_lam{temporal_lam:.2e}"
    return tag


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--samples', nargs='+', required=True)
    p.add_argument('--lambda', dest='temporal_lam', type=float, default=0.0)
    return p.parse_args()


def load_regions(bed_file, mode, splits):
    df = pd.read_csv(bed_file, header=None, sep='\t', names=NARROWPEAK_SCHEMA)
    return df[df['chr'].isin(splits[mode])]


def make_test_generator(peak_regions, nonpeak_regions, bw_files):
    return ChromBPNetBatchGenerator(
        peak_regions=peak_regions,
        nonpeak_regions=nonpeak_regions,
        genome_fasta=GENOME,
        batch_size=BATCH_SIZE,
        inputlen=INPUTLEN,
        outputlen=OUTPUTLEN,
        max_jitter=0,
        negative_sampling_ratio=NEGATIVE_SAMPLING_RATIO,
        cts_bw_files=bw_files,
        add_revcomp=False,
        return_coords=False,
        shuffle_at_epoch_start=False,
    )


def softmax(x):
    x = x - np.max(x, axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def evaluate_model(model, test_peaks, test_nonpeaks, eval_dir, bw_files, num_tasks):
    os.makedirs(eval_dir, exist_ok=True)
    test_gen = make_test_generator(test_peaks, test_nonpeaks, bw_files)

    all_true_profile = [[] for _ in range(num_tasks)]
    all_pred_profile = [[] for _ in range(num_tasks)]
    all_true_counts  = [[] for _ in range(num_tasks)]
    all_pred_counts  = [[] for _ in range(num_tasks)]

    for idx in range(len(test_gen)):
        X, targets = test_gen[idx]
        preds = model.predict_on_batch(X)
        for i in range(num_tasks):
            all_true_profile[i].append(targets[f'profile_task_{i}'])
            all_pred_profile[i].append(softmax(preds[i]))
            all_true_counts[i].append(targets[f'counts_task_{i}'][:, 0])
            all_pred_counts[i].append(preds[num_tasks + i][:, 0])

    metrics_dict = {"counts_metrics": {}, "profile_metrics": {}}
    for i in range(num_tasks):
        true_prof = np.concatenate(all_true_profile[i])
        pred_prof = np.concatenate(all_pred_profile[i])
        true_cts  = np.concatenate(all_true_counts[i])
        pred_cts  = np.concatenate(all_pred_counts[i])

        prefix = os.path.join(eval_dir, f'task_{i}_only_peaks')
        spearman_cor, pearson_cor, mse = metrics.counts_metrics(true_cts, pred_cts, prefix, f'Task {i} peaks')
        _, _, jsd_pw, jsd_norm, jsd_rnd, _, _, _ = metrics.profile_metrics(true_prof, pred_prof)
        metrics.plot_histogram(jsd_pw, jsd_rnd, prefix, f'Task {i} peaks')

        metrics_dict["counts_metrics"][f"task_{i}"] = {
            "spearmanr": spearman_cor, "pearsonr": pearson_cor, "mse": mse,
        }
        metrics_dict["profile_metrics"][f"task_{i}"] = {
            "median_jsd": float(np.nanmedian(jsd_pw)),
            "median_norm_jsd": float(np.nanmedian(jsd_norm)),
        }
        print(f"Task {i} — counts pearsonr: {pearson_cor:.3f}, median JSD: {np.nanmedian(jsd_pw):.3f}")

    with open(os.path.join(eval_dir, 'chrombpnet_metrics.json'), 'w') as f:
        json.dump(metrics_dict, f, indent=4)
    print(f"Evaluation saved to {eval_dir}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    MODEL_TAG = make_model_tag(args.samples, args.temporal_lam)
    BW_FILES  = [
        os.path.join(PROJECT_ROOT, "data/v1l23/chrombpnet_models", s, "auxiliary/data_unstranded.bw")
        for s in args.samples
    ]
    OUTDIR    = os.path.join(PROJECT_ROOT, "data/v1l23/chrombpnet_models", MODEL_TAG)
    MODEL_H5  = os.path.join(OUTDIR, "models/multitask_chrombpnet.h5")
    NUM_TASKS = len(BW_FILES)

    get_custom_objects().update({"multinomial_nll": multinomial_nll, "tf": tf})
    model = load_model(MODEL_H5, compile=False)
    print(f"Loaded model from {MODEL_H5}")

    splits = json.load(open(SPLITS))
    test_peaks    = load_regions(PEAKS,    'test', splits)
    test_nonpeaks = load_regions(NONPEAKS, 'test', splits)

    evaluate_model(model, test_peaks, test_nonpeaks, os.path.join(OUTDIR, 'evaluation'), BW_FILES, NUM_TASKS)


if __name__ == '__main__':
    main()
