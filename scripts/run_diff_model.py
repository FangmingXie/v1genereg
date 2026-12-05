"""Plan 11 C2: difference-model baseline.

A ChromBPNet-style counts model (same dilated trunk, no profile head, no bias model) trained directly on the observed
log-count differences between adjacent timepoints, one output per pair, on peaks only; the same split as the multitask
models. Then scored on the test peaks exactly like run_multitask_cross_eval.py (median-centred differences, the same
top-25% / top-10% differential sets ranked on task 0 minus task 1), so its delta r compares directly with film_all.
The P8 - P21 difference is the sum of the two adjacent predictions.

Run from project root:
    python scripts/run_diff_model.py --samples P8 P14 P21 [--seed N]
"""
import argparse
import json
import os
import random

import numpy as np
import pandas as pd
import tensorflow as tf
import tensorflow.keras.callbacks as tfcallbacks
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import Sequence

from multitask_common import splits_file, MODELS_DIR, DEFAULT_SEED, DEFAULT_FOLD
from run_multitask_cross_eval import delta_metrics, DIFF_QUANTILES
from chrombpnet.training.models.chrombpnet_with_bias_model import bpnet_model
from chrombpnet.training.data_generators.batchgen_generator import ChromBPNetBatchGenerator

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = "/data/qlyu/project/v1genereg"
GENOME = os.path.join(PROJECT_ROOT, "data/v1l23/ref/mm10.fa")
PEAKS  = os.path.join(PROJECT_ROOT, "data/v1l23/peaks/peaks_no_blacklist_10col.bed")

# ---------------------------------------------------------------------------
# Hyperparameters: trunk, input / output length, batch size, learning rate and early stopping of the heads model
# ---------------------------------------------------------------------------
FILTERS, N_DIL_LAYERS = 512, 8
INPUTLEN, OUTPUTLEN   = 2114, 1000
MAX_JITTER            = 500
BATCH_SIZE            = 64
LEARNING_RATE         = 0.001
EPOCHS, EARLY_STOP    = 50, 5
NARROWPEAK_SCHEMA = ["chr", "start", "end", "1", "2", "3", "4", "5", "6", "summit"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--samples', nargs='+', required=True, help='sample names in chronological order')
    p.add_argument('--seed', type=int, default=DEFAULT_SEED)
    p.add_argument('--fold', type=int, default=DEFAULT_FOLD)
    args = p.parse_args()
    if len(args.samples) < 2:
        raise ValueError(f"a difference model needs at least 2 samples, got {args.samples}")
    return args


def diff_model_tag(samples, seed, fold):
    tag = "diffmodel_" + "_".join(samples)
    if seed != DEFAULT_SEED:
        tag += f"_seed{seed}"
    if fold != DEFAULT_FOLD:
        tag += f"_fold{fold}"
    return tag


def load_regions(mode, splits):
    df = pd.read_csv(PEAKS, header=None, sep='\t', names=NARROWPEAK_SCHEMA)
    return df[df['chr'].isin(splits[mode])]


def peak_generator(peaks, bw_files, mode, delta_pairs):
    is_train = mode == 'train'
    return ChromBPNetBatchGenerator(
        peak_regions=peaks, nonpeak_regions=None, genome_fasta=GENOME, batch_size=BATCH_SIZE,
        inputlen=INPUTLEN, outputlen=OUTPUTLEN, max_jitter=MAX_JITTER if is_train else 0,
        negative_sampling_ratio=1.0, cts_bw_files=bw_files, add_revcomp=is_train, return_coords=False,
        shuffle_at_epoch_start=is_train, delta_pairs=delta_pairs)


class DeltaTargets(Sequence):
    """Wraps a delta_pairs generator: targets become one [B, n_pairs] array of observed log-count differences."""

    def __init__(self, gen, pairs):
        self.gen, self.names = gen, [f'delta_counts_{i}_{j}' for i, j in pairs]

    def __len__(self):
        return len(self.gen)

    def __getitem__(self, idx):
        x, targets, _ = self.gen[idx]
        return x, np.concatenate([targets[n] for n in self.names], axis=1)

    def on_epoch_end(self):
        self.gen.on_epoch_end()


def build_model(n_pairs):
    trunk = bpnet_model(FILTERS, N_DIL_LAYERS, INPUTLEN, OUTPUTLEN, num_tasks=n_pairs, conditioning='heads')
    model = Model(trunk.input, trunk.outputs[1], name='diff_model')  # the counts head: [B, n_pairs]
    model.compile(optimizer=Adam(learning_rate=LEARNING_RATE), loss='mse')
    return model


def main():
    args = parse_args()
    SPLITS   = splits_file(args.fold)
    TAG      = diff_model_tag(args.samples, args.seed, args.fold)
    BW_FILES = [os.path.join(MODELS_DIR, s, "auxiliary/data_unstranded.bw") for s in args.samples]
    OUTDIR   = os.path.join(MODELS_DIR, TAG)
    MODEL_H5   = os.path.join(OUTDIR, "models", "diff_model.h5")
    LOG_CSV    = os.path.join(OUTDIR, "models", "diff_model.log")
    CROSS_JSON = os.path.join(OUTDIR, "evaluation", "cross_eval_metrics.json")
    NUM_TASKS = len(args.samples)
    ADJACENT  = [(i, i + 1) for i in range(NUM_TASKS - 1)]
    for d in ("models", "evaluation"):
        os.makedirs(os.path.join(OUTDIR, d), exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    splits = json.load(open(SPLITS))
    train_gen = DeltaTargets(peak_generator(load_regions('train', splits), BW_FILES, 'train', ADJACENT), ADJACENT)
    valid_gen = DeltaTargets(peak_generator(load_regions('valid', splits), BW_FILES, 'valid', ADJACENT), ADJACENT)

    model = build_model(len(ADJACENT))
    model.summary()
    model.fit(train_gen, validation_data=valid_gen, epochs=EPOCHS, verbose=1, callbacks=[
        tfcallbacks.ModelCheckpoint(MODEL_H5, monitor='val_loss', mode='min', verbose=1, save_best_only=True),
        tfcallbacks.EarlyStopping(monitor='val_loss', mode='min', patience=EARLY_STOP, verbose=1),
        tfcallbacks.CSVLogger(LOG_CSV)])
    model.load_weights(MODEL_H5)  # the best epoch, whether or not training stopped early
    print(f"Training complete. Model saved to {MODEL_H5}")

    # Test peaks, in file order; observed log counts per task and predicted adjacent differences.
    test_gen = peak_generator(load_regions('test', splits), BW_FILES, 'test', ())
    true, pred = [], []
    for idx in range(len(test_gen)):
        x, targets = test_gen[idx]
        true.append(np.concatenate([targets[f'counts_task_{t}'] for t in range(NUM_TASKS)], axis=1))
        pred.append(model.predict_on_batch(x))
    true, pred = np.concatenate(true), np.concatenate(pred)          # [n, T], [n, T-1]
    # pred[:, k] is task k - task k+1, so task i - task j (i < j) = sum of pred[:, i:j] = cum[:, j] - cum[:, i].
    cum = np.concatenate([np.zeros((len(pred), 1)), np.cumsum(pred, axis=1)], axis=1)

    # Same scoring as run_multitask_cross_eval.py on its peak rows.
    task_pairs = [(i, j) for i in range(NUM_TASKS) for j in range(i + 1, NUM_TASKS)]
    dtrue, dpred = {}, {}
    for i, j in task_pairs:
        dt = true[:, i] - true[:, j]
        dp = cum[:, j] - cum[:, i]
        dtrue[(i, j)] = dt - np.median(dt)
        dpred[(i, j)] = dp - np.median(dp)
    peak_idx = np.arange(len(true))
    abs_delta = np.abs(dtrue[task_pairs[0]])
    region_sets = {"peaks": peak_idx}
    for name, q in DIFF_QUANTILES.items():
        region_sets[name] = peak_idx[abs_delta >= np.quantile(abs_delta, q)]

    metrics = {"samples": args.samples, "model_tag": TAG, "model_h5": MODEL_H5,
               "delta_rank_pair": f"task_{task_pairs[0][0]}_minus_task_{task_pairs[0][1]}",
               "region_sets": {name: {"n_regions": int(len(idx)), "delta": delta_metrics(dtrue, dpred, idx)}
                               for name, idx in region_sets.items()}}
    with open(CROSS_JSON, 'w') as f:
        json.dump(metrics, f, indent=4)
    for name in region_sets:
        rs = metrics["region_sets"][name]["delta"]
        print(f"{name:18s} " + "  ".join(f"{k} r={v['pearsonr']:.3f}" for k, v in rs.items())
              + f"  mean r={np.mean([v['pearsonr'] for v in rs.values()]):.3f}")
    print(f"Metrics : {CROSS_JSON}")


if __name__ == '__main__':
    main()
