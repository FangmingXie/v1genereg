import argparse
import os
import json
import gzip
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr

from multitask_common import splits_file, tag_from_args, add_model_args, load_multitask_model, register_custom_objects
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import Input
from chrombpnet.training.data_generators.batchgen_generator import ChromBPNetBatchGenerator

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = "/data/qlyu/project/v1genereg"

PEAKS    = os.path.join(PROJECT_ROOT, "data/v1l23/peaks/peaks_no_blacklist_10col.bed")
NONPEAKS = os.path.join(PROJECT_ROOT, "data/v1l23/peaks/output_negatives.bed")
GENOME   = os.path.join(PROJECT_ROOT, "data/v1l23/ref/mm10.fa")
MODELS_DIR = os.path.join(PROJECT_ROOT, "data/v1l23/chrombpnet_models")

# ---------------------------------------------------------------------------
# Data / evaluation hyperparameters
# ---------------------------------------------------------------------------
BATCH_SIZE              = 64
INPUTLEN                = 2114
OUTPUTLEN               = 1000
NEGATIVE_SAMPLING_RATIO = 0.1
SEED                    = 1234

DIFF_QUANTILES = {"diff_peaks_top25": 0.75, "diff_peaks_top10": 0.90}
CROSS_METRICS  = ["pearsonr", "spearmanr"]

NARROWPEAK_SCHEMA = ["chr", "start", "end", "1", "2", "3", "4", "5", "6", "summit"]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_args():
    p = add_model_args(argparse.ArgumentParser())
    p.add_argument('--single-task', action='store_true',
                   help='score the independently trained single-task models <MODELS_DIR>/<sample>/models/chrombpnet.h5 '
                        'instead of a multitask model (plan 11 A2); results go to <MODELS_DIR>/singletask_<samples>/')
    args = p.parse_args()
    if args.single_task and (args.conditioning != 'heads' or args.temporal_lam > 0 or args.warm_start):
        raise ValueError("--single-task takes only --samples")
    return args


def load_single_task_set(samples):
    """One model over the per-sample single-task ChromBPNets (with their bias), outputs ordered as a multitask
    model: [profile_0..profile_{T-1}, counts_0..counts_{T-1}]."""
    register_custom_objects()
    models = []
    for s in samples:
        h5 = os.path.join(MODELS_DIR, s, "models/chrombpnet.h5")
        if not os.path.exists(h5):
            raise FileNotFoundError(h5)
        m = load_model(h5, compile=False)
        m._name = f"single_task_{s}"
        models.append(m)
    inp = Input(shape=models[0].inputs[0].shape[1:], name='sequence')
    outs = [m(inp) for m in models]
    return Model(inp, [o[0] for o in outs] + [o[1] for o in outs])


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
        return_coords=True,
        shuffle_at_epoch_start=False,
    )


def collect_counts(model, test_gen, num_tasks):
    """One forward pass over the test set; returns observed and predicted log-counts.

    true[j] = observed log1p counts from sample j's bigwig
    pred[i] = predicted log-counts from head i
    Rows of both are aligned to the same regions, in generator order.
    """
    true = [[] for _ in range(num_tasks)]
    pred = [[] for _ in range(num_tasks)]
    coords = []

    for idx in range(len(test_gen)):
        X, targets, batch_coords = test_gen[idx]
        preds = model.predict_on_batch(X)
        coords.append(batch_coords)
        for i in range(num_tasks):
            true[i].append(targets[f'counts_task_{i}'][:, 0])
            pred[i].append(preds[num_tasks + i][:, 0])

    true = np.stack([np.concatenate(t) for t in true])
    pred = np.stack([np.concatenate(p) for p in pred])
    coords = np.vstack(coords)
    return true, pred, coords


def cross_matrix(true, pred, idx):
    """pearson/spearman of (observed sample j, predicted head i) for every (i, j)."""
    num_tasks = true.shape[0]
    out = {}
    for i in range(num_tasks):
        for j in range(num_tasks):
            out[f"head_{i}_vs_sample_{j}"] = {
                "pearsonr":  float(pearsonr(true[j][idx], pred[i][idx])[0]),
                "spearmanr": float(spearmanr(true[j][idx], pred[i][idx])[0]),
            }
    return out


def delta_metrics(dtrue, dpred, idx):
    """Correlation and sign agreement of the task-difference, on region subset idx."""
    out = {}
    for (i, j), dt in dtrue.items():
        dp = dpred[(i, j)]
        out[f"task_{i}_minus_task_{j}"] = {
            "pearsonr":       float(pearsonr(dt[idx], dp[idx])[0]),
            "spearmanr":      float(spearmanr(dt[idx], dp[idx])[0]),
            "sign_agreement": float(np.mean(np.sign(dt[idx]) == np.sign(dp[idx]))),
        }
    return out


def write_tsv(tsv_file, coords, is_peak, true, pred, samples):
    cols = {
        "chr":     coords[:, 0],
        "start":   coords[:, 1].astype(int),
        "is_peak": is_peak.astype(int),
    }
    for i, s in enumerate(samples):
        cols[f"true_{s}"] = true[i]
    for i, s in enumerate(samples):
        cols[f"pred_{s}"] = pred[i]
    pd.DataFrame(cols).to_csv(tsv_file, sep='\t', index=False, compression='gzip',
                              float_format='%.6f')


def plot_delta_scatter(png_file, dtrue, dpred, peak_idx, samples, r):
    pairs = list(dtrue.keys())
    fig, axes = plt.subplots(1, len(pairs), figsize=(5 * len(pairs), 5), squeeze=False)
    for ax, (i, j) in zip(axes[0], pairs):
        dt, dp = dtrue[(i, j)][peak_idx], dpred[(i, j)][peak_idx]
        ax.scatter(dt, dp, s=2, alpha=0.15, color='#1f77b4', rasterized=True)
        ax.axhline(0, color='grey', lw=0.5)
        ax.axvline(0, color='grey', lw=0.5)
        ax.set_xlabel(f"observed  $\\Delta$log-counts  ({samples[i]} - {samples[j]})")
        ax.set_ylabel(f"predicted $\\Delta$log-counts  ({samples[i]} - {samples[j]})")
        ax.set_title(f"test peaks, n={len(dt)}\nPearson r = {r[(i, j)]:.3f}")
    fig.tight_layout()
    fig.savefig(png_file, dpi=150)
    plt.close(fig)


def plot_cross_heatmap(png_file, metrics_dict, samples):
    """Cross matrix as annotated heatmaps: one panel per metric x region set."""
    num_tasks   = len(samples)
    region_sets = list(metrics_dict["region_sets"].keys())
    n_rows, n_cols = len(CROSS_METRICS), len(region_sets)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.4 * n_cols, 3.4 * n_rows),
                             squeeze=False, constrained_layout=True)
    for r, metric in enumerate(CROSS_METRICS):
        for c, region_set in enumerate(region_sets):
            res = metrics_dict["region_sets"][region_set]
            M = np.array([
                [res["cross_matrix"][f"head_{i}_vs_sample_{j}"][metric] for j in range(num_tasks)]
                for i in range(num_tasks)
            ])
            ax = axes[r][c]
            im = ax.imshow(M, cmap='RdBu_r', vmin=-1, vmax=1)
            for i in range(num_tasks):
                for j in range(num_tasks):
                    ax.text(j, i, f"{M[i, j]:.3f}", ha='center', va='center', fontsize=9,
                            color='white' if abs(M[i, j]) > 0.6 else 'black')
            ax.set_xticks(range(num_tasks)); ax.set_xticklabels(samples)
            ax.set_yticks(range(num_tasks)); ax.set_yticklabels(samples)
            ax.set_xlabel("observed sample")
            if c == 0:
                ax.set_ylabel(f"{metric}\n\npredicting head", fontsize=10)
            if r == 0:
                ax.set_title(f"{region_set}\nn = {res['n_regions']}", fontsize=10)

    fig.colorbar(im, ax=axes, shrink=0.6, label="correlation")
    fig.savefig(png_file, dpi=150, bbox_inches='tight')
    plt.close(fig)


def print_report(samples, metrics_dict):
    num_tasks = len(samples)
    for region_set, res in metrics_dict["region_sets"].items():
        print(f"\n=== {region_set}  (n = {res['n_regions']}) ===")
        print("counts pearsonr — rows: predicting head, cols: observed sample")
        header = "".join(f"{s:>12}" for s in samples)
        print(f"{'':>12}{header}")
        for i in range(num_tasks):
            row = "".join(
                f"{res['cross_matrix'][f'head_{i}_vs_sample_{j}']['pearsonr']:>12.4f}"
                for j in range(num_tasks)
            )
            print(f"{samples[i]:>12}{row}")
        print("difference (predicted vs observed):")
        for key, d in res["delta"].items():
            i, j = (int(t) for t in key.replace("task_", "").split("_minus_"))
            label = f"{samples[i]} - {samples[j]}"
            print(f"  {label:>12}   pearsonr {d['pearsonr']:.4f}   "
                  f"spearmanr {d['spearmanr']:.4f}   sign agreement {d['sign_agreement']:.4f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    SPLITS = splits_file(args.fold)
    MODEL_TAG = ("singletask_" + "_".join(args.samples)) if args.single_task else tag_from_args(args)
    BW_FILES  = [os.path.join(MODELS_DIR, s, "auxiliary/data_unstranded.bw") for s in args.samples]
    OUTDIR    = os.path.join(MODELS_DIR, MODEL_TAG)
    MODEL_H5  = os.path.join(OUTDIR, "models/multitask_chrombpnet.h5")
    EVAL_DIR   = os.path.join(OUTDIR, "evaluation")
    CROSS_JSON = os.path.join(EVAL_DIR, "cross_eval_metrics.json")
    CROSS_TSV  = os.path.join(EVAL_DIR, "cross_eval_counts.tsv.gz")
    CROSS_PNG  = os.path.join(EVAL_DIR, "cross_eval_delta_scatter.png")
    MATRIX_PNG = os.path.join(EVAL_DIR, "cross_eval_matrix_heatmap.png")
    NUM_TASKS = len(args.samples)

    if NUM_TASKS < 2:
        raise ValueError(f"cross evaluation needs at least 2 samples, got {args.samples}")
    os.makedirs(EVAL_DIR, exist_ok=True)

    if args.single_task:
        model = load_single_task_set(args.samples)
        MODEL_H5 = [os.path.join(MODELS_DIR, s, "models/chrombpnet.h5") for s in args.samples]
    else:
        model = load_multitask_model(MODEL_H5)
    print(f"Loaded model from {MODEL_H5}")

    splits = json.load(open(SPLITS))
    test_peaks    = load_regions(PEAKS,    'test', splits)
    test_nonpeaks = load_regions(NONPEAKS, 'test', splits)

    # Seed before building the generator: subsample_nonpeak_data() draws the negative
    # subset with np.random.choice, so without this the region set changes run to run.
    np.random.seed(SEED)
    test_gen = make_test_generator(test_peaks, test_nonpeaks, BW_FILES)
    n_peaks  = test_gen.peak_seqs.shape[0]

    true, pred, coords = collect_counts(model, test_gen, NUM_TASKS)
    n_total = true.shape[1]
    # Peaks are stacked first and shuffling is off, so the first n_peaks rows are peaks.
    is_peak = np.arange(n_total) < n_peaks
    peak_idx = np.flatnonzero(is_peak)
    print(f"Evaluated {n_total} regions ({n_peaks} peaks, {n_total - n_peaks} negatives)")

    # Task differences, median-centred over peaks. The bigwigs differ in sequencing
    # depth, so both differences carry a constant offset; pearson r is invariant to it
    # but sign agreement and the |delta| ranking are not.
    task_pairs = [(i, j) for i in range(NUM_TASKS) for j in range(i + 1, NUM_TASKS)]
    dtrue, dpred = {}, {}
    for (i, j) in task_pairs:
        dt = true[i] - true[j]
        dp = pred[i] - pred[j]
        dtrue[(i, j)] = dt - np.median(dt[peak_idx])
        dpred[(i, j)] = dp - np.median(dp[peak_idx])

    # Differential subsets are ranked on |delta true| of the first task pair (task 0 minus task 1: P8 - P14 for
    # P8 P14 P21), so they favour early changes.
    rank_pair = task_pairs[0]
    abs_delta = np.abs(dtrue[rank_pair])
    region_sets = {"eval_set": np.arange(n_total), "peaks": peak_idx}
    for name, q in DIFF_QUANTILES.items():
        thresh = np.quantile(abs_delta[peak_idx], q)
        region_sets[name] = peak_idx[abs_delta[peak_idx] >= thresh]

    metrics_dict = {
        "samples": args.samples,
        "model_tag": MODEL_TAG,
        "model_h5": MODEL_H5,
        "delta_rank_pair": f"task_{rank_pair[0]}_minus_task_{rank_pair[1]}",
        "region_sets": {},
    }
    for name, idx in region_sets.items():
        metrics_dict["region_sets"][name] = {
            "n_regions": int(len(idx)),
            "cross_matrix": cross_matrix(true, pred, idx),
            "delta": delta_metrics(dtrue, dpred, idx),
        }

    with open(CROSS_JSON, 'w') as f:
        json.dump(metrics_dict, f, indent=4)
    write_tsv(CROSS_TSV, coords, is_peak, true, pred, args.samples)
    plot_delta_scatter(
        CROSS_PNG, dtrue, dpred, peak_idx, args.samples,
        {p: metrics_dict["region_sets"]["peaks"]["delta"][
            f"task_{p[0]}_minus_task_{p[1]}"]["pearsonr"] for p in task_pairs},
    )
    plot_cross_heatmap(MATRIX_PNG, metrics_dict, args.samples)

    print_report(args.samples, metrics_dict)
    print(f"\nMetrics : {CROSS_JSON}")
    print(f"Per-region counts: {CROSS_TSV}")
    print(f"Delta scatter    : {CROSS_PNG}")
    print(f"Cross matrix     : {MATRIX_PNG}")


if __name__ == '__main__':
    main()
