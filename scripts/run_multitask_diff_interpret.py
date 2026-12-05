"""Plan 11 E1 (plan 09 adapted to FiLM models): counts attributions at each condition, Δ tracks, and MoDISco.

Stages (each skips if its output exists, so the script can be rerun after a failure):
  1. counts DeepSHAP per task with the single-condition models (models/task_{i}_nobias.h5, written by
     run_multitask_interpret.py) on the same 30K regions as the profile scores. Their counts output is [B]; the
     DeepSHAP explainer needs [B, 1], so a copy with the counts output reshaped is saved as task_{i}_nobias_counts.h5;
  2. TF-MoDISco + report on each task's counts scores;
  3. Δ tracks for each pair (i, j): raw (hyp_i - hyp_j) and normalised (hyp_i/n_i - hyp_j/n_j, n_t = L2 norm of
     task t's projected scores (hyp x one-hot) over the central 500 bp of the region). Score files are blosc-compressed
     (chrombpnet writes them with deepdish); importing hdf5plugin lets h5py read them, as the modisco CLI does;
  4. TF-MoDISco + report on every Δ track. Positive patterns = task i prefers, negative = task j prefers.
MoDISco runs (stages 2 and 4) run N_PARALLEL at a time on CPU.
"""
import argparse
import os
import types
import subprocess
import time
import h5py
import hdf5plugin   # noqa: F401  registers the blosc filter the score files are written with
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model, Model

from run_multitask_interpret import SliceTask
from multitask_common import tag_from_args, add_model_args, register_custom_objects, MODELS_DIR
from chrombpnet.evaluation.interpret import interpret
import chrombpnet.data
from chrombpnet.data import DefaultDataFile

# ---------------------------------------------------------------------------
# Paths (per model: see main())
# ---------------------------------------------------------------------------
PROJECT_ROOT = "/data/qlyu/project/v1genereg"
GENOME       = os.path.join(PROJECT_ROOT, "data/v1l23/ref/mm10.fa")
MEME_FILE    = chrombpnet.data.get_default_data_path(DefaultDataFile.motifs_meme)

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
INPUTLEN       = 2114
NORM_WINDOW    = 500                     # central window for the per-region normaliser
MODISCO_ARGS   = ['-n', '50000', '-w', '500']
BLOCK          = 2000                    # regions per block when building Δ tracks
N_PARALLEL     = 6                       # concurrent MoDISco processes
THREADS_EACH   = max(1, os.cpu_count() // N_PARALLEL)   # numba otherwise starts one thread per core in every process


def parse_args():
    p = add_model_args(argparse.ArgumentParser())
    p.add_argument('--pairs', nargs='+', default=None,
                   help='task pairs i-j to contrast (default: all pairs, e.g. 0-1 1-2 0-2 for three tasks)')
    args = p.parse_args()
    n = len(args.samples)
    pairs = args.pairs or [f'{i}-{j}' for i in range(n) for j in range(i + 1, n)]
    args.pairs = []
    for s in pairs:
        i, j = (int(x) for x in s.split('-'))
        if not (0 <= i < n and 0 <= j < n and i != j):
            raise ValueError(f"--pairs {s}: task indices must be distinct and in 0..{n - 1}")
        args.pairs.append((i, j))
    return args


def save_counts_model(task_h5, out_h5):
    """Copy of a single-condition model with its [B] counts output reshaped to [B, 1] for DeepSHAP."""
    m = load_model(task_h5, compile=False)
    if len(m.output_shape[1]) != 1:
        raise ValueError(f"{task_h5}: expected a [B] counts output, got {m.output_shape[1]}")
    counts = tf.keras.layers.Reshape((1,), name='counts_2d')(m.outputs[1])
    Model(inputs=m.inputs, outputs=[m.outputs[0], counts]).save(out_h5)


def central_norm(projected):
    """L2 norm over the central NORM_WINDOW bp of the per-position projected score (hyp x one-hot); [B, 4, L]."""
    lo = (INPUTLEN - NORM_WINDOW) // 2
    per_pos = projected[:, :, lo:lo + NORM_WINDOW].astype(np.float32).sum(axis=1)
    n = np.sqrt((per_pos ** 2).sum(axis=1))
    if not np.all(np.isfinite(n)) or np.any(n == 0):
        raise ValueError(f"Normaliser is zero or non-finite for {np.sum(~np.isfinite(n) | (n == 0))} regions")
    return n


def build_delta(h5_i, h5_j, out_raw, out_norm):
    """Stream two counts-score files in blocks and write the raw and normalised Δ tracks (same layout)."""
    with h5py.File(h5_i, 'r') as fi, h5py.File(h5_j, 'r') as fj:
        shape = fi['shap/seq'].shape
        if fj['shap/seq'].shape != shape:
            raise ValueError(f"Score shapes differ: {shape} vs {fj['shap/seq'].shape}")
        outs = {}
        for kind, path in [('raw', out_raw), ('norm', out_norm)]:
            f = h5py.File(path + '.tmp', 'w')
            # same layout as the per-task score files (shap/seq, raw/seq), which the modisco CLI reads
            outs[kind] = (f, {k: f.create_dataset(f'{k}/seq', shape=shape, dtype=dt, chunks=(15, 4, INPUTLEN))
                              for k, dt in [('shap', np.float16), ('raw', np.int8)]})
        ratios = []
        for a in range(0, shape[0], BLOCK):
            b = min(a + BLOCK, shape[0])
            onehot = fi['raw/seq'][a:b]
            if not np.array_equal(onehot, fj['raw/seq'][a:b]):
                raise ValueError(f"raw/seq differs between {h5_i} and {h5_j} in regions {a}:{b}: not the same regions")
            hi = fi['shap/seq'][a:b].astype(np.float32)
            hj = fj['shap/seq'][a:b].astype(np.float32)
            ni = central_norm(hi * onehot)
            nj = central_norm(hj * onehot)
            ratios.append(ni / nj)
            deltas = {'raw': hi - hj, 'norm': hi / ni[:, None, None] - hj / nj[:, None, None]}
            for kind, d in deltas.items():
                ds = outs[kind][1]
                ds['shap'][a:b] = d.astype(np.float16)
                ds['raw'][a:b] = onehot
        for kind, path in [('raw', out_raw), ('norm', out_norm)]:
            outs[kind][0].close()
            os.rename(path + '.tmp', path)
    r = np.concatenate(ratios)
    print(f"  normaliser ratio n_i/n_j: median {np.median(r):.3f}, 5-95% {np.quantile(r, 0.05):.3f}-{np.quantile(r, 0.95):.3f}")


def run_modisco_jobs(jobs):
    """jobs: list of (scores_h5, modisco_h5, report_dir); runs motifs then report, N_PARALLEL at a time."""
    todo = [j for j in jobs if not os.path.exists(os.path.join(j[2], 'motifs.html'))]
    print(f"MoDISco: {len(jobs) - len(todo)} done, {len(todo)} to run ({N_PARALLEL} in parallel)")
    running = []
    while todo or running:
        while todo and len(running) < N_PARALLEL:
            scores, res, rep = todo.pop(0)
            cmd = []
            if not os.path.exists(res):
                cmd.append(f"modisco motifs -i {scores} {' '.join(MODISCO_ARGS)} -o {res}.tmp && mv {res}.tmp {res}")
            cmd.append(f"modisco report -i {res} -o {rep}/ -m {MEME_FILE}")
            log = open(res + '.log', 'w')
            env = {**os.environ, 'NUMBA_NUM_THREADS': str(THREADS_EACH), 'OMP_NUM_THREADS': str(THREADS_EACH)}
            running.append((subprocess.Popen(' && '.join(cmd), shell=True, stdout=log, stderr=subprocess.STDOUT, env=env),
                            res))
            print(f"  started {os.path.basename(res)}", flush=True)
        for proc, res in list(running):
            if proc.poll() is not None:
                running.remove((proc, res))
                if proc.returncode != 0:
                    raise RuntimeError(f"MoDISco failed for {res} (exit {proc.returncode}); see {res}.log")
                print(f"  finished {os.path.basename(res)}", flush=True)
        if running:
            time.sleep(30)


def main():
    args = parse_args()
    MODEL_TAG  = tag_from_args(args)
    OUTDIR     = os.path.join(MODELS_DIR, MODEL_TAG)
    REGIONS    = os.path.join(OUTDIR, "auxiliary/30K_subsample_peaks.bed")
    SCORE_DIR  = os.path.join(OUTDIR, "auxiliary/interpret_subsample")
    DELTA_DIR  = os.path.join(OUTDIR, "auxiliary/diff_interpret")
    REPORT_DIR = os.path.join(OUTDIR, "evaluation/diff_seqlets")
    NUM_TASKS  = len(args.samples)

    TASK_MODEL  = lambda i: os.path.join(OUTDIR, f"models/task_{i}_nobias.h5")
    COUNTS_MODEL = lambda i: os.path.join(OUTDIR, f"models/task_{i}_nobias_counts.h5")
    COUNTS_PREFIX = lambda i: os.path.join(SCORE_DIR, f"task_{i}_counts")   # own prefix: keeps s20's profile files
    COUNTS_H5   = lambda i: COUNTS_PREFIX(i) + ".counts_scores.h5"
    DELTA_H5    = lambda i, j, kind: os.path.join(DELTA_DIR, f"delta_task{i}_minus_task{j}_{kind}.counts_scores.h5")

    for p in [REGIONS] + [TASK_MODEL(i) for i in range(NUM_TASKS)]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"{p} is missing: run run_multitask_interpret.py (s20) for this model first")
    os.makedirs(DELTA_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)
    print(f"{MODEL_TAG}: pairs {args.pairs} (positive Δ = first task of the pair prefers)")

    # Stage 1: counts DeepSHAP per task
    register_custom_objects()
    tf.keras.utils.get_custom_objects()['SliceTask'] = SliceTask
    for i in range(NUM_TASKS):
        if os.path.exists(COUNTS_H5(i)):
            print(f"=== Task {i} ({args.samples[i]}): counts scores exist, skipping ===")
            continue
        print(f"=== Task {i} ({args.samples[i]}): counts contribution scores ===", flush=True)
        if not os.path.exists(COUNTS_MODEL(i)):
            save_counts_model(TASK_MODEL(i), COUNTS_MODEL(i))
        interpret.main(types.SimpleNamespace(
            genome=GENOME, regions=REGIONS, model_h5=COUNTS_MODEL(i),
            output_prefix=COUNTS_PREFIX(i),
            profile_or_counts=['counts'], debug_chr=None))

    # Stage 3: Δ tracks
    for (i, j) in args.pairs:
        if os.path.exists(DELTA_H5(i, j, 'raw')) and os.path.exists(DELTA_H5(i, j, 'norm')):
            print(f"=== Δ task{i} - task{j}: exists, skipping ===")
            continue
        print(f"=== Δ task{i} ({args.samples[i]}) - task{j} ({args.samples[j]}): building tracks ===", flush=True)
        build_delta(COUNTS_H5(i), COUNTS_H5(j), DELTA_H5(i, j, 'raw'), DELTA_H5(i, j, 'norm'))

    # Stages 2 and 4: MoDISco on per-task counts scores and on every Δ track
    jobs = [(COUNTS_H5(i), os.path.join(SCORE_DIR, f"task_{i}_modisco_results_counts_scores.h5"),
             os.path.join(OUTDIR, f"evaluation/task_{i}_modisco_counts")) for i in range(NUM_TASKS)]
    for (i, j) in args.pairs:
        for kind in ['raw', 'norm']:
            jobs.append((DELTA_H5(i, j, kind),
                         os.path.join(DELTA_DIR, f"delta_task{i}_minus_task{j}_{kind}_modisco_results.h5"),
                         os.path.join(REPORT_DIR, f"delta_task{i}_minus_task{j}_{kind}_modisco")))
    run_modisco_jobs(jobs)
    print("diff interpret done")


if __name__ == '__main__':
    main()
