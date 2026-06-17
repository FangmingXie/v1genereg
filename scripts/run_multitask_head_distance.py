import argparse
import os
import sys
import numpy as np

sys.path.insert(0, '/data/qlyu/code/chrombpnet_multitask')

from tensorflow.keras.models import load_model
from tensorflow.keras.utils import get_custom_objects
from chrombpnet.training.utils.losses import multinomial_nll
import tensorflow as tf

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = "/data/qlyu/project/v1genereg"
MODELS_DIR   = os.path.join(PROJECT_ROOT, "data/v1l23/chrombpnet_models")

PROF_LAYER   = 'wo_bias_bpnet_prof_out_precrop'
COUNTS_LAYER = 'wo_bias_bpnet_logcount_predictions'

EPS = 1e-8

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--samples', nargs='+', required=True)
    p.add_argument('--lambdas', nargs='+', type=float, default=[0.0, 0.01, 0.1, 1.0])
    return p.parse_args()


def make_model_tag(samples, lam):
    tag = "multitask_" + "_".join(samples)
    if lam > 0.0:
        tag += f"_lam{lam:.2e}"
    return tag


def normalised(v):
    return v / (np.linalg.norm(v) + EPS)


def head_distances(model_h5, num_tasks):
    get_custom_objects().update({"multinomial_nll": multinomial_nll, "tf": tf})
    model = load_model(model_h5, compile=False)
    inner = model.get_layer("model_wo_bias")

    prof_W   = inner.get_layer(PROF_LAYER).kernel.numpy()    # [75, filters, num_tasks]
    counts_W = inner.get_layer(COUNTS_LAYER).kernel.numpy()  # [filters, num_tasks]

    adjacency = [(i, i + 1) for i in range(num_tasks - 1)]
    results = {}
    for i, j in adjacency:
        pi = normalised(prof_W[..., i].ravel())
        pj = normalised(prof_W[..., j].ravel())
        prof_dist = np.sum((pi - pj) ** 2)

        ci = normalised(counts_W[:, i])
        cj = normalised(counts_W[:, j])
        counts_dist = np.sum((ci - cj) ** 2)

        results[(i, j)] = {"prof": prof_dist, "counts": counts_dist}
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    num_tasks = len(args.samples)
    adjacency = [(i, i + 1) for i in range(num_tasks - 1)]

    print(f"Samples: {args.samples}")
    print(f"Adjacent pairs: {[(args.samples[i], args.samples[j]) for i, j in adjacency]}\n")

    header_pairs = "  ".join(
        f"{'→'.join([args.samples[i], args.samples[j]]):>20}" for i, j in adjacency
    )
    print(f"{'lambda':>10}  {header_pairs}")
    print(f"{'':>10}  " + "  ".join(
        f"{'prof_dist':>10}  {'counts_dist':>11}" for _ in adjacency
    ))
    print("-" * (12 + 26 * len(adjacency)))

    for lam in args.lambdas:
        tag     = make_model_tag(args.samples, lam)
        model_h5 = os.path.join(MODELS_DIR, tag, "models/multitask_chrombpnet.h5")
        if not os.path.exists(model_h5):
            print(f"{lam:>10.2e}  [model not found: {model_h5}]")
            continue
        dists = head_distances(model_h5, num_tasks)
        row = f"{lam:>10.2e}  "
        row += "  ".join(
            f"{dists[(i,j)]['prof']:>10.4f}  {dists[(i,j)]['counts']:>11.4f}"
            for i, j in adjacency
        )
        print(row)

    print("\nNote: distances are normalised L2 = 2(1 - cos θ), bounded in [0, 4].")
    print("Monotonic decrease with λ indicates heads are aligning directionally.")


if __name__ == '__main__':
    main()
