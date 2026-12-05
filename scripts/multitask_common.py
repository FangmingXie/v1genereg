"""Helpers shared by the run_multitask_*.py scripts: model tags, CLI args, model loading."""
import os
import sys

CHROMBPNET_MT = '/data/qlyu/code/chrombpnet_multitask'
sys.path.insert(0, CHROMBPNET_MT)

import tensorflow as tf


def _limit_gpu_memory():
    """Hard per-process GPU memory cap from $TF_GPU_MEMORY_LIMIT_MB (unset = no cap), so jobs can share a card.
    Runs at import, before anything touches the GPU."""
    limit = os.environ.get('TF_GPU_MEMORY_LIMIT_MB')
    if not limit:
        return
    gpus = tf.config.list_physical_devices('GPU')
    if len(gpus) != 1:
        raise RuntimeError(f"TF_GPU_MEMORY_LIMIT_MB={limit} expects exactly one visible GPU, found {len(gpus)}")
    tf.config.set_logical_device_configuration(
        gpus[0], [tf.config.LogicalDeviceConfiguration(memory_limit=int(limit))])
    print(f"GPU memory capped at {int(limit)} MB")


_limit_gpu_memory()

from tensorflow.keras.models import load_model
from tensorflow.keras.utils import get_custom_objects
from chrombpnet.training.utils.losses import multinomial_nll
from chrombpnet.training.models.film_layers import CUSTOM_OBJECTS as FILM_CUSTOM_OBJECTS
from chrombpnet.training.models.chrombpnet_with_bias_model import CONDITIONING_MODES

PROJECT_ROOT = "/data/qlyu/project/v1genereg"
MODELS_DIR   = os.path.join(PROJECT_ROOT, "data/v1l23/chrombpnet_models")
SPLITS_DIR   = os.path.join(PROJECT_ROOT, "data/v1l23/splits")


def splits_file(fold):
    path = os.path.join(SPLITS_DIR, f"fold_{fold}.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"No chromosome split for fold {fold}: {path}")
    return path

DEFAULT_SEED = 1234  # seed of the plan 05/07/10 models; other seeds add _seed{N} to the tag
DEFAULT_FOLD = 0     # chromosome split of the plan 05/07/10 models; other folds add _fold{N} to the tag
DEFAULT_COUNTS_WEIGHT = 7.1   # counts loss weight of every model before plan 11 C1; others add _cw{w} to the tag
TAG_PREFIX = {'heads': 'multitask', 'film_all': 'multitask_filmall', 'film_output': 'multitask_filmout'}
assert set(TAG_PREFIX) == set(CONDITIONING_MODES)


def make_model_tag(samples, conditioning='heads', temporal_lam=0.0, warm_start=False, seed=DEFAULT_SEED,
                   fold=DEFAULT_FOLD, lr_decay=False, counts_weight=DEFAULT_COUNTS_WEIGHT, delta_loss=0.0,
                   oversample_diff=1):
    tag = TAG_PREFIX[conditioning] + "_" + "_".join(samples)
    if temporal_lam > 0.0:
        tag += f"_lam{temporal_lam:.2e}"
    if warm_start:
        tag += "_warm"
    if lr_decay:
        tag += "_lrdecay"
    if counts_weight != DEFAULT_COUNTS_WEIGHT:
        tag += f"_cw{counts_weight:g}"
    if delta_loss > 0.0:
        tag += f"_dl{delta_loss:g}"
    if oversample_diff > 1:
        tag += f"_os{oversample_diff}"
    if seed != DEFAULT_SEED:
        tag += f"_seed{seed}"
    if fold != DEFAULT_FOLD:
        tag += f"_fold{fold}"
    return tag


def tag_from_args(args):
    return make_model_tag(args.samples, args.conditioning, args.temporal_lam, args.warm_start, args.seed, args.fold,
                          args.lr_decay, args.counts_weight, args.delta_loss, args.oversample_diff)


def add_model_args(parser):
    """--samples, --conditioning, --lambda, --warm-start, --seed, --fold, --lr-decay, --counts-weight, --delta-loss,
    --oversample-diff:
    everything make_model_tag() needs."""
    parser.add_argument('--samples', nargs='+', required=True,
                        help='sample names in chronological order (one task each)')
    parser.add_argument('--conditioning', choices=CONDITIONING_MODES, default='heads')
    parser.add_argument('--lambda', dest='temporal_lam', type=float, default=0.0)
    parser.add_argument('--warm-start', action='store_true',
                        help='initialise from the trained λ=0 heads model of the same samples and seed (FiLM: trunk + mean head; heads: all weights, as a control)')
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED,
                        help=f'training seed (weight init, data order); default {DEFAULT_SEED}')
    parser.add_argument('--fold', type=int, default=DEFAULT_FOLD,
                        help=f'chromosome split data/v1l23/splits/fold_<N>.json; default {DEFAULT_FOLD}')
    parser.add_argument('--lr-decay', action='store_true',
                        help='halve the learning rate when val loss stalls (plan 11 tier B); warm start still '
                             'loads the heads model trained without it')
    parser.add_argument('--counts-weight', type=float, default=DEFAULT_COUNTS_WEIGHT,
                        help=f'counts loss weight (default {DEFAULT_COUNTS_WEIGHT}; plan 11 C1); warm start still loads '
                             'the heads model trained with the default')
    parser.add_argument('--delta-loss', type=float, default=0.0,
                        help='weight mu of the difference loss: MSE of predicted vs observed log-count differences '
                             'between adjacent timepoints, on peaks only (plan 11 C1); default 0 (off)')
    parser.add_argument('--oversample-diff', type=int, default=1,
                        help='draw the top 25%% most differential training peaks this many times per epoch '
                             '(plan 11 C1); default 1 (off)')
    return parser


def register_custom_objects():
    get_custom_objects().update({"multinomial_nll": multinomial_nll, "tf": tf, **FILM_CUSTOM_OBJECTS})


def load_multitask_model(model_h5):
    if not os.path.exists(model_h5):
        raise FileNotFoundError(f"Model not found: {model_h5}")
    register_custom_objects()
    return load_model(model_h5, compile=False)
