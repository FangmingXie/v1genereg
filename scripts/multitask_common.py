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

TAG_PREFIX = {'heads': 'multitask', 'film_all': 'multitask_filmall', 'film_output': 'multitask_filmout'}
assert set(TAG_PREFIX) == set(CONDITIONING_MODES)


def make_model_tag(samples, conditioning='heads', temporal_lam=0.0, warm_start=False):
    tag = TAG_PREFIX[conditioning] + "_" + "_".join(samples)
    if temporal_lam > 0.0:
        tag += f"_lam{temporal_lam:.2e}"
    if warm_start:
        tag += "_warm"
    return tag


def tag_from_args(args):
    return make_model_tag(args.samples, args.conditioning, args.temporal_lam, args.warm_start)


def add_model_args(parser):
    """--samples, --conditioning, --lambda, --warm-start: everything make_model_tag() needs."""
    parser.add_argument('--samples', nargs='+', required=True,
                        help='sample names in chronological order (one task each)')
    parser.add_argument('--conditioning', choices=CONDITIONING_MODES, default='heads')
    parser.add_argument('--lambda', dest='temporal_lam', type=float, default=0.0)
    parser.add_argument('--warm-start', action='store_true',
                        help='initialise from the trained λ=0 heads model of the same samples (FiLM: trunk + mean head; heads: all weights, as a control)')
    return parser


def register_custom_objects():
    get_custom_objects().update({"multinomial_nll": multinomial_nll, "tf": tf, **FILM_CUSTOM_OBJECTS})


def load_multitask_model(model_h5):
    if not os.path.exists(model_h5):
        raise FileNotFoundError(f"Model not found: {model_h5}")
    register_custom_objects()
    return load_model(model_h5, compile=False)
