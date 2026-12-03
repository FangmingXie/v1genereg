"""Helpers shared by the run_multitask_*.py scripts: model tags, CLI args, model loading."""
import os
import sys

CHROMBPNET_MT = '/data/qlyu/code/chrombpnet_multitask'
sys.path.insert(0, CHROMBPNET_MT)

import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import get_custom_objects
from chrombpnet.training.utils.losses import multinomial_nll
from chrombpnet.training.models.film_layers import CUSTOM_OBJECTS as FILM_CUSTOM_OBJECTS
from chrombpnet.training.models.chrombpnet_with_bias_model import CONDITIONING_MODES

PROJECT_ROOT = "/data/qlyu/project/v1genereg"
MODELS_DIR   = os.path.join(PROJECT_ROOT, "data/v1l23/chrombpnet_models")

TAG_PREFIX = {'heads': 'multitask', 'film_all': 'multitask_filmall', 'film_output': 'multitask_filmout'}
assert set(TAG_PREFIX) == set(CONDITIONING_MODES)


def make_model_tag(samples, conditioning='heads', temporal_lam=0.0):
    tag = TAG_PREFIX[conditioning] + "_" + "_".join(samples)
    if temporal_lam > 0.0:
        tag += f"_lam{temporal_lam:.2e}"
    return tag


def add_model_args(parser):
    """--samples, --conditioning, --lambda: everything make_model_tag() needs."""
    parser.add_argument('--samples', nargs='+', required=True,
                        help='sample names in chronological order (one task each)')
    parser.add_argument('--conditioning', choices=CONDITIONING_MODES, default='heads')
    parser.add_argument('--lambda', dest='temporal_lam', type=float, default=0.0)
    return parser


def register_custom_objects():
    get_custom_objects().update({"multinomial_nll": multinomial_nll, "tf": tf, **FILM_CUSTOM_OBJECTS})


def load_multitask_model(model_h5):
    if not os.path.exists(model_h5):
        raise FileNotFoundError(f"Model not found: {model_h5}")
    register_custom_objects()
    return load_model(model_h5, compile=False)
