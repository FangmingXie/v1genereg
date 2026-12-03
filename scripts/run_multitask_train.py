import argparse
import os
import json
import types
import numpy as np
import pandas as pd
import tensorflow.keras.callbacks as tfcallbacks

from multitask_common import make_model_tag, add_model_args, MODELS_DIR
from chrombpnet.training.models.chrombpnet_with_bias_model import (
    getModelGivenModelOptionsAndWeightInits, save_model_without_bias
)
from chrombpnet.training.data_generators.batchgen_generator import ChromBPNetBatchGenerator

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = "/data/qlyu/project/v1genereg"

GENOME     = os.path.join(PROJECT_ROOT, "data/v1l23/ref/mm10.fa")
CHROMSIZES = os.path.join(PROJECT_ROOT, "data/v1l23/ref/mm10.chrom.sizes")
PEAKS      = os.path.join(PROJECT_ROOT, "data/v1l23/peaks/peaks_no_blacklist_10col.bed")
NONPEAKS   = os.path.join(PROJECT_ROOT, "data/v1l23/peaks/output_negatives.bed")
SPLITS     = os.path.join(PROJECT_ROOT, "data/v1l23/splits/fold_0.json")
BIAS       = os.path.join(PROJECT_ROOT, "data/v1l23/bias_models/bias_model_l23/models/l23_bias.h5")

# ---------------------------------------------------------------------------
# Model / training hyperparameters (matched to single-task P6a/P21a runs)
# ---------------------------------------------------------------------------
MODEL_PARAMS = {
    'filters':               512,
    'n_dil_layers':          8,
    'counts_loss_weight':    7.1,
    'bias_model_path':       BIAS,
    'inputlen':              2114,
    'outputlen':             1000,
}

TRAIN_PARAMS = types.SimpleNamespace(
    seed=1234,
    learning_rate=0.001,
    epochs=50,
    early_stop=5,
    batch_size=64,
)

MAX_JITTER            = 500
NEGATIVE_SAMPLING_RATIO = 0.1

NARROWPEAK_SCHEMA = ["chr", "start", "end", "1", "2", "3", "4", "5", "6", "summit"]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_args():
    p = add_model_args(argparse.ArgumentParser())
    p.add_argument('--embed-dim', type=int, default=8, help='condition embedding size (FiLM modes)')
    return p.parse_args()


def save_condition_embeddings(model, samples, tsv_file):
    emb = model.get_layer('model_wo_bias').get_layer('wo_bias_condition_embedding').get_weights()[0]
    assert emb.shape[0] == len(samples), (emb.shape, samples)
    df = pd.DataFrame(emb, index=samples, columns=[f'dim{k}' for k in range(emb.shape[1])])
    df.to_csv(tsv_file, sep='\t')


def load_regions(bed_file, mode, splits):
    df = pd.read_csv(bed_file, header=None, sep='\t', names=NARROWPEAK_SCHEMA)
    return df[df['chr'].isin(splits[mode])]


def make_generator(peak_regions, nonpeak_regions, mode, bw_files):
    is_train = (mode == 'train')
    return ChromBPNetBatchGenerator(
        peak_regions=peak_regions,
        nonpeak_regions=nonpeak_regions,
        genome_fasta=GENOME,
        batch_size=TRAIN_PARAMS.batch_size,
        inputlen=int(MODEL_PARAMS['inputlen']),
        outputlen=int(MODEL_PARAMS['outputlen']),
        max_jitter=MAX_JITTER if is_train else 0,
        negative_sampling_ratio=NEGATIVE_SAMPLING_RATIO if is_train else 1.0,
        cts_bw_files=bw_files,
        add_revcomp=is_train,
        return_coords=False,
        shuffle_at_epoch_start=is_train,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    MODEL_TAG = make_model_tag(args.samples, args.conditioning, args.temporal_lam)
    BW_FILES  = [os.path.join(MODELS_DIR, s, "auxiliary/data_unstranded.bw") for s in args.samples]
    OUTDIR    = os.path.join(MODELS_DIR, MODEL_TAG)
    PARAMS_JSON    = os.path.join(OUTDIR, 'models', 'model_params.json')
    EMBEDDINGS_TSV = os.path.join(OUTDIR, 'models', 'condition_embeddings.tsv')
    NUM_TASKS = len(BW_FILES)

    # IMPORTANT: --samples must be in chronological order; adjacency is derived by index.
    adjacency = [(i, i + 1) for i in range(NUM_TASKS - 1)]
    MODEL_PARAMS['temporal_reg_lambda'] = args.temporal_lam
    MODEL_PARAMS['temporal_adjacency']  = adjacency
    MODEL_PARAMS['conditioning']        = args.conditioning
    MODEL_PARAMS['embed_dim']           = args.embed_dim

    os.makedirs(os.path.join(OUTDIR, 'models'), exist_ok=True)
    output_prefix = os.path.join(OUTDIR, 'models', 'multitask_chrombpnet')

    with open(PARAMS_JSON, 'w') as f:
        json.dump({**MODEL_PARAMS, 'samples': args.samples, 'seed': TRAIN_PARAMS.seed}, f, indent=2)

    splits = json.load(open(SPLITS))

    # Build model
    model = getModelGivenModelOptionsAndWeightInits(TRAIN_PARAMS, MODEL_PARAMS, num_tasks=NUM_TASKS)
    model.summary()

    # Load regions
    train_peaks    = load_regions(PEAKS,    'train', splits)
    train_nonpeaks = load_regions(NONPEAKS, 'train', splits)
    valid_peaks    = load_regions(PEAKS,    'valid', splits)
    valid_nonpeaks = load_regions(NONPEAKS, 'valid', splits)

    # Subsample validation nonpeaks to match training ratio
    n_valid_nonpeaks = int(NEGATIVE_SAMPLING_RATIO * valid_peaks.shape[0])
    valid_nonpeaks = valid_nonpeaks.sample(n=n_valid_nonpeaks, replace=False,
                                           random_state=TRAIN_PARAMS.seed)

    train_gen = make_generator(train_peaks, train_nonpeaks, 'train', BW_FILES)
    valid_gen = make_generator(valid_peaks, valid_nonpeaks, 'valid', BW_FILES)

    # Callbacks
    checkpointer = tfcallbacks.ModelCheckpoint(
        filepath=output_prefix + '.h5', monitor='val_loss', mode='min',
        verbose=1, save_best_only=True
    )
    earlystopper = tfcallbacks.EarlyStopping(
        monitor='val_loss', mode='min', patience=TRAIN_PARAMS.early_stop,
        verbose=1, restore_best_weights=True
    )
    csvlogger = tfcallbacks.CSVLogger(output_prefix + '.log', append=False)

    # Train
    model.fit(
        train_gen,
        validation_data=valid_gen,
        epochs=TRAIN_PARAMS.epochs,
        verbose=1,
        callbacks=[checkpointer, earlystopper, csvlogger],
    )

    model.save(output_prefix + '.h5')
    save_model_without_bias(model, output_prefix)
    if args.conditioning != 'heads':
        save_condition_embeddings(model, args.samples, EMBEDDINGS_TSV)

    print(f"Training complete. Model saved to {output_prefix}.h5")


if __name__ == '__main__':
    main()
