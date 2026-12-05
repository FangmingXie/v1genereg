import argparse
import os
import json
import types
import numpy as np
import pandas as pd
import tensorflow.keras.callbacks as tfcallbacks

from multitask_common import splits_file, tag_from_args, make_model_tag, add_model_args, load_multitask_model, MODELS_DIR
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
BIAS       = os.path.join(PROJECT_ROOT, "data/v1l23/bias_models/bias_model_l23/models/l23_bias.h5")

# ---------------------------------------------------------------------------
# Model / training hyperparameters (matched to single-task P6a/P21a runs)
# ---------------------------------------------------------------------------
MODEL_PARAMS = {
    'filters':               512,
    'n_dil_layers':          8,
    'counts_loss_weight':    None,      # set from --counts-weight (multitask_common.DEFAULT_COUNTS_WEIGHT by default)
    'bias_model_path':       BIAS,
    'inputlen':              2114,
    'outputlen':             1000,
}

TRAIN_PARAMS = types.SimpleNamespace(
    seed=None,          # set from --seed (multitask_common.DEFAULT_SEED by default)
    learning_rate=0.001,
    epochs=50,
    early_stop=5,
    batch_size=64,
)

# --lr-decay: ReduceLROnPlateau on val loss
LR_DECAY_FACTOR   = 0.5
LR_DECAY_PATIENCE = 2
LR_MIN            = 1e-5

# Warm start (FiLM modes): fine-tune from the trained λ=0 heads model instead of training from scratch
WARM_START_EPOCHS     = 5
WARM_START_EARLY_STOP = 2

MAX_JITTER            = 500
NEGATIVE_SAMPLING_RATIO = 0.1
OVERSAMPLE_TOP_FRAC     = 0.25  # --oversample-diff: share of training peaks, by adjacent |delta log counts|, drawn more often

NARROWPEAK_SCHEMA = ["chr", "start", "end", "1", "2", "3", "4", "5", "6", "summit"]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_args():
    p = add_model_args(argparse.ArgumentParser())
    p.add_argument('--embed-dim', type=int, default=8, help='condition embedding size (FiLM modes)')
    p.add_argument('--epochs', type=int, default=None,
                   help=f'max epochs (default {TRAIN_PARAMS.epochs}; {WARM_START_EPOCHS} with --warm-start); '
                        'with --resume: number of additional epochs (required)')
    p.add_argument('--early-stop', type=int, default=None,
                   help=f'early-stopping patience (default {TRAIN_PARAMS.early_stop}; {WARM_START_EARLY_STOP} with --warm-start)')
    p.add_argument('--resume', action='store_true',
                   help="continue this run from its best checkpoint (weights only; Adam state restarts)")
    args = p.parse_args()
    if args.warm_start and args.temporal_lam > 0.0:
        raise ValueError("--warm-start continues from the λ=0 heads model; it cannot be combined with --lambda")
    if args.resume and args.epochs is None:
        raise ValueError("--resume needs --epochs (number of additional epochs)")
    return args


def resume_state(log_file, params_json, model_params, samples):
    """Epochs already run and best val_loss so far, from the run's CSV log; checks the saved params match."""
    for f in [log_file, params_json]:
        if not os.path.exists(f):
            raise FileNotFoundError(f"--resume: missing {f}")
    saved = json.load(open(params_json))
    for k in ['conditioning', 'embed_dim', 'filters', 'n_dil_layers', 'inputlen', 'outputlen', 'temporal_reg_lambda']:
        if saved[k] != model_params[k]:
            raise ValueError(f"--resume: {k}={model_params[k]!r} but the run was trained with {saved[k]!r}")
    if saved['samples'] != samples:
        raise ValueError(f"--resume: samples {samples} but the run was trained with {saved['samples']}")
    log = pd.read_csv(log_file)
    if log.empty:
        raise ValueError(f"--resume: {log_file} has no epochs")
    return saved, len(log), float(log['val_loss'].min())


def warm_start_from_heads(model, heads_h5, X, conditioning):
    """Initialise from a trained per-task-heads model.
    FiLM modes: copy the trunk and average the heads into the shared head; FiLM layers stay at identity,
                so every condition starts out predicting the mean of the old heads.
    heads:      copy every weight (continued-training control for the FiLM warm start)."""
    src = load_multitask_model(heads_h5).get_layer('model_wo_bias')
    dst = model.get_layer('model_wo_bias')
    if conditioning == 'heads':
        dst.set_weights(src.get_weights())
        what = "all weights copied"
    else:
        n_dil = int(MODEL_PARAMS['n_dil_layers'])
        trunk = ['wo_bias_bpnet_1st_conv'] + [f'wo_bias_bpnet_{i}conv' for i in range(1, n_dil + 1)]
        heads = ['wo_bias_bpnet_prof_out_precrop', 'wo_bias_bpnet_logcount_predictions']
        for name in trunk:
            dst.get_layer(name).set_weights(src.get_layer(name).get_weights())
        for name in heads:
            kernel, bias = src.get_layer(name).get_weights()
            dst.get_layer(name).set_weights([kernel.mean(axis=-1, keepdims=True), bias.mean(axis=-1, keepdims=True)])
        what = "every condition = mean of heads"

    # Expected outputs: identical to the source (heads), or the mean of its heads for every condition (FiLM).
    src_prof, src_counts = src.predict(X)
    dst_prof, dst_counts = dst.predict(X)
    if conditioning != 'heads':
        src_prof = src_prof.mean(axis=-1, keepdims=True)
        src_counts = src_counts.mean(axis=-1, keepdims=True)
    # Tolerance 1e-3 relative: on Ampere/Ada GPUs TF runs matmuls in TF32 by default (~1e-4 relative error
    # measured on the counts head); on CPU the copy is exact to ~1e-6. A wrong copy gives errors of order 1.
    for name, d, s_ in [('profile', dst_prof, src_prof), ('counts', dst_counts, src_counts)]:
        err = np.abs(d - s_).max() / np.abs(s_).max()
        if err > 1e-3:
            raise RuntimeError(f"Warm start check failed: {name} differs from expected by {err:.2e} (relative)")
    print(f"Warm start from {heads_h5}: {what} (checked on {len(X)} sequences)")


def save_condition_embeddings(model, samples, tsv_file):
    emb = model.get_layer('model_wo_bias').get_layer('wo_bias_condition_embedding').get_weights()[0]
    assert emb.shape[0] == len(samples), (emb.shape, samples)
    df = pd.DataFrame(emb, index=samples, columns=[f'dim{k}' for k in range(emb.shape[1])])
    df.to_csv(tsv_file, sep='\t')


def load_regions(bed_file, mode, splits):
    df = pd.read_csv(bed_file, header=None, sep='\t', names=NARROWPEAK_SCHEMA)
    return df[df['chr'].isin(splits[mode])]


def make_generator(peak_regions, nonpeak_regions, mode, bw_files, delta_pairs, oversample_diff=1):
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
        delta_pairs=delta_pairs,
        oversample_diff=oversample_diff,
        oversample_top_frac=OVERSAMPLE_TOP_FRAC,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    SPLITS = splits_file(args.fold)
    MODEL_TAG = tag_from_args(args)
    BW_FILES  = [os.path.join(MODELS_DIR, s, "auxiliary/data_unstranded.bw") for s in args.samples]
    OUTDIR    = os.path.join(MODELS_DIR, MODEL_TAG)
    PARAMS_JSON    = os.path.join(OUTDIR, 'models', 'model_params.json')
    EMBEDDINGS_TSV = os.path.join(OUTDIR, 'models', 'condition_embeddings.tsv')
    NUM_TASKS = len(BW_FILES)

    # IMPORTANT: --samples must be in chronological order; adjacency is derived by index.
    adjacency = [(i, i + 1) for i in range(NUM_TASKS - 1)]
    MODEL_PARAMS['counts_loss_weight']  = args.counts_weight
    MODEL_PARAMS['delta_loss_weight']   = args.delta_loss
    MODEL_PARAMS['temporal_reg_lambda'] = args.temporal_lam
    MODEL_PARAMS['temporal_adjacency']  = adjacency
    MODEL_PARAMS['conditioning']        = args.conditioning
    MODEL_PARAMS['embed_dim']           = args.embed_dim

    TRAIN_PARAMS.seed = args.seed
    HEADS_H5 = os.path.join(MODELS_DIR, make_model_tag(args.samples, 'heads', 0.0, seed=args.seed, fold=args.fold),
                            'models/multitask_chrombpnet.h5')
    EARLY_STOP = args.early_stop if args.early_stop is not None else (WARM_START_EARLY_STOP if args.warm_start else TRAIN_PARAMS.early_stop)

    os.makedirs(os.path.join(OUTDIR, 'models'), exist_ok=True)
    output_prefix = os.path.join(OUTDIR, 'models', 'multitask_chrombpnet')

    if args.resume:
        saved, INITIAL_EPOCH, BEST_VAL = resume_state(output_prefix + '.log', PARAMS_JSON, MODEL_PARAMS, args.samples)
        EPOCHS = INITIAL_EPOCH + args.epochs
        run_record = {**saved, 'epochs': EPOCHS, 'early_stop': EARLY_STOP,
                      'resumes': saved.get('resumes', []) + [{'from_epoch': INITIAL_EPOCH, 'to_epoch': EPOCHS,
                                                             'early_stop': EARLY_STOP, 'best_val_loss': BEST_VAL}]}
        print(f"Resuming {MODEL_TAG} after epoch {INITIAL_EPOCH} (best val_loss {BEST_VAL:.2f}), up to epoch {EPOCHS}")
    else:
        INITIAL_EPOCH, BEST_VAL = 0, None
        EPOCHS = args.epochs if args.epochs is not None else (WARM_START_EPOCHS if args.warm_start else TRAIN_PARAMS.epochs)
        run_record = {**MODEL_PARAMS, 'samples': args.samples, 'seed': TRAIN_PARAMS.seed,
                      'epochs': EPOCHS, 'early_stop': EARLY_STOP,
                      'warm_start_from': HEADS_H5 if args.warm_start else None,
                      'lr_decay': ({'factor': LR_DECAY_FACTOR, 'patience': LR_DECAY_PATIENCE, 'min_lr': LR_MIN}
                                   if args.lr_decay else None)}
    with open(PARAMS_JSON, 'w') as f:
        json.dump(run_record, f, indent=2)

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

    delta_pairs = adjacency if args.delta_loss > 0.0 else []
    train_gen = make_generator(train_peaks, train_nonpeaks, 'train', BW_FILES, delta_pairs, args.oversample_diff)
    valid_gen = make_generator(valid_peaks, valid_nonpeaks, 'valid', BW_FILES, delta_pairs)

    if args.warm_start and not args.resume:
        warm_start_from_heads(model, HEADS_H5, valid_gen[0][0], args.conditioning)
    if args.resume:
        model.load_weights(output_prefix + '.h5')

    # Callbacks
    checkpointer = tfcallbacks.ModelCheckpoint(
        filepath=output_prefix + '.h5', monitor='val_loss', mode='min',
        verbose=1, save_best_only=True,
        initial_value_threshold=BEST_VAL,  # resume: only overwrite the checkpoint with a better epoch
    )
    earlystopper = tfcallbacks.EarlyStopping(
        monitor='val_loss', mode='min', patience=EARLY_STOP,
        verbose=1, restore_best_weights=True,
        baseline=BEST_VAL,  # resume: patience counts epochs without beating the best so far
    )
    csvlogger = tfcallbacks.CSVLogger(output_prefix + '.log', append=args.resume)
    callbacks = [checkpointer, earlystopper, csvlogger]
    if args.lr_decay:
        callbacks.append(tfcallbacks.ReduceLROnPlateau(
            monitor='val_loss', mode='min', factor=LR_DECAY_FACTOR, patience=LR_DECAY_PATIENCE,
            min_lr=LR_MIN, verbose=1))

    # Train
    model.fit(
        train_gen,
        validation_data=valid_gen,
        epochs=EPOCHS,
        initial_epoch=INITIAL_EPOCH,
        verbose=1,
        callbacks=callbacks,
    )

    # EarlyStopping restores the best weights only when it stops early. If all epochs run, the model ends on
    # the last epoch, so reload the best checkpoint (written by ModelCheckpoint) instead of saving over it.
    model.load_weights(output_prefix + '.h5')
    save_model_without_bias(model, output_prefix)
    if args.conditioning != 'heads':
        save_condition_embeddings(model, args.samples, EMBEDDINGS_TSV)

    print(f"Training complete. Model saved to {output_prefix}.h5")


if __name__ == '__main__':
    main()
