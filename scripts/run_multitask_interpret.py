import argparse
import os, json, types, subprocess

from multitask_common import make_model_tag, add_model_args, register_custom_objects
import inspect
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import load_model, Model
from chrombpnet.training.models.chrombpnet_with_bias_model import build_single_task_nobias
from chrombpnet.evaluation.interpret import interpret
from chrombpnet.evaluation.marginal_footprints import marginal_footprinting
from chrombpnet.evaluation.modisco import convert_html_to_pdf
from chrombpnet.helpers.generate_reports import make_html
import chrombpnet.data
from chrombpnet.data import DefaultDataFile

PROJECT_ROOT    = "/data/qlyu/project/v1genereg"
GENOME          = os.path.join(PROJECT_ROOT, "data/v1l23/ref/mm10.fa")
PEAKS           = os.path.join(PROJECT_ROOT, "data/v1l23/peaks/peaks_no_blacklist_10col.bed")
NONPEAKS        = os.path.join(PROJECT_ROOT, "data/v1l23/peaks/output_negatives.bed")
SPLITS          = os.path.join(PROJECT_ROOT, "data/v1l23/splits/fold_0.json")
MEME_FILE = chrombpnet.data.get_default_data_path(DefaultDataFile.motifs_meme)
SUBSAMPLE_N     = 30000
BATCH_SIZE      = 64
OUTPUT_LEN      = 1000
TN5_MOTIFS      = [["tn5_1","GCACAGTACAGAGCTG"], ["tn5_2","GTGCACAGTTCTAGAGTGTGCAG"],
                   ["tn5_3","CCTCTACACTGTGCAGAA"], ["tn5_4","GCACAGTTCTAGACTGTGCAG"],
                   ["tn5_5","CTGCACAGTGTAGAGTTGTGC"]]


def parse_args():
    return add_model_args(argparse.ArgumentParser()).parse_args()


class SliceTask(tf.keras.layers.Layer):
    def __init__(self, task_idx, **kwargs):
        super().__init__(**kwargs)
        self.task_idx = task_idx

    def call(self, x):
        return x[..., self.task_idx]

    def get_config(self):
        return {**super().get_config(), 'task_idx': self.task_idx}


def main():
    args = parse_args()
    MODEL_TAG       = make_model_tag(args.samples, args.conditioning, args.temporal_lam)
    OUTDIR          = os.path.join(PROJECT_ROOT, "data/v1l23/chrombpnet_models", MODEL_TAG)
    MODEL_NOBIAS_H5 = os.path.join(OUTDIR, "models/multitask_chrombpnet_nobias.h5")
    PARAMS_JSON     = os.path.join(OUTDIR, "models/model_params.json")
    METRICS_JSON    = os.path.join(OUTDIR, "evaluation/chrombpnet_metrics.json")
    SUBSAMPLE_PEAKS = os.path.join(OUTDIR, "auxiliary/30K_subsample_peaks.bed")
    MOTIF_TSV       = os.path.join(OUTDIR, "auxiliary/motif_to_pwm.tsv")
    NUM_TASKS       = len(args.samples)

    # Verify make_html.py patch is applied
    import chrombpnet.helpers.generate_reports.make_html as _mh
    src = inspect.getsource(_mh.qc_report)
    assert src.count('{}modisco_profile/') >= 2, (
        "make_html.py requires two patches in qc_report():\n"
        "  1. file open: 'evaluation/{}modisco_profile/motifs.html'.format(fpx)\n"
        "  2. image replace: .replace('./', './{}modisco_profile/'.format(fpx))\n"
        f"File: {inspect.getfile(_mh)}"
    )

    for p in [GENOME, PEAKS, NONPEAKS, SPLITS, MODEL_NOBIAS_H5, METRICS_JSON] + \
             ([PARAMS_JSON] if args.conditioning != 'heads' else []):
        assert os.path.exists(p), f"Missing required input: {p}"
    os.makedirs(os.path.join(OUTDIR, 'models'), exist_ok=True)
    os.makedirs(os.path.join(OUTDIR, 'auxiliary/interpret_subsample'), exist_ok=True)
    os.makedirs(os.path.join(OUTDIR, 'evaluation'), exist_ok=True)

    # Step 1 — Build per-task models: profile [B, L], counts [B].
    #   heads: slice task i out of the multitask no-bias model.
    #   FiLM:  rebuild the no-bias model with condition i baked in (no batch tiling in the DeepSHAP graph).
    register_custom_objects()
    tf.keras.utils.get_custom_objects()['SliceTask'] = SliceTask
    if args.conditioning == 'heads':
        nobias = load_model(MODEL_NOBIAS_H5, compile=False)
    else:
        model_params = json.load(open(PARAMS_JSON))
        if model_params['conditioning'] != args.conditioning or model_params['samples'] != args.samples:
            raise ValueError(f"{PARAMS_JSON} does not match --conditioning/--samples: {model_params}")
    for i in range(NUM_TASKS):
        if args.conditioning == 'heads':
            profile_i = SliceTask(i, name=f'profile_task_{i}')(nobias.outputs[0])
            counts_i  = SliceTask(i, name=f'counts_task_{i}')(nobias.outputs[1])
            task_model = Model(inputs=nobias.inputs, outputs=[profile_i, counts_i])
        else:
            task_model = build_single_task_nobias(model_params, NUM_TASKS, i, MODEL_NOBIAS_H5)
        task_model_path = os.path.join(OUTDIR, f'models/task_{i}_nobias.h5')
        task_model.save(task_model_path)

        m = load_model(task_model_path, compile=False)
        assert m.outputs[0].shape[-1] == OUTPUT_LEN and len(m.outputs[1].shape) == 1, \
            f"Slice model task_{i} has unexpected output shapes: {[str(o.shape) for o in m.outputs]}"
        print(f"task {i} slice model verified: {[str(o.shape) for o in m.outputs]}")

    # Step 2 — Subsample peaks and write motif TSV
    peaks = pd.read_csv(PEAKS, sep='\t', header=None)
    sub = peaks.sample(min(SUBSAMPLE_N, len(peaks)), random_state=1234)
    sub.to_csv(SUBSAMPLE_PEAKS, sep='\t', header=False, index=False)
    pd.DataFrame(TN5_MOTIFS).to_csv(MOTIF_TSV, sep='\t', header=False, index=False)

    # Step 3 — Per-task interpretation loop
    for i in range(NUM_TASKS):
        task_model_path = os.path.join(OUTDIR, f'models/task_{i}_nobias.h5')
        scores_h5 = os.path.join(OUTDIR, f'auxiliary/interpret_subsample/task_{i}_chrombpnet_nobias.profile_scores.h5')
        if not os.path.exists(scores_h5):
            print(f"\n=== Task {i}: contribution scores ===")
            interpret.main(types.SimpleNamespace(
                genome=GENOME,
                regions=SUBSAMPLE_PEAKS,
                model_h5=task_model_path,
                output_prefix=os.path.join(OUTDIR, f'auxiliary/interpret_subsample/task_{i}_chrombpnet_nobias'),
                profile_or_counts=['profile'],
                debug_chr=None,
            ))
        else:
            print(f"\n=== Task {i}: contribution scores already exist, skipping ===")

        modisco_h5 = os.path.join(OUTDIR, f'auxiliary/interpret_subsample/task_{i}_modisco_results_profile_scores.h5')
        if not os.path.exists(modisco_h5):
            print(f"\n=== Task {i}: TF-MoDISco motifs ===")
            subprocess.run([
                'modisco', 'motifs',
                '-i', scores_h5,
                '-n', '50000',
                '-o', modisco_h5,
                '-w', '500',
            ], check=True)
        else:
            print(f"\n=== Task {i}: MoDISco results already exist, skipping ===")

        modisco_html = os.path.join(OUTDIR, f'evaluation/task_{i}_modisco_profile/motifs.html')
        if not os.path.exists(modisco_html):
            print(f"\n=== Task {i}: MoDISco report ===")
            subprocess.run([
                'modisco', 'report',
                '-i', modisco_h5,
                '-o', os.path.join(OUTDIR, f'evaluation/task_{i}_modisco_profile/'),
                '-m', MEME_FILE,
            ], check=True)
        else:
            print(f"\n=== Task {i}: MoDISco report already exists, skipping ===")

        print(f"\n=== Task {i}: marginal footprinting ===")

        # 3c. Marginal footprinting
        marginal_footprinting.main(types.SimpleNamespace(
            genome=GENOME,
            regions=NONPEAKS,
            chr_fold_path=SPLITS,
            model_h5=task_model_path,
            batch_size=BATCH_SIZE,
            output_prefix=os.path.join(OUTDIR, f'evaluation/task_{i}_chrombpnet_nobias'),
            motifs_to_pwm=MOTIF_TSV,
            ylim=None,
        ))
        os.rename(
            os.path.join(OUTDIR, f'evaluation/task_{i}_chrombpnet_nobias_footprints.h5'),
            os.path.join(OUTDIR, f'auxiliary/task_{i}_chrombpnet_nobias_footprints.h5'),
        )

        # 3d. Convert modisco HTML to PDF
        convert_html_to_pdf.main(
            os.path.join(OUTDIR, f'evaluation/task_{i}_modisco_profile/motifs.html'),
            os.path.join(OUTDIR, f'evaluation/task_{i}_chrombpnet_nobias_profile.pdf'),
        )

    # Step 4 — Per-task overall report
    combined = json.load(open(METRICS_JSON))
    for key in ['counts_metrics', 'profile_metrics']:
        for task_key in [f'task_{j}' for j in range(NUM_TASKS)]:
            assert task_key in combined[key], \
                f"METRICS_JSON missing '{key}.{task_key}' — run s09 first or check output format"

    for i in range(NUM_TASKS):
        per_task = {
            "counts_metrics":  {"peaks": combined["counts_metrics"][f"task_{i}"]},
            "profile_metrics": {"peaks": combined["profile_metrics"][f"task_{i}"]},
        }
        with open(os.path.join(OUTDIR, f'evaluation/task_{i}_chrombpnet_metrics.json'), 'w') as f:
            json.dump(per_task, f, indent=4)

        make_html.main(types.SimpleNamespace(
            input_dir=OUTDIR,
            data_type='ATAC',
            file_prefix=f'task_{i}',
            command='qc',
            html_prefix='./',
        ))
        print(f"task {i} report written")


if __name__ == '__main__':
    main()
