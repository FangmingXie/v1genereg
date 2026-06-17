import argparse
import os, sys, json, types, inspect
sys.path.insert(0, '/data/qlyu/code/chrombpnet_multitask')

from chrombpnet.helpers.generate_reports import make_html

PROJECT_ROOT = "/data/qlyu/project/v1genereg"


def make_model_tag(samples, temporal_lam):
    tag = "multitask_" + "_".join(samples)
    if temporal_lam > 0.0:
        tag += f"_lam{temporal_lam:.2e}"
    return tag


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--samples', nargs='+', required=True)
    p.add_argument('--lambda', dest='temporal_lam', type=float, default=0.0)
    return p.parse_args()


def main():
    args = parse_args()
    MODEL_TAG    = make_model_tag(args.samples, args.temporal_lam)
    OUTDIR       = os.path.join(PROJECT_ROOT, "data/v1l23/chrombpnet_models", MODEL_TAG)
    METRICS_JSON = os.path.join(OUTDIR, "evaluation/chrombpnet_metrics.json")
    NUM_TASKS    = len(args.samples)

    import chrombpnet.helpers.generate_reports.make_html as _mh
    src = inspect.getsource(_mh.qc_report)
    assert src.count('{}modisco_profile/') >= 2, (
        "make_html.py requires two patches in qc_report():\n"
        "  1. file open: 'evaluation/{}modisco_profile/motifs.html'.format(fpx)\n"
        "  2. image replace: .replace('./', './{}modisco_profile/'.format(fpx))\n"
        f"File: {inspect.getfile(_mh)}"
    )

    assert os.path.exists(METRICS_JSON), f"Missing: {METRICS_JSON}"

    combined = json.load(open(METRICS_JSON))
    for key in ['counts_metrics', 'profile_metrics']:
        for task_key in [f'task_{j}' for j in range(NUM_TASKS)]:
            assert task_key in combined[key], \
                f"METRICS_JSON missing '{key}.{task_key}' — run s09 first"

    for i in range(NUM_TASKS):
        per_task = {
            "counts_metrics":  {"peaks": combined["counts_metrics"][f"task_{i}"]},
            "profile_metrics": {"peaks": combined["profile_metrics"][f"task_{i}"]},
        }
        metrics_out = os.path.join(OUTDIR, f'evaluation/task_{i}_chrombpnet_metrics.json')
        with open(metrics_out, 'w') as f:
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
