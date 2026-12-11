"""Run a published GTML protocol from the repository root."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / 'src' / 'experiments'
PAPER = EXPERIMENTS / 'paper_reproduction'
REFERENCE = PAPER / 'results' / 'reference' / 'metrics.zip'
PROJECT_ENV = dict(os.environ, PYTHONPATH=os.pathsep.join(
    [str(ROOT / 'src'), str(ROOT), os.environ.get('PYTHONPATH', '')]))
TARGETS = ('paper-figures', 'paper-reproduction', 'benchmark-structure',
           'dataset-comparisons', 'topology-probes', 'oversquashing', 'node-classification')


def run(*args, python=sys.executable, cwd=ROOT):
    subprocess.run([python, *args], check=True, cwd=cwd, env=PROJECT_ENV)


def legacy_layout(output, target):
    """Expose the original TOGL checkout layout to the historical scripts."""
    work = output / 'workspace'
    repro = work / 'repro'
    probe = repro / 'probe'
    probe.mkdir(parents=True)
    for source in [*PAPER.glob('*.py'), *PAPER.glob('*.sh')]:
        shutil.copy2(source, repro / source.name)
    for source in (EXPERIMENTS / 'topology_probes').glob('*.py'):
        shutil.copy2(source, probe / source.name)
    stats = EXPERIMENTS / 'benchmark_structure'
    shutil.copy2(stats / 'graph_stats.py', repro)
    shutil.copy2(stats / 'oversquash_stats.py', probe)
    (repro / 'results').symlink_to(output / 'raw')
    summary = output / 'summary'
    summary.mkdir()
    (repro / 'output').symlink_to(summary)
    checkout = Path(os.environ.get('TOGL_ROOT', ROOT.parent / 'TOGL')).resolve()
    if not (checkout / 'topognn').is_dir():
        raise SystemExit('Prepare the historical checkout and set TOGL_ROOT as described in the README.')
    # A real package directory keeps topognn.DATA_DIR relative to this workspace.
    shutil.copytree(checkout / 'topognn', work / 'topognn')
    if target == 'topology-probes':
        (work / 'data' / 'SYNTHETIC').mkdir(parents=True)
        (work / 'data' / 'rook').symlink_to(checkout / 'data' / 'rook')
    else:
        (work / 'data').symlink_to(checkout / 'data')
    return work


def historical(target, output):
    raw = output / 'raw'
    raw.mkdir()
    if target in ('paper-figures', 'benchmark-structure'):
        with ZipFile(REFERENCE) as archive:
            for name in archive.namelist():
                if target == 'paper-figures' or name.endswith('.json'):
                    archive.extract(name, raw)

    if target == 'paper-figures':
        paper_figures(raw, output)
        return
    work = legacy_layout(output, target)

    def legacy(script, *args):
        python = os.environ.get('TOGL_PYTHON', 'python3.8')
        run(work / 'repro' / script, *args, python=python, cwd=work)

    if target == 'benchmark-structure':
        legacy('graph_stats.py')
        legacy('probe/oversquash_stats.py')
    elif target == 'topology-probes':
        legacy('probe/gen_data.py')
        legacy('probe/experiments.py', 'run', '--jobs', os.environ.get('JOBS', '1'))
        for script in ('aggregate', 'draw_examples', 'draw_verdicts', 'draw_datasets', 'draw_dataset_cards'):
            legacy('probe/' + script + '.py')
    else:
        legacy('prepare_data.py')
        legacy('experiments.py', 'run', '--jobs', os.environ.get('JOBS', '1'))
        legacy('fig1_baselines.py')
        paper_figures(raw, output)


def paper_figures(raw, output):
    run(PAPER / 'aggregate.py', '--root', raw, '--output', output)
    run(PAPER / 'plot_results.py', '--root', raw, '--output', output / 'plots')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', choices=TARGETS)
    target = parser.parse_args().target
    folder = PAPER if target == 'paper-figures' else EXPERIMENTS / target.replace('-', '_')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output = folder / 'results' / 'runs' / stamp
    output.mkdir(parents=True)
    print(f'Results: {output}', flush=True)
    data = Path(os.environ.get('GTML_DATA', ROOT / 'src/data')).resolve()
    if target == 'node-classification':
        run('-m', 'experiments.node_classification.train', '--data', data, '--output', output / 'training')
    elif target == 'oversquashing':
        module = 'experiments.oversquashing.'
        dataset = output / 'dataset'
        run('-m', module + 'generate_dataset', '--output', dataset)
        run('-m', module + 'graph_stats', '--data', dataset, '--output', output / 'stats')
        run('-m', module + 'train', '--data', dataset, '--output', output / 'training',
            '--task-interface', 'keyed', '--epochs', '100', '--warmup-epochs', '20',
            '--patience', '100', '--seeds', '0', '1', '2')
    elif target == 'dataset-comparisons':
        imdb = Path(os.environ.get('IMDB_ROOT', data))
        run(ROOT / 'src/graph_stats_imdb.py', '--data-root', data, '--imdb-root', imdb,
            '--output', output / 'IMDB')
        run(ROOT / 'src/graph_stats.py', '--data-root', data, '--output', output / 'REDDIT')
    else:
        historical(target, output)


if __name__ == '__main__':
    main()
