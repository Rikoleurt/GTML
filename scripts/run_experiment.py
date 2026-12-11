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
TARGETS = ('paper-figures', 'benchmark-summary', 'probe-figures', 'paper-reproduction',
           'benchmark-structure', 'dataset-comparisons', 'topology-probes',
           'oversquashing', 'node-classification')


def run(*args, python=sys.executable, cwd=ROOT):
    subprocess.run([python, *args], check=True, cwd=cwd, env=PROJECT_ENV)


def check_togl():
    """Check the interpreter and native imports before creating run outputs."""
    checkout = Path(os.environ.get('TOGL_ROOT', ROOT.parent / 'TOGL')).resolve()
    local_python = ROOT / '.venv-togl/bin/python'
    python = os.environ.get('TOGL_PYTHON') or (str(local_python) if local_python.exists() else 'python3.8')
    hint = ('On macOS, run make setup-togl. For an existing installation, set '
            'TOGL_ROOT and TOGL_PYTHON as described in the setup guide.')
    if not (checkout / 'topognn/train_model.py').is_file():
        raise SystemExit(f'Missing historical TOGL code in {checkout}. {hint}')
    executable = shutil.which(python)
    if executable is None:
        raise SystemExit(f'The historical Python interpreter {python} is unavailable. {hint}')
    executable = os.path.abspath(executable)
    check = (
        "import sys, torch, torch_geometric; "
        "assert sys.version_info[:2] == (3, 8), sys.version; "
        "assert torch.__version__.split('+')[0] == '1.8.1', torch.__version__; "
        "assert torch_geometric.__version__ == '1.6.3', torch_geometric.__version__; "
        "import topognn.train_model, dgl, ogb, igraph; "
        "from torch_persistent_homology.persistent_homology_cpu "
        "import compute_persistence_homology_batched_mt"
    )
    try:
        run('-c', check, python=executable, cwd=checkout)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f'Historical TOGL environment check failed for {executable}. {hint}') from exc
    return checkout, executable


def legacy_layout(output, target, checkout):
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
    # A real package directory keeps topognn.DATA_DIR relative to this workspace.
    shutil.copytree(checkout / 'topognn', work / 'topognn')
    if target == 'topology-probes':
        (work / 'data' / 'SYNTHETIC').mkdir(parents=True)
        (work / 'data' / 'rook').symlink_to(checkout / 'data' / 'rook')
    else:
        (work / 'data').symlink_to(checkout / 'data')
    return work


def extract_scores(raw, include_histories=False):
    with ZipFile(REFERENCE) as archive:
        for name in archive.namelist():
            if include_histories or name.endswith('.json'):
                archive.extract(name, raw)


def historical(target, output, environment):
    raw = output / 'raw'
    raw.mkdir()
    if target == 'benchmark-structure':
        extract_scores(raw)
    checkout, python = environment
    work = legacy_layout(output, target, checkout)

    def legacy(script, *args):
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
    parser.add_argument('target', choices=(*TARGETS, 'check-togl'))
    target = parser.parse_args().target
    environment = None
    if target in ('check-togl', 'paper-reproduction', 'benchmark-structure', 'topology-probes'):
        environment = check_togl()
        if target == 'check-togl':
            print(f'TOGL environment ready. Checkout: {environment[0]}. Python: {environment[1]}.')
            return
    folder_name = {
        'paper-figures': 'paper_reproduction',
        'benchmark-summary': 'benchmark_structure',
        'probe-figures': 'topology_probes',
    }
    experiment_name = folder_name.get(target, target.replace('-', '_'))
    folder = EXPERIMENTS / experiment_name
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output = ROOT / 'results' / experiment_name / stamp
    output.mkdir(parents=True)
    print(f'Results: {output}', flush=True)
    data = Path(os.environ.get('GTML_DATA', ROOT / 'src/data')).resolve()
    if target == 'paper-figures':
        raw = output / 'raw'
        extract_scores(raw, include_histories=True)
        paper_figures(raw, output)
    elif target == 'benchmark-summary':
        raw = output / 'raw'
        extract_scores(raw)
        shutil.copy2(folder / 'results/reference/graph_stats.csv', output)
        run(folder / 'graph_stats.py', '--reuse', '--results', raw, '--output', output)
    elif target == 'probe-figures':
        raw = output / 'raw'
        with ZipFile(folder / 'results/reference/metrics.zip') as archive:
            archive.extractall(raw)
        run(folder / 'aggregate.py', '--results', raw, '--output', output)
    elif target == 'node-classification':
        if 'GTML_DATA' not in os.environ:
            data = output / 'inputs'
            with ZipFile(folder / 'inputs/pilot-splits.zip') as archive:
                archive.extractall(data)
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
        historical(target, output, environment)


if __name__ == '__main__':
    main()
