#!/usr/bin/env python
"""Run matrix for the TOGL probe experiments (see gen_data.py for the data sets).

    python repro/probe/experiments.py list
    python repro/probe/experiments.py run --jobs 7          # resumable: skips finished runs

Results: repro/results/probe/<dataset>/<model>/<variant>/seed<i>.json
Run gen_data.py first (it also builds the PyG caches; never let parallel jobs build them).
Settings follow Figure 1 / Table 1 of the reproduction (repro/experiments.py): batch 32,
LR 1e-3 -> 1e-5 (patience 10, stop at min LR), hidden 146, TOGL with dim-0 + dim-1, 8 filtrations,
filtration hidden 32, TOGL at position 1. Differences: DeepSet embedding only, 3 seeds, and
max_epochs 300 to bound the run time.
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from gen_data import FAMILIES  # noqa: E402

RESULTS = os.path.join(REPO, 'repro', 'results', 'probe')
LOGS = os.path.join(REPO, 'repro', 'logs', 'probe')
SEEDS = [0, 1, 2]
COMMON = dict(batch_size=32, lr=1e-3, min_lr=1e-5, lr_patience=10, max_epochs=300,
              dropout_p=0.0, batch_norm=True, residual=True, hidden_dim=146)
TOGL = dict(dim1=True, num_filtrations=8, filtration_hidden=32, num_coord_funs=3,
            residual_and_bn=True, share_filtration_parameters=True, togl_position=1, deepset=True)
MODELS = [  # (label, variant, model class, args)
    ('GCN-4', 'base', 'GNN', dict(depth=4)),
    ('GCN-3-TOGL-1', 'deepset', 'TopoGNN', dict(depth=3, **TOGL)),
    ('GCN-3-TOGL-1', 'static', 'TopoGNN', dict(depth=3, fake=True, **TOGL)),
    ('GIN-4', 'base', 'GNN', dict(depth=4, GIN=True)),
    ('GIN-3-TOGL-1', 'deepset', 'TopoGNN', dict(depth=3, GIN=True, **TOGL)),
]


def build_runs():
    runs = []
    for ds in FAMILIES:
        for label, variant, model, margs in MODELS:
            for s in SEEDS:
                rid = f'{ds}/{label}/{variant}/seed{s}'
                args = dict(model=model, dataset=ds, seed=s, training_seed=s, **COMMON, **margs,
                            results_file=os.path.join(RESULTS, rid + '.json'))
                runs.append(dict(id=rid, args=args))
    return runs


def done(run):
    return os.path.exists(run['args']['results_file'])


def cmd_of(run, python):
    c = [python, os.path.join(HERE, 'run_probe.py')]
    for k, v in run['args'].items():
        c += [f'--{k}', str(v)]
    return c


def execute(run, python, threads):
    os.makedirs(LOGS, exist_ok=True)
    log = os.path.join(LOGS, run['id'].replace('/', '__') + '.log')
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
               WANDB_MODE='disabled', PYTHONWARNINGS='ignore')
    t = time.time()
    with open(log, 'w') as fh:
        rc = subprocess.call(cmd_of(run, python), stdout=fh, stderr=subprocess.STDOUT, cwd=REPO, env=env)
    print(f'[{time.strftime("%H:%M:%S")}] {"ok " if rc == 0 else "ERR"} {run["id"]} '
          f'({time.time() - t:.0f}s)', flush=True)
    return rc


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['list', 'run'])
    p.add_argument('--jobs', type=int, default=7)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--python', default=sys.executable)
    a = p.parse_args()
    runs = build_runs()
    todo = [r for r in runs if not done(r)]
    print(f'{len(runs)} runs, {len(runs) - len(todo)} done, {len(todo)} to do', flush=True)
    if a.cmd == 'run':
        # biggest graphs first so the long runs do not end up alone at the tail
        size = lambda r: int(r['args']['dataset'].split('-')[-1]) if r['args']['dataset'][-1].isdigit() else 32
        todo.sort(key=lambda r: -size(r))
        with ThreadPoolExecutor(a.jobs) as ex:
            rcs = list(ex.map(lambda r: execute(r, a.python, a.threads), todo))
        print(f'finished: {rcs.count(0)} ok, {len(rcs) - rcs.count(0)} failed', flush=True)
        if any(rcs):
            raise SystemExit(1)
