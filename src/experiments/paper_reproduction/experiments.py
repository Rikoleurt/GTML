#!/usr/bin/env python
"""Experiment matrix for reproducing TOGL (Horn et al., ICLR 2022): Fig. 1, Tables 1-2.

Usage (from the repo root, inside the `togl` env):
    python repro/experiments.py list   --group fig1|table1|table2|all [--where local|cluster|all]
    python repro/experiments.py run    --group ... --where local --jobs 6
    python repro/experiments.py slurm  --group ... --where cluster > jobs.txt   (see repro/slurm_array.sh)

Each run writes repro/results/<run_id>.json; existing results are skipped, so
`run` is resumable. Settings follow the paper's Appendix D/E (Tables S5, S6):
  * GNN-4 baselines vs. GNN-3-TOGL-1 (TOGL replaces the 2nd layer: --depth 3 --togl_position 1)
  * TOGL uses dim-0 and dim-1 (cycle) features, 8 filtrations, filtration hidden dim 32,
    3 coordinate functions, residual + batch norm, shared filtration params, dropout 0.
  * The embedding function (DeepSet vs. coordinate functions) is a hyperparameter:
    both are run and the aggregator picks the one with the higher mean val accuracy.
  * LR schedule: halve on val-loss plateau, stop when lr < lr_min (Table S5).
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(REPO, 'repro', 'results')
PY = sys.executable

# Table S5 learning-rate schedules.
SCHED_LARGE = dict(lr=1e-3, min_lr=1e-5, lr_patience=10)   # MNIST, CIFAR-10, PATTERN, CLUSTER
SCHED_TU = dict(lr=7e-4, min_lr=1e-6, lr_patience=25)      # PROTEINS, ENZYMES, DD

# dataset -> (cli dataset name, extra args, schedule, batch size, repetitions, where)
# repetitions: list of (rep_label, args) -- folds for TU data, seeds for fixed-split data.
TU_FOLDS10 = [(f'fold{i}', dict(fold=i, training_seed=i)) for i in range(10)]
TU_FOLDS5 = [(f'fold{i}', dict(fold=i, training_seed=i)) for i in range(5)]  # n_splits=5 in data_utils
SEEDS4 = [(f'seed{i}', dict(training_seed=i)) for i in range(4)]
SYN_SEEDS = [(f'seed{i}', dict(seed=i, training_seed=i)) for i in range(5)]

DATASETS = {
    'DD':            ('DD', {}, SCHED_TU, 20, TU_FOLDS10, 'local'),
    'ENZYMES':       ('ENZYMES', {}, SCHED_TU, 20, TU_FOLDS10, 'local'),
    'PROTEINS_full': ('PROTEINS_full', {}, SCHED_TU, 20, TU_FOLDS10, 'local'),
    # Legacy (DGL) loader mislabels REDDIT-B ({-1,1} -> {0,2}) and drops degree
    # features; the non-legacy path is the one with IMDB/REDDIT degree handling.
    'IMDB-BINARY':   ('IMDB-BINARY', {'legacy': False}, SCHED_TU, 20, TU_FOLDS5, 'local'),
    'REDDIT-BINARY': ('REDDIT-BINARY', {'legacy': False}, SCHED_TU, 20, TU_FOLDS5, 'local'),
    'MNIST':         ('MNIST', {}, SCHED_LARGE, 128, SEEDS4, 'cluster'),
    'CIFAR10':       ('CIFAR10', {}, SCHED_LARGE, 128, SEEDS4, 'cluster'),
    'PATTERN':       ('PATTERN', {}, SCHED_LARGE, 128, SEEDS4, 'cluster'),
    'CLUSTER':       ('CLUSTER', {}, SCHED_LARGE, 128, SEEDS4, 'cluster'),
    'MOLHIV':        ('MOLHIV', {}, SCHED_LARGE, 128, SEEDS4, 'cluster'),
    'Cycles':        ('Cycles', {'min_cycle': 3}, SCHED_LARGE, 32, SYN_SEEDS, 'local'),
    'Necklaces':     ('Necklaces', {}, SCHED_LARGE, 32, SYN_SEEDS, 'local'),
}

BACKBONES = {'GCN': {}, 'GIN': {'GIN': True}, 'GAT': {'GAT': True}}
TOGL_ARGS = dict(dim1=True, num_filtrations=8, filtration_hidden=32, num_coord_funs=3,
                 residual_and_bn=True, share_filtration_parameters=True, togl_position=1)


def models_for_table():
    """(label, variant, model, args) for GNN-4 vs GNN-3-TOGL-1."""
    out = []
    for bb, bb_args in BACKBONES.items():
        out.append((f'{bb}-4', 'base', 'GNN', dict(depth=4, **bb_args)))
        for ds_flag, variant in [(True, 'deepset'), (False, 'coord')]:
            out.append((f'{bb}-3-TOGL-1', variant, 'TopoGNN',
                        dict(depth=3, deepset=ds_flag, **TOGL_ARGS, **bb_args)))
    return out


def make_run(group, ds_key, label, variant, model, margs, rep, rep_args, structural):
    cli_ds, ds_args, sched, bs, _, where = DATASETS[ds_key]
    args = dict(model=model, dataset=cli_ds, batch_size=bs, dropout_p=0.0,
                batch_norm=True, residual=True, **sched, **ds_args, **margs, **rep_args)
    if structural is not None:
        args['use_node_attributes'] = not structural
    run_id = f'{group}/{ds_key}/{label}/{variant}/{rep}'
    args['results_file'] = os.path.join(RESULTS, run_id + '.json')
    return dict(id=run_id, group=group, dataset=ds_key, label=label, variant=variant,
                rep=rep, where=where, args=args)


def build_runs():
    runs = []
    # Figure 1: GCN with k layers vs TOGL + (k-1) GCN layers, k = 1..8.
    for ds in ['Cycles', 'Necklaces']:
        for k in range(1, 9):
            for rep, ra in DATASETS[ds][4]:
                runs.append(make_run('fig1', ds, f'GCN-k{k}', 'base', 'GNN',
                                     dict(depth=k), rep, ra, None))
                for ds_flag, variant in [(True, 'deepset'), (False, 'coord')]:
                    runs.append(make_run('fig1', ds, f'GCN-TOGL-k{k}', variant, 'TopoGNN',
                                         dict(depth=k - 1, deepset=ds_flag, **TOGL_ARGS),
                                         rep, ra, None))
    # Table 1: structure-only (random node features). PATTERN keeps its original
    # features, which are random by construction (paper, Sec. 5.3).
    for ds in ['DD', 'ENZYMES', 'MNIST', 'PROTEINS_full', 'MOLHIV', 'PATTERN']:
        structural = False if ds == 'PATTERN' else True
        for label, variant, model, margs in models_for_table():
            for rep, ra in DATASETS[ds][4]:
                runs.append(make_run('table1', ds, label, variant, model, margs,
                                     rep, ra, structural))
    # Table 2: benchmark data with original node features.
    for ds in ['CIFAR10', 'DD', 'ENZYMES', 'MNIST', 'PROTEINS_full',
               'IMDB-BINARY', 'REDDIT-BINARY', 'CLUSTER']:
        for label, variant, model, margs in models_for_table():
            for rep, ra in DATASETS[ds][4]:
                runs.append(make_run('table2', ds, label, variant, model, margs,
                                     rep, ra, False))
    return runs


def cmd_of(run):
    parts = [PY, os.path.join(REPO, 'repro', 'run_one.py')]
    for k, v in run['args'].items():
        parts += [f'--{k}', str(v)]
    return parts


def select(runs, group, where):
    return [r for r in runs
            if (group == 'all' or r['group'] == group)
            and (where == 'all' or r['where'] == where)]


def run_local(runs, jobs, threads):
    todo = [r for r in runs if not os.path.exists(r['args']['results_file'])]
    # Cheap datasets first so partial results arrive early.
    order = ['Cycles', 'Necklaces', 'ENZYMES', 'PROTEINS_full', 'IMDB-BINARY', 'DD', 'REDDIT-BINARY']
    todo.sort(key=lambda r: (order.index(r['dataset']) if r['dataset'] in order else 99, r['id']))
    print(f'{len(runs) - len(todo)} done, {len(todo)} to run, {jobs} parallel', flush=True)
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
               WANDB_MODE='disabled', PYTHONWARNINGS='ignore')
    logdir = os.path.join(REPO, 'repro', 'logs')

    def one(r):
        log = os.path.join(logdir, r['id'].replace('/', '__') + '.log')
        os.makedirs(logdir, exist_ok=True)
        t = time.time()
        with open(log, 'w') as f:
            rc = subprocess.call(cmd_of(r), stdout=f, stderr=subprocess.STDOUT, cwd=REPO, env=env)
        return r, rc, time.time() - t

    n_ok = n_fail = 0
    with ThreadPoolExecutor(jobs) as ex:
        for fut in as_completed([ex.submit(one, r) for r in todo]):
            r, rc, dt = fut.result()
            n_ok += rc == 0
            n_fail += rc != 0
            status = 'ok ' if rc == 0 else f'FAIL({rc})'
            print(f'[{n_ok + n_fail}/{len(todo)}] {status} {dt / 60:6.1f} min  {r["id"]}', flush=True)
    if n_fail:
        raise SystemExit(f'{n_fail} training jobs failed. See repro/logs/.')
    print(f'finished: {n_ok} ok, {n_fail} failed (see repro/logs/)', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['list', 'run', 'slurm'])
    p.add_argument('--group', default='all', choices=['all', 'fig1', 'table1', 'table2'])
    p.add_argument('--where', default='all', choices=['all', 'local', 'cluster'])
    p.add_argument('--jobs', type=int, default=6)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--python', default=None, help='python path for slurm commands')
    a = p.parse_args()
    runs = select(build_runs(), a.group, a.where)
    if a.action == 'list':
        from collections import Counter
        done = sum(os.path.exists(r['args']['results_file']) for r in runs)
        for (g, d, w), n in sorted(Counter((r['group'], r['dataset'], r['where']) for r in runs).items()):
            print(f'{g:7s} {d:14s} {w:8s} {n:4d} runs')
        print(f'total {len(runs)} runs, {done} done')
    elif a.action == 'run':
        run_local(runs, a.jobs, a.threads)
    else:
        for r in runs:
            if not os.path.exists(r['args']['results_file']):
                c = [x.replace(REPO + os.sep, '') for x in cmd_of(r)]  # repo-relative
                c[0] = a.python or 'python'
                print(' '.join(shlex.quote(x) for x in c))
