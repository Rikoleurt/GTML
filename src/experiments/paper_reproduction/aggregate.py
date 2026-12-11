#!/usr/bin/env python
"""Aggregate repro/results/*.json into Figure 1 and Tables 1-2 (ours vs. paper).

    python repro/aggregate.py            # writes repro/output/{figure1.png,figure1.csv,tables.md}

For TOGL rows the embedding function (DeepSet vs. coordinate functions) is a
hyperparameter: per table cell we keep the variant with the higher mean
validation accuracy (paper, App. I), then report mean ± std of its test metric
over folds/seeds. Cells with missing runs are marked with (n/N).
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(REPO, 'repro', 'results')
OUT = os.path.join(REPO, 'repro', 'output')
EXPECTED = {'DD': 10, 'ENZYMES': 10, 'PROTEINS_full': 10, 'IMDB-BINARY': 5, 'REDDIT-BINARY': 5,
            'Cycles': 5, 'Necklaces': 5}  # others: 4 seeds

ROWS = ['GCN-4', 'GCN-3-TOGL-1', 'GIN-4', 'GIN-3-TOGL-1', 'GAT-4', 'GAT-3-TOGL-1']
T1_COLS = ['DD', 'ENZYMES', 'MNIST', 'PROTEINS_full', 'MOLHIV', 'PATTERN']
T2_COLS = ['CIFAR10', 'DD', 'ENZYMES', 'MNIST', 'PROTEINS_full', 'IMDB-BINARY', 'REDDIT-BINARY', 'CLUSTER']
PAPER_T1 = {
    'GCN-4':        ['68.0±3.6', '22.0±3.3', '76.2±0.5', '68.8±2.8', '66.4±1.8', '85.5±0.4'],
    'GCN-3-TOGL-1': ['75.1±2.1', '30.3±6.5', '84.8±0.4', '73.8±4.3', '69.4±1.8', '86.6±0.1'],
    'GIN-4':        ['75.6±2.8', '21.3±6.5', '83.4±0.9', '74.6±3.1', '68.7±0.9', '84.8±0.0'],
    'GIN-3-TOGL-1': ['76.2±2.4', '23.7±6.9', '84.4±1.1', '73.9±4.9', '65.1±6.2', '86.7±0.1'],
    'GAT-4':        ['63.3±3.7', '21.7±2.9', '63.2±10.4', '67.5±2.6', '51.8±5.6', '73.1±1.9'],
    'GAT-3-TOGL-1': ['75.7±2.1', '23.5±6.1', '77.2±10.5', '72.4±4.6', '68.6±1.7', '59.6±3.3'],
}
PAPER_T2 = {
    'GCN-4':        ['54.2±1.5', '72.8±4.1', '65.8±4.6', '90.0±0.3', '76.1±2.4', '68.6±4.9', '92.8±1.7', '57.0±0.9'],
    'GCN-3-TOGL-1': ['61.7±1.0', '73.2±4.7', '53.0±9.2', '95.5±0.2', '76.0±3.9', '72.0±2.3', '89.4±2.2', '60.4±0.2'],
    'GIN-4':        ['54.8±1.4', '70.8±3.8', '50.0±12.3', '96.1±0.3', '72.3±3.3', '72.8±2.5', '81.7±6.9', '58.5±0.1'],
    'GIN-3-TOGL-1': ['61.3±0.4', '75.2±4.2', '43.8±7.9', '96.1±0.1', '73.6±4.8', '74.2±4.2', '89.7±2.5', '60.4±0.2'],
    'GAT-4':        ['57.4±0.6', '71.1±3.1', '26.8±4.1', '94.1±0.3', '71.3±5.4', '73.2±4.1', '44.2±6.6', '56.6±0.4'],
    'GAT-3-TOGL-1': ['63.9±1.2', '73.7±2.9', '51.5±7.3', '95.9±0.3', '75.2±3.9', '70.8±8.0', '89.5±8.7', '58.4±3.7'],
}


def load_all():
    """{(group, dataset, label, variant): [result dicts]}"""
    out = defaultdict(list)
    for f in glob.glob(os.path.join(RES, '*', '*', '*', '*', '*.json')):
        group, ds, label, variant, _ = os.path.relpath(f, RES).split(os.sep)
        with open(f) as fh:
            out[(group, ds, label, variant)].append(json.load(fh))
    return out


def cell(res, group, ds, label, metric='test_acc'):
    """Pick variant by mean val acc, return (mean, std, n, chosen_variant) in %."""
    best = None
    for variant in ['base', 'deepset', 'coord']:
        runs = res.get((group, ds, label, variant))
        if not runs:
            continue
        val = np.mean([r['val']['val_acc'] for r in runs])
        if best is None or val > best[0]:
            best = (val, variant, runs)
    if best is None:
        return None
    _, variant, runs = best
    xs = 100 * np.array([r['test'][metric] for r in runs])
    return xs.mean(), xs.std(), len(runs), variant


def fmt(c, ds):
    if c is None:
        return '—'
    m, s, n, v = c
    exp = EXPECTED.get(ds, 4)
    tag = '' if v == 'base' else ('ᴰ' if v == 'deepset' else 'ᶜ')
    miss = '' if n >= exp else f' ({n}/{exp})'
    return f'{m:.1f}±{s:.1f}{tag}{miss}'


def table(res, group, cols, paper, title):
    lines = [f'### {title}', '',
             '| Method | ' + ' | '.join(cols) + ' |',
             '|---|' + '---|' * len(cols)]
    for row in ROWS:
        ours = [fmt(cell(res, group, ds, row, 'test_rocauc' if ds == 'MOLHIV' else 'test_acc'), ds)
                for ds in cols]
        lines.append(f'| **{row}** (ours) | ' + ' | '.join(ours) + ' |')
        lines.append(f'| {row} (paper) | ' + ' | '.join(paper[row]) + ' |')
    lines += ['', 'ᴰ = DeepSet embedding selected by validation accuracy, ᶜ = coordinate functions. '
              '(n/N) = only n of N folds/seeds finished. MOLHIV is ROC-AUC.', '']
    return '\n'.join(lines)


def figure1(res):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    base_f = os.path.join(RES, 'fig1_baselines.json')
    base = json.load(open(base_f)) if os.path.exists(base_f) else {}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    rows = ['dataset,method,k,mean,std,n,variant']
    colors = {'GCN': '#d62728', 'GCN-TOGL': '#1f77b4', 'WL': '#2ca02c', 'PH': '#9467bd'}
    for ax, ds in zip(axes, ['Cycles', 'Necklaces']):
        for method in ['GCN', 'GCN-TOGL']:
            ks, ms, ss = [], [], []
            for k in range(1, 9):
                c = cell(res, 'fig1', ds, f'{method}-k{k}')
                if c:
                    ks.append(k); ms.append(c[0]); ss.append(c[1])
                    rows.append(f'{ds},{method},{k},{c[0]:.2f},{c[1]:.2f},{c[2]},{c[3]}')
            if ks:
                ax.errorbar(ks, ms, yerr=ss, label=method, color=colors[method], capsize=3)
        wl = [(h, base[f'{ds}/WL-h{h}']) for h in range(1, 9) if f'{ds}/WL-h{h}' in base]
        if wl:
            ax.plot([h for h, _ in wl], [100 * v['mean'] for _, v in wl], label='WL', color=colors['WL'])
            rows += [f'{ds},WL,{h},{100 * v["mean"]:.2f},{100 * v["std"]:.2f},10,' for h, v in wl]
        if f'{ds}/PH' in base:
            v = base[f'{ds}/PH']
            ax.plot(range(1, 9), [100 * v['mean']] * 8, label='PH', color=colors['PH'])
            rows.append(f'{ds},PH,all,{100 * v["mean"]:.2f},{100 * v["std"]:.2f},10,')
        ax.set_title(ds.upper())
        ax.set_xlabel('Number of layers/iterations')
        ax.set_ylim(20, 102)
        ax.grid(alpha=.3)
    axes[0].set_ylabel('Test accuracy (in %)')
    axes[1].legend(loc='lower right', ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'figure1.png'), dpi=160)
    with open(os.path.join(OUT, 'figure1.csv'), 'w') as f:
        f.write('\n'.join(rows) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default=RES, help='Directory containing the per-run JSON files.')
    parser.add_argument('--output', default=OUT, help='Destination for tables and figures.')
    args = parser.parse_args()
    RES, OUT = args.root, args.output
    os.makedirs(OUT, exist_ok=True)
    res = load_all()
    figure1(res)
    md = '\n'.join([
        table(res, 'table1', T1_COLS, PAPER_T1, 'Table 1 — structure-based (uninformative node features)'),
        table(res, 'table2', T2_COLS, PAPER_T2, 'Table 2 — benchmark data sets (with node features)'),
    ])
    with open(os.path.join(OUT, 'tables.md'), 'w') as f:
        f.write(md)
    print(md)
    print(f'wrote {OUT}/figure1.png, figure1.csv, tables.md')
