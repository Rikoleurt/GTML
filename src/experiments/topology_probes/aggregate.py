#!/usr/bin/env python
"""Aggregate the probe runs -> repro/output/probe_results.{md,csv} and probe_results.png

    python repro/probe/aggregate.py
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
RES = os.path.join(REPO, 'repro', 'results', 'probe')
OUT = os.path.join(REPO, 'repro', 'output')

MODELS = [('GCN-4', 'base'), ('GCN-3-TOGL-1', 'deepset'), ('GCN-3-TOGL-1', 'static'),
          ('GIN-4', 'base'), ('GIN-3-TOGL-1', 'deepset')]
NAMES = {('GCN-4', 'base'): 'GCN-4', ('GCN-3-TOGL-1', 'deepset'): 'GCN-3-TOGL-1',
         ('GCN-3-TOGL-1', 'static'): 'GCN-3-TOGL-1 (static)', ('GIN-4', 'base'): 'GIN-4',
         ('GIN-3-TOGL-1', 'deepset'): 'GIN-3-TOGL-1'}
# categorical slots 1-5 of the dataviz reference palette, fixed order; style/marker = second encoding
STYLE = {'GCN-4': ('#2a78d6', '-', 'o'), 'GCN-3-TOGL-1': ('#eb6834', '-', 's'),
         'GCN-3-TOGL-1 (static)': ('#1baf7a', ':', 'D'), 'GIN-4': ('#eda100', '--', '^'),
         'GIN-3-TOGL-1': ('#e87ba4', '--', 'v')}
ORDER = ['REG3-COMP', 'CSL-SKIP', 'TOPO-4', 'TOPO-8', 'TOPO-16', 'TOPO-32',
         'METRIC-8', 'METRIC-16', 'METRIC-32', 'BOTTLENECK-8', 'BOTTLENECK-16', 'BOTTLENECK-32']


def load():
    out = defaultdict(dict)
    for f in glob.glob(os.path.join(RES, '*', '*', '*', '*.json')):
        ds, label, variant, seed = os.path.relpath(f, RES).split(os.sep)
        out[(ds, NAMES[(label, variant)])][seed[:-5]] = 100 * json.load(open(f))['test']['test_acc']
    return out


def summary(res):
    rows = []
    for ds in ORDER:
        r = {'dataset': ds}
        for m in NAMES.values():
            xs = list(res.get((ds, m), {}).values())
            r[m] = np.mean(xs) if xs else np.nan
            r[m + ' sd'] = np.std(xs) if xs else np.nan
            r[m + ' n'] = len(xs)
        r['Δ GCN: TOGL−GNN'] = r['GCN-3-TOGL-1'] - r['GCN-4']
        r['Δ GCN: TOGL−static'] = r['GCN-3-TOGL-1'] - r['GCN-3-TOGL-1 (static)']
        r['Δ GIN: TOGL−GNN'] = r['GIN-3-TOGL-1'] - r['GIN-4']
        rows.append(r)
    return pd.DataFrame(rows)


def md(df):
    ms = list(NAMES.values())
    head = ['dataset'] + ms + ['Δ GCN: TOGL−GNN', 'Δ GCN: TOGL−static', 'Δ GIN: TOGL−GNN']
    lines = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    for _, r in df.iterrows():
        cells = [r.dataset]
        for m in ms:
            miss = '' if r[m + ' n'] >= 3 else f' ({int(r[m + " n"])}/3)'
            cells.append('—' if np.isnan(r[m]) else f'{r[m]:.1f}±{r[m + " sd"]:.1f}{miss}')
        cells += ['—' if np.isnan(r[c]) else f'{r[c]:+.1f}' for c in head[-3:]]
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def plot(res, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': '#b5b4b0', 'axes.labelcolor': '#3d3d3a',
                         'xtick.color': '#6b6a66', 'ytick.color': '#6b6a66'})
    panels = [('TOPO', [4, 8, 16, 32], 'cycle length r', 'Long-range, topological\none 2r-cycle vs two r-cycles'),
              ('METRIC', [8, 16, 32], 'cycle half-length r', 'Long-range, metric\nmarks at distance r vs r/2'),
              ('BOTTLENECK', [8, 16, 32], 'cluster size c', 'Bottleneck (β₀ also differs)\n2-edge bottleneck vs disconnected')]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.9), gridspec_kw={'width_ratios': [1, 1, 1, 1.15]})
    for ax, (fam, xs, xl, title) in zip(axes, panels):
        for m in NAMES.values():
            c, ls, mk = STYLE[m]
            ys = [res.get((f'{fam}-{x}', m), {}) for x in xs]
            mu = [np.mean(list(y.values())) if y else np.nan for y in ys]
            sd = [np.std(list(y.values())) if y else np.nan for y in ys]
            ax.errorbar(xs, mu, yerr=sd, color=c, ls=ls, marker=mk, ms=6, lw=2, capsize=3, label=m,
                        mec='white', mew=1)
        ax.set_xscale('log', base=2)
        ax.set_xticks(xs)
        ax.set_xticklabels(xs)
        ax.set_xlabel(xl)
        ax.set_title(title, fontsize=9.5, loc='left')
        ax.axhline(50, color='#8a8984', lw=1, ls=(0, (2, 2)))
        ax.set_ylim(35, 104)
        ax.grid(axis='y', color='#e4e3df', lw=0.8)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Test accuracy (%)')
    # symmetric data sets: grouped bars
    ax = axes[3]
    dss = ['REG3-COMP', 'CSL-SKIP']
    w = 0.16
    for i, m in enumerate(NAMES.values()):
        c, _, _ = STYLE[m]
        mu = [np.mean(list(res.get((d, m), {0: np.nan}).values())) for d in dss]
        sd = [np.std(list(res.get((d, m), {0: np.nan}).values())) for d in dss]
        ax.bar(np.arange(2) + (i - 2) * w, mu, w - 0.02, yerr=sd, color=c, capsize=2,
               error_kw={'lw': 1, 'ecolor': '#6b6a66'})
    ax.set_xticks(range(2))
    ax.set_xticklabels(['REG3-COMP\n(β₀ differs)', 'CSL-SKIP\n(Betti identical)'])
    ax.set_title('Symmetric (regular) graphs', fontsize=9.5, loc='left')
    ax.axhline(50, color='#8a8984', lw=1, ls=(0, (2, 2)))
    ax.set_ylim(35, 104)
    ax.grid(axis='y', color='#e4e3df', lw=0.8)
    ax.spines[['top', 'right']].set_visible(False)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=160)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Aggregate topology probe results.')
    parser.add_argument('--results', default=RES, help='Directory containing per-run probe JSON files.')
    parser.add_argument('--output', default=OUT, help='Directory for aggregated CSV, Markdown and plot.')
    args = parser.parse_args()
    RES, OUT = args.results, args.output
    os.makedirs(OUT, exist_ok=True)
    res = load()
    df = summary(res)
    df.to_csv(os.path.join(OUT, 'probe_results.csv'), index=False)
    text = '\n'.join(['### Probe experiments — test accuracy (%), mean ± sd over 3 seeds; chance = 50', '',
                      md(df), ''])
    with open(os.path.join(OUT, 'probe_results.md'), 'w') as f:
        f.write(text)
    plot(res, os.path.join(OUT, 'probe_results.png'))
    print(text)
