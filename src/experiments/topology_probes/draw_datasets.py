#!/usr/bin/env python
"""The four main probe data-set families: examples, results, and what each can / cannot tell us.

    python repro/probe/draw_datasets.py      -> repro/output/probe_datasets.png
Needs the generated data (gen_data.py) and repro/output/probe_results.csv (aggregate.py).
"""
import os
import textwrap

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from draw_examples import REPO, INK  # noqa: E402
from draw_verdicts import RES, panel_graphs, MUTED  # noqa: E402

SERIES = [('GCN-4', '#2a78d6', '-', 'o'), ('GCN-3-TOGL-1', '#eb6834', '-', 's'),
          ('GCN-3-TOGL-1 (static)', '#1baf7a', ':', 'D')]
LIMIT = '#b8471b'

ROWS = [
    dict(name='REG3-COMP', fam=None, title='REG3-COMP — components on regular graphs',
         labels=('one 3-regular graph', 'two disjoint 3-regular graphs'),
         what='Random 3-regular graphs with 16–32 nodes. Class 0 is one connected graph; class 1 is two '
              'disjoint graphs of half the size. Same n, m and degree in both classes.',
         sep='β₀ = 1 vs 2 (and so β₁ differs by 1).',
         lim=['Best case for TOGL: the label is exactly a Betti number and nothing else differs.',
              'β₀ and β₁ always change together (β₁ = m − n + β₀), so it cannot tell which dimension does the work.',
              'Random regular graphs have none of the motifs or features of real data.']),
    dict(name='TOPO-8', fam='TOPO', xs=[4, 8, 16, 32], xl='cycle length r',
         title='TOPO-r — cycles larger than the receptive field',
         labels=('one 2r-cycle', 'two r-cycles'),
         what='Class 0 is one ring of 2r nodes; class 1 is two rings of r nodes. r = 4, 8, 16, 32 (shown: r = 8).',
         sep='β₀ and β₁ = 1 vs 2. Within r − 1 hops every node sees a plain path in both classes.',
         lim=['Only two distinct graphs per data set (they differ only in node order and random features): '
              'no variation within a class.',
              'β₀ and β₁ again move together.',
              'Growing r also grows the graph (n = 2r), though n is equal across classes.']),
    dict(name='METRIC-8', fam='METRIC', xs=[8, 16, 32], xl='cycle half-length r',
         title='METRIC-r — long-range, but not topological',
         labels=('marks r hops apart', 'marks r/2 hops apart'),
         what='The same 2r-ring in both classes; two nodes carry an extra "mark" feature (orange). '
              'r = 8, 16, 32 (shown: r = 8).',
         sep='Only the distance between the marks. All Betti numbers are identical.',
         lim=['Covers one kind of non-topological signal (a distance); CSL-SKIP covers another (local cycles).',
              'At r = 8 the closer marks are 4 hops apart: in reach of GNN-4, not of GNN-3-TOGL-1. '
              'This measures the cost of the replaced layer, not a weakness of TOGL itself.',
              'A distance-like filtration would need many hops of message passing before TOGL; '
              'the result depends on where TOGL sits.']),
    dict(name='BOTTLENECK-8', fam='BOTTLENECK', xs=[8, 16, 32], xl='cluster size c',
         title='BOTTLENECK-c — connected through a 2-edge cut?',
         labels=('two clusters, disconnected', 'joined by 2 edges'),
         what='Two random 3-regular clusters of c nodes. Class 1 rewires one edge in each cluster into two '
              'bridges (orange). c = 8, 16, 32 (shown: c = 8). Same n, m and degree.',
         sep='β₀ = 2 vs 1 (and β₁ differs by 1).',
         lim=['Confound: class 0 is disconnected, so this is a component count like REG3-COMP, '
              'NOT a test of over-squashing.',
              'A real over-squashing test needs both classes connected, with a label that depends on '
              'information crossing the cut.',
              'Each cluster is small (diameter ≤ 3 at c = 8), yet the GNNs still fail: counting components is not just a reach problem.']),
]


def mini_chart(ax, row):
    if row['fam'] is None:
        r = RES.loc[row['name']]
        for i, (m, c, _, _) in enumerate(SERIES):
            ax.bar(i, r[m], 0.7, yerr=r[m + ' sd'], color=c, capsize=2, error_kw={'lw': 1, 'ecolor': MUTED})
            ax.text(i, 37, f'{r[m]:.0f}', ha='center', va='bottom', fontsize=8.5, color='white', fontweight='bold')
        ax.set_xticks(range(3))
        ax.set_xticklabels(['GCN-4', 'TOGL', 'static'], fontsize=8)
    else:
        for m, c, ls, mk in SERIES:
            ys = [RES.loc[f'{row["fam"]}-{x}', m] for x in row['xs']]
            sd = [RES.loc[f'{row["fam"]}-{x}', m + ' sd'] for x in row['xs']]
            ax.errorbar(row['xs'], ys, yerr=sd, color=c, ls=ls, marker=mk, ms=5, lw=1.8, capsize=2,
                        mec='white', mew=0.8, label=m)
        ax.set_xscale('log', base=2)
        ax.set_xticks(row['xs'])
        ax.set_xticklabels(row['xs'], fontsize=8)
        ax.set_xlabel(row['xl'], fontsize=8.5, color=INK)
    ax.axhline(50, color='#8a8984', lw=1, ls=(0, (2, 2)))
    ax.set_ylim(35, 105)
    ax.set_yticks([50, 75, 100])
    ax.tick_params(labelsize=8, colors=MUTED)
    ax.grid(axis='y', color='#e4e3df', lw=0.8)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#c3c2b7')
    ax.set_ylabel('test acc. %', fontsize=8.5, color=INK)


def text_block(ax, row):
    ax.axis('off')
    y = 1.0
    ax.text(0, y, row['title'], fontsize=11.5, fontweight='bold', color=INK, va='top', transform=ax.transAxes)
    y -= 0.13
    for head, body, col in [('What it is', row['what'], INK), ('What separates the classes', row['sep'], INK)]:
        t = textwrap.fill(f'{head}: {body}', 80)
        ax.text(0, y, t, fontsize=9, color=col, va='top', transform=ax.transAxes, linespacing=1.35)
        y -= 0.07 * (t.count('\n') + 1) + 0.03
    ax.text(0, y, 'Limitations', fontsize=9.5, fontweight='bold', color=LIMIT, va='top', transform=ax.transAxes)
    y -= 0.085
    for item in row['lim']:
        t = textwrap.fill(item, 78, initial_indent='• ', subsequent_indent='   ')
        ax.text(0, y, t, fontsize=9, color=INK, va='top', transform=ax.transAxes, linespacing=1.35)
        y -= 0.07 * (t.count('\n') + 1) + 0.02


if __name__ == '__main__':
    fig, axes = plt.subplots(len(ROWS), 4, figsize=(16, 4.3 * len(ROWS)),
                             gridspec_kw={'width_ratios': [1, 1, 0.8, 1.9]})
    for r, row in enumerate(ROWS):
        panel_graphs(axes[r, :2], row['name'], row['labels'])
        mini_chart(axes[r, 2], row)
        text_block(axes[r, 3], row)
    h, l = axes[1, 2].get_legend_handles_labels()
    fig.legend(h, ['GCN-4', 'GCN-3-TOGL-1', 'GCN-3-TOGL-1 (static)'], loc='upper center', ncol=3,
               frameon=False, bbox_to_anchor=(0.5, 0.975), fontsize=10)
    fig.suptitle('The probe data sets: what each one tests, and what it cannot tell us', fontsize=14,
                 fontweight='bold', color=INK, x=0.01, ha='left', y=0.995)
    fig.text(0.01, 0.004, 'Left graph = class 0, right = class 1 (examples from the generated data). '
             'Colour = connected component · orange = marked nodes / bridge edges. Charts: GCN backbone, '
             'mean ± sd over 3 seeds, dashed line = chance; GIN shows the same pattern (see probe_results.md). '
             'Shared limits: synthetic, all nodes same degree, random node features, 3 seeds, TOGL always '
             'replaces layer 2.', fontsize=8.5, color=MUTED, wrap=True)
    fig.subplots_adjust(left=0.01, right=0.995, top=0.93, bottom=0.045, hspace=0.42, wspace=0.18)
    out = os.path.join(REPO, 'repro', 'output', 'probe_datasets.png')
    fig.savefig(out, dpi=140)
    print(out)
