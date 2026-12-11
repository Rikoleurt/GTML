#!/usr/bin/env python
"""One explainer card per tested probe data set: examples, results of all five models, reach, limitations.

    python repro/probe/draw_dataset_cards.py      -> repro/output/probe_datasets/<DATASET>.png
Needs the generated data (gen_data.py) and repro/output/probe_results.csv (aggregate.py).
Diameters quoted in the "reach" lines were measured on the generated graphs (first 100 per class).
"""
import os
import textwrap

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from draw_examples import REPO, INK  # noqa: E402
from draw_verdicts import RES, panel_graphs, MUTED  # noqa: E402

MODELS = [('GCN-4', 'GCN-4', '#2a78d6'), ('GCN-3-TOGL-1', 'GCN\n+TOGL', '#eb6834'),
          ('GCN-3-TOGL-1 (static)', 'GCN\nstatic', '#1baf7a'), ('GIN-4', 'GIN-4', '#eda100'),
          ('GIN-3-TOGL-1', 'GIN\n+TOGL', '#e87ba4')]
LIMIT, GOOD, BAD = '#b8471b', '#0f7b55', '#b8471b'

FAMILY = {
    'REG3-COMP': dict(
        title='components on regular graphs',
        what='Random 3-regular graphs with 16–32 nodes. Class 0 is one connected graph; class 1 is two '
             'disjoint graphs of half the size. Same n, m and degree in both classes.',
        sep='β₀ = 1 vs 2 (and so β₁ differs by 1).',
        lim=['Best case for TOGL: the label is exactly a Betti number and nothing else differs.',
             'β₀ and β₁ always change together (β₁ = m − n + β₀), so it cannot tell which dimension does the work.',
             'Random regular graphs have none of the motifs or features of real data.']),
    'CSL-SKIP': dict(
        title='same Betti numbers, different local cycles',
        what='A ring of 30–50 nodes with extra "skip" edges to the nodes 3 steps away (class 0) or 4 steps '
             'away (class 1); every node has 4 neighbours.',
        sep='Only local cycles: C_n(1,3) has 2n four-cycles and no five-cycles, C_n(1,4) has n of each. '
            'β₀ = 1 and β₁ = n + 1 in both classes.',
        lim=['The Betti numbers are identical, so it measures what TOGL costs when there is nothing to count.',
             'Only one pair of skip lengths; drawn here with n = 17 so the chords are visible.',
             'Circulant graphs are perfectly symmetric (every node looks the same), unlike real data.']),
    'TOPO': dict(
        title='one big cycle or two small ones',
        what='Class 0 is one ring of {n} nodes; class 1 is two rings of {k} nodes (r = {k}).',
        sep='β₀ and β₁ = 1 vs 2. Same n, m and degree.',
        lim=['Only two distinct graphs per data set (they differ only in node order and random features): '
             'no variation within a class.',
             'β₀ and β₁ move together, so it cannot tell which dimension does the work.',
             'Growing r also grows the graph (n = 2r), though n is equal across classes.']),
    'METRIC': dict(
        title='long-range, but not topological',
        what='The same ring of {n} nodes in both classes; two nodes carry an extra "mark" feature (orange), '
             '{k} hops apart (class 0) or {h} hops apart (class 1).',
        sep='Only the distance between the marks. All Betti numbers are identical.',
        lim=['Covers one kind of non-topological signal (a distance); CSL-SKIP covers another (local cycles).',
             'A distance-like filtration would need many message-passing hops before TOGL, so the result '
             'depends on where TOGL sits (always position 1 here).',
             'Only two distinct graphs per data set, like TOPO.']),
    'BOTTLENECK': dict(
        title='connected through a 2-edge cut?',
        what='Two random 3-regular clusters of {k} nodes each. Class 1 rewires one edge in each cluster into two '
             'bridges (orange); class 0 leaves them apart. Same n, m and degree.',
        sep='β₀ = 2 vs 1 (and β₁ differs by 1).',
        lim=['Confound: class 0 is disconnected, so this is a component count like REG3-COMP, '
             'NOT a test of over-squashing.',
             'A real over-squashing test needs both classes connected, with a label that depends on '
             'information crossing the cut.',
             'Only 2-edge cuts between random 3-regular clusters were tried.']),
}

REACH = {
    'REG3-COMP': 'Components have diameter 3–8, so 4 message-passing steps cover part of a component; '
                 'the label (how many components) is global either way.',
    'CSL-SKIP': 'Diameter 5–9, but the distinguishing 4- and 5-cycles close within 2–3 hops, well inside '
                'the reach of every model.',
    'TOPO-4': 'The 4-cycles close within 4 steps (a node\'s own random features come back to it), inside '
              'GNN-4\'s reach.',
    'METRIC-8': 'Marks 8 vs 4 hops apart. 4 hops is within GNN-4\'s reach, but GNN-3-TOGL-1 has only 3 '
                'message-passing layers.',
    'BOTTLENECK-8': 'Each cluster lies within 3 hops (diameter ≤ 3); joined, the graph has diameter 5–6.',
    'BOTTLENECK-16': 'Cluster diameter 4–8; joined, the graph has diameter 7–11.',
    'BOTTLENECK-32': 'Cluster diameter 6–9; joined, the graph has diameter 10–14.',
}
for r in [8, 16, 32]:
    REACH[f'TOPO-{r}'] = (f'The {r}-cycles only close after {r} steps; GNN-4 takes 4 (GNN-3-TOGL-1 takes 3), so '
                          f'locally both classes look like a plain path.')
for r in [16, 32]:
    REACH[f'METRIC-{r}'] = (f'Marks {r} vs {r // 2} hops apart: beyond the 3–4 message-passing steps of '
                            f'every model.')

ORDER = ['REG3-COMP', 'CSL-SKIP', 'TOPO-4', 'TOPO-8', 'TOPO-16', 'TOPO-32', 'METRIC-8', 'METRIC-16',
         'METRIC-32', 'BOTTLENECK-8', 'BOTTLENECK-16', 'BOTTLENECK-32']


def labels(ds):
    if ds == 'REG3-COMP':
        return 'one 3-regular graph', 'two disjoint 3-regular graphs'
    if ds == 'CSL-SKIP':
        return 'C_n(1,3)', 'C_n(1,4)'
    fam, k = ds.split('-')[0], int(ds.split('-')[1])
    if fam == 'TOPO':
        return f'one {2 * k}-cycle', f'two {k}-cycles'
    if fam == 'METRIC':
        return f'marks {k} hops apart', f'marks {k // 2} hops apart'
    return 'two clusters, disconnected', 'joined by 2 edges'


def sg(x):
    return f'{x:+.0f}'.replace('-', '−')


def verdict(ds):
    r = RES.loc[ds]
    a = {m: r[m] for m, _, _ in MODELS}
    dg, di = a['GCN-3-TOGL-1'] - a['GCN-4'], a['GIN-3-TOGL-1'] - a['GIN-4']
    if min(a.values()) > 90:
        return '○  Not needed', MUTED, f'Every model solves it (all ≥ {int(min(a.values()))} %); TOGL adds nothing.'
    if max(a.values()) < 60:
        return '○  Nobody wins', MUTED, f'Every model is near chance (all ≤ {int(max(a.values())) + 1} %); TOGL cannot help either.'
    if dg > 10 and di > 10:
        return ('✓  TOGL helps', GOOD,
                f'TOGL adds {sg(dg)} points to GCN and {sg(di)} to GIN. The static model stays at '
                f'{a["GCN-3-TOGL-1 (static)"]:.0f} %, so the gain comes from persistent homology, not parameters.')
    if dg < -3:
        s = a['GCN-3-TOGL-1 (static)'] - a['GCN-4']
        why = ('The static model fails as well, so the loss comes from the replaced message-passing layer.'
               if s < -20 else f'The static model scores {sg(s)} vs GCN-4.')
        return '✗  TOGL hurts', BAD, f'TOGL changes GCN by {sg(dg)} points and GIN by {sg(di)}. {why}'
    return '○  Mixed', MUTED, f'TOGL changes GCN by {sg(dg)} and GIN by {sg(di)} points.'


def chart(ax, ds):
    r = RES.loc[ds]
    for i, (m, short, c) in enumerate(MODELS):
        ax.bar(i, r[m], 0.75, yerr=r[m + ' sd'], color=c, capsize=2, error_kw={'lw': 1, 'ecolor': MUTED})
        ax.text(i, r[m] + r[m + ' sd'] + 1.5, f'{r[m]:.0f}', ha='center', va='bottom', fontsize=8.5, color=INK)
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels([s for _, s, _ in MODELS], fontsize=7.5)
    ax.axhline(50, color='#8a8984', lw=1, ls=(0, (2, 2)))
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.tick_params(labelsize=8, colors=MUTED)
    ax.grid(axis='y', color='#e4e3df', lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#c3c2b7')
    ax.set_ylabel('test accuracy %', fontsize=8.5, color=INK)


class Writer:
    """Stacks wrapped text blocks top-down in an axes, measured in points (not axes fraction)."""
    def __init__(self, ax, fig):
        self.ax, self.y = ax, 1.0
        self.h = ax.get_position().height * fig.get_figheight() * 72   # axes height in points
        ax.axis('off')

    def put(self, text, size=9, width=80, gap=4, **kw):
        t = textwrap.fill(text, width, **{k: kw.pop(k) for k in ['initial_indent', 'subsequent_indent'] if k in kw})
        self.ax.text(0, self.y, t, fontsize=size, va='top', transform=self.ax.transAxes, linespacing=1.3,
                     color=kw.pop('color', INK), **kw)
        self.y -= ((t.count('\n') + 1) * size * 1.3 + gap) / self.h


def card(ds, out):
    fam = ds if ds in FAMILY else ds.split('-')[0]
    f = FAMILY[fam]
    fig, axes = plt.subplots(1, 4, figsize=(16, 5.0), gridspec_kw={'width_ratios': [1, 1, 0.95, 1.9]})
    fig.subplots_adjust(left=0.01, right=0.995, top=0.86, bottom=0.16, wspace=0.18)
    panel_graphs(axes[:2], ds, labels(ds))
    chart(axes[2], ds)
    head, col, res = verdict(ds)
    fig.text(0.01, 0.955, f'{ds} — {f["title"]}', fontsize=14, fontweight='bold', color=INK, va='top')
    fig.text(0.99, 0.955, head, fontsize=13, fontweight='bold', color=col, va='top', ha='right')
    w = Writer(axes[3], fig)
    k = int(ds.split('-')[1]) if ds.split('-')[-1].isdigit() else 0
    w.put('What it is: ' + f['what'].format(k=k, n=2 * k, h=k // 2), gap=6)
    w.put(f'What separates the classes: {f["sep"]}', gap=6)
    w.put(f'Reach: {REACH[ds]}', gap=6)
    w.put(f'Result: {res}', width=68, gap=9, fontweight='bold', color=col if col != MUTED else INK)
    w.put('Limitations', size=9.5, gap=3, fontweight='bold', color=LIMIT)
    for item in f['lim']:
        w.put(item, width=78, gap=3, initial_indent='• ', subsequent_indent='   ')
    fig.text(0.01, 0.015, 'Left graph = class 0, right = class 1 (examples from the generated data). Colour = '
             'connected component · orange = marked nodes / bridge edges. Bars: mean ± sd over 3 seeds; dashed '
             'line = chance. Shared limits: synthetic, all nodes same degree, random node features, 3 seeds, '
             'TOGL always replaces layer 2.', fontsize=8, color=MUTED, wrap=True)
    fig.savefig(out, dpi=140)
    plt.close(fig)


if __name__ == '__main__':
    d = os.path.join(REPO, 'repro', 'output', 'probe_datasets')
    os.makedirs(d, exist_ok=True)
    for ds in ORDER:
        card(ds, os.path.join(d, f'{ds}.png'))
        print(os.path.join(d, f'{ds}.png'))
