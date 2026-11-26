#!/usr/bin/env python
"""Example graphs where TOGL helps / does not help, with the reason and the measured accuracies.

    python repro/probe/draw_verdicts.py
-> repro/output/probe_where_it_works.png, repro/output/probe_where_it_fails.png
Needs the generated data (gen_data.py) and repro/output/probe_results.csv (aggregate.py).
"""
import os
import textwrap

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import pandas as pd  # noqa: E402

from draw_examples import (REPO, INK, CYC, example, ring_layout, comp_layout, draw, load_txt)  # noqa: E402

GOOD, BAD, MUTED = '#0f7b55', '#b8471b', '#6b6a66'
RES = pd.read_csv(os.path.join(REPO, 'repro', 'output', 'probe_results.csv')).set_index('dataset')


def acc_line(ds):
    r = RES.loc[ds]
    f = lambda m: f'{r[m]:.0f}'
    return (f'GCN-4 {f("GCN-4")}  →  with TOGL {f("GCN-3-TOGL-1")}   (static {f("GCN-3-TOGL-1 (static)")})\n'
            f'GIN-4 {f("GIN-4")}  →  with TOGL {f("GIN-3-TOGL-1")}')


WORKS = [
    ('REG3-COMP', 'Counting components on regular graphs', ('one 3-regular graph', 'two 3-regular graphs'),
     'Every node has 3 neighbours with random features in both classes, so message passing builds the same '
     'local picture everywhere. "One piece or two" is a global property that no neighbourhood reveals. '
     'Dimension-0 persistence counts components directly.'),
    ('TOPO-16', 'Counting cycles larger than the receptive field', ('one 32-cycle', 'two 16-cycles'),
     'Within 4 hops every node sees a plain path in both classes; the difference only exists 16 hops away. '
     'Dimension-1 persistence counts cycles of any length, so the gain stays at ~+45 points from r = 8 to r = 32 '
     'while the GNNs sit at chance.'),
    ('BOTTLENECK-16', 'Connected or not, through a narrow cut', ('two clusters, disconnected', 'joined by 2 edges'),
     'Same as above: locally the two classes look identical, and the label is whether the clusters form one '
     'component (β₀ = 1 vs 2). Caveat: this tests connectivity, not over-squashing inside a connected graph.'),
]
FAILS = [
    ('TOPO-4', 'Not needed: the cycle is within reach', ('one 8-cycle', 'two 4-cycles'),
     'A 4-cycle fits inside a 4-layer GNN\'s receptive field: a node\'s own random features come back to it '
     'after 4 steps. The GNN already solves the task, so TOGL has nothing to add.'),
    ('CSL-SKIP', 'Hurts: same Betti numbers, different local cycles', ('C_n(1,3)', 'C_n(1,4)'),
     'Both graphs have one component and n+1 independent cycles, so the counts TOGL sees are identical. The '
     'difference is how many short (4- and 5-) cycles there are, a local pattern message passing can learn. '
     'TOGL takes the place of one message-passing layer and gives nothing back.'),
    ('METRIC-8', 'Hurts: the label is a distance', ('marks 8 hops apart', 'marks 4 hops apart'),
     'Both classes are the same ring (identical topology). The label is the distance between the two orange '
     'nodes. GCN-4 can connect nodes 4 hops apart; GCN-3-TOGL-1 has only 3 message-passing layers and cannot. '
     'The static model fails the same way, so the cost comes from the lost layer, not from the topology.'),
    ('METRIC-16', 'Nobody wins: long-range, but not topological', ('marks 16 hops apart', 'marks 8 hops apart'),
     'The marks are out of reach for every model, and the topology is identical, so TOGL has nothing to count. '
     'TOGL is not a general long-range fix: it only extends a GNN\'s reach for questions about components and cycles.'),
    ('ROOK', 'Blind: the difference is cliques', ('Rook 4×4 (has 4-cliques)', 'Shrikhande (no 4-cliques)'),
     'Same size, both 6-regular, same Betti numbers, and identical dimension-0/1 persistence (also under 2000 '
     'random filtrations). They differ only in 4-cliques, which need higher-dimensional (clique) homology that '
     'TOGL does not compute. Analytic check, not trained.'),
]


def panel_graphs(axes, name, titles):
    for lab, ax in enumerate(axes):
        if name == 'ROOK':
            g = load_txt(os.path.join(REPO, 'data', 'rook', 'Rook.txt' if lab == 0 else 'Shrikhande.txt'))
            draw(ax, g, nx.circular_layout(g), titles[lab], node_size=45)
            continue
        g, mark = example(name, lab)
        hl, title = [], titles[lab]
        if name == 'CSL-SKIP':
            g = nx.circulant_graph(17, [1, 3 if lab == 0 else 4])
            pos = nx.circular_layout(g)
            title = f'{title}, drawn with n=17\n{CYC[lab]}'
        elif name.startswith(('TOPO', 'METRIC')):
            pos = ring_layout(g)
        else:
            pos = comp_layout(g)
        if name.startswith('BOTTLENECK') and lab == 1:
            hl = list(nx.minimum_edge_cut(g))
            pos = nx.kamada_kawai_layout(g)
        draw(ax, g, pos, title, mark=mark, highlight_edges=hl, node_size=40 if g.number_of_nodes() > 20 else 60)


def figure(rows, verdict, color, header, out):
    fig, axes = plt.subplots(len(rows), 3, figsize=(13, 3.3 * len(rows)),
                             gridspec_kw={'width_ratios': [1, 1, 1.45]})
    for r, (name, head, titles, why) in enumerate(rows):
        panel_graphs(axes[r, :2], name, titles)
        ax = axes[r, 2]
        ax.axis('off')
        ax.text(0, 0.97, f'{verdict}  {head}', fontsize=11.5, fontweight='bold', color=color, va='top',
                transform=ax.transAxes)
        y = 0.80
        if name != 'ROOK':
            ax.text(0, y, acc_line(name), fontsize=9.5, color=INK, va='top', family='monospace',
                    transform=ax.transAxes)
            y = 0.58
        ax.text(0, y, textwrap.fill(why, 62), fontsize=9.5, color=INK, va='top', linespacing=1.4,
                transform=ax.transAxes)
    fig.suptitle(header, fontsize=13, fontweight='bold', color=INK, x=0.01, ha='left')
    fig.text(0.01, 0.003, 'Test accuracy %, mean of 3 seeds, chance = 50. Colour = connected component · '
             'orange nodes = marked · orange edges = the 2-edge cut. Left graph = class 0, right = class 1.',
             fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.015, 1, 0.975), h_pad=3)
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == '__main__':
    o = os.path.join(REPO, 'repro', 'output')
    figure(WORKS, '✓', GOOD, 'Where TOGL helps: the label is a count of components or cycles that message passing '
           'cannot see', os.path.join(o, 'probe_where_it_works.png'))
    figure(FAILS, '✗', BAD, 'Where TOGL does not help: no count to make, the GNN already sees it, or TOGL is blind '
           'to it', os.path.join(o, 'probe_where_it_fails.png'))
