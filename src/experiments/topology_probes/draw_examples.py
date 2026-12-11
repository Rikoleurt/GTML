#!/usr/bin/env python
"""Draw one example graph per class for each probe data set -> repro/output/probe_examples.png

    python repro/probe/draw_examples.py
Graphs are taken from the generated data in data/SYNTHETIC/<NAME> (smallest instance per class).
Colour = connected component; orange nodes = marked nodes (METRIC); orange edges = bridges (BOTTLENECK).
"""
import os
import pickle

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

CYC = ['2n four-cycles, no five-cycles', 'n four-cycles, n five-cycles']
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SYN = os.path.join(REPO, 'data', 'SYNTHETIC')
BLUE, ORANGE, AQUA, GREY, INK = '#2a78d6', '#eb6834', '#1baf7a', '#b5b4b0', '#3d3d3a'
COMP = [BLUE, AQUA]


def example(name, label, prefer_small=True):
    xs, es = pickle.load(open(os.path.join(SYN, name, 'graphs.txt'), 'rb'))
    y = torch.load(os.path.join(SYN, name, 'labels.pt')).numpy()
    idx = [i for i in np.where(y == label)[0]]
    i = min(idx, key=lambda j: xs[j].shape[0]) if prefer_small else idx[0]
    g = nx.Graph()
    g.add_nodes_from(range(xs[i].shape[0]))
    g.add_edges_from(es[i].T.tolist())
    mark = xs[i][:, 3].numpy() if xs[i].shape[1] > 3 else np.zeros(xs[i].shape[0])
    return g, mark


def ring_layout(g):
    """Circle order following a Hamiltonian-ish walk along a cycle/ring (keeps rings round)."""
    pos = {}
    comps = list(nx.connected_components(g))
    for k, comp in enumerate(comps):
        sub = g.subgraph(comp)
        start = min(comp)
        order, prev, cur = [start], None, start
        while len(order) < len(comp):          # walk along "+1" neighbours where possible
            nxt = [v for v in sub[cur] if v not in order]
            if not nxt:
                break
            cur = nxt[0] if prev is None else min(nxt, key=lambda v: len(set(sub[v]) & set(order)))
            prev = order[-1]
            order.append(cur)
        order += [v for v in comp if v not in order]
        cx = (k - (len(comps) - 1) / 2) * 2.4
        for j, v in enumerate(order):
            t = 2 * np.pi * j / len(order)
            pos[v] = (cx + np.cos(t), np.sin(t))
    return pos


def circulant_layout(g):
    """Recover the circulant order: walk the unique Hamiltonian cycle of +-1 edges."""
    n = g.number_of_nodes()
    # in C_n(1,s) the +-1 edges are those on no 4-cycle with ... simpler: try all neighbour walks
    for s in g[0]:
        order = [0, s]
        ok = True
        while len(order) < n:
            a, b = order[-2], order[-1]
            # next node: neighbour of b that is also a neighbour-of-neighbour pattern consistent with step
            cand = [v for v in g[b] if v not in order and len(set(g[v]) & set(g[b])) == len(set(g[a]) & set(g[b]))]
            if not cand:
                ok = False
                break
            order.append(cand[0])
        if ok and order[0] in g[order[-1]]:
            break
    return {v: (np.cos(2 * np.pi * j / n), np.sin(2 * np.pi * j / n)) for j, v in enumerate(order)}


def comp_layout(g, seed=1):
    pos = {}
    comps = sorted(nx.connected_components(g), key=min)
    for k, comp in enumerate(comps):
        p = nx.kamada_kawai_layout(g.subgraph(comp))
        cx = (k - (len(comps) - 1) / 2) * 2.6
        pos.update({v: (cx + x, y) for v, (x, y) in p.items()})
    return pos


def draw(ax, g, pos, title, mark=None, highlight_edges=(), node_size=60):
    comp_of = {v: k for k, c in enumerate(sorted(nx.connected_components(g), key=min)) for v in c}
    colors = [ORANGE if mark is not None and mark[v] > 0 else COMP[comp_of[v] % 2] for v in g]
    hl = {tuple(sorted(e)) for e in highlight_edges}
    normal = [e for e in g.edges() if tuple(sorted(e)) not in hl]
    # edges drawn directly: nx.draw_networkx_edges (networkx 2.6) misplaces them under matplotlib 3.7
    from matplotlib.collections import LineCollection
    ax.add_collection(LineCollection([[pos[u], pos[v]] for u, v in normal], colors=GREY, linewidths=1.1, zorder=1))
    if hl:
        ax.add_collection(LineCollection([[pos[u], pos[v]] for u, v in hl], colors=ORANGE, linewidths=3, zorder=1))
    nx.draw_networkx_nodes(g, pos, ax=ax, node_color=colors, node_size=node_size,
                           edgecolors='white', linewidths=0.8)
    c = nx.number_connected_components(g)
    ax.set_title(f'{title}\nn={g.number_of_nodes()}, m={g.number_of_edges()}, '
                 f'β₀={c}, β₁={g.number_of_edges() - g.number_of_nodes() + c}', fontsize=9, color=INK)
    # networkx 2.6 + matplotlib 3.7 autoscales to bogus limits; set them from the positions
    xy = np.array(list(pos.values()))
    pad = 0.15 * max(np.ptp(xy[:, 0]), np.ptp(xy[:, 1]), 1e-9)
    ax.set_xlim(xy[:, 0].min() - pad, xy[:, 0].max() + pad)
    ax.set_ylim(xy[:, 1].min() - pad, xy[:, 1].max() + pad)
    ax.set_aspect('equal')
    ax.axis('off')


def bridges_of(g):
    return [e for e in nx.bridges(g)] or [e for e in g.edges() if not nx.has_path(g.copy().subgraph(
        [v for v in g]).copy(), *e)]


def girth(g):
    best = np.inf
    for s0 in g:                      # BFS from each node; shortest cycle through it
        dist, par, q = {s0: 0}, {s0: None}, [s0]
        for u in q:
            for v in g[u]:
                if v not in dist:
                    dist[v], par[v] = dist[u] + 1, u
                    q.append(v)
                elif par[u] != v:
                    best = min(best, dist[u] + dist[v] + 1)
    return int(best)


def load_txt(f):
    g = nx.Graph()
    g.add_edges_from(tuple(map(int, l.split())) for l in open(f) if l.strip())
    return g


if __name__ == '__main__':
    rows = [
        ('REG3-COMP', 'Symmetric, β₀ differs  (TOGL +30 pp)',
         ('one 3-regular graph', 'two disjoint 3-regular graphs')),
        ('CSL-SKIP', 'Symmetric, Betti identical  (TOGL −9 pp)', ('C_n(1,3)', 'C_n(1,4)')),
        ('TOPO-8', 'Long-range, topological  (TOPO-r, r = 4…32; shown r = 8)', ('one 2r-cycle', 'two r-cycles')),
        ('METRIC-8', 'Long-range, metric  (METRIC-r, r = 8…32; shown r = 8)',
         ('marks at distance r', 'marks at distance r/2')),
        ('BOTTLENECK-8', 'Over-squashing  (BOTTLENECK-c, c = 8…32; shown c = 8)',
         ('two clusters, disconnected', 'two clusters joined by a 2-edge bottleneck')),
        ('ROOK', 'Symmetric, strongly regular (analytic check only)', ('Rook 4×4', 'Shrikhande')),
    ]
    fig, axes = plt.subplots(len(rows), 2, figsize=(9, 3.1 * len(rows)))
    for r, (name, header, (t0, t1)) in enumerate(rows):
        for lab, title in [(0, t0), (1, t1)]:
            ax = axes[r, lab]
            if name == 'ROOK':
                g = load_txt(os.path.join(REPO, 'data', 'rook', 'Rook.txt' if lab == 0 else 'Shrikhande.txt'))
                pos = nx.circular_layout(g)
                draw(ax, g, pos, title + (' (has 4-cliques)' if lab == 0 else ' (no 4-cliques)'))
                continue
            g, mark = example(name, lab)
            hl = []
            if name == 'CSL-SKIP':
                # same graph in ring order (stored node ids are shuffled, which hides the ring)
                # illustrated with n = 17 (data set: n = 30..50); short chords are invisible on big rings
                g = nx.circulant_graph(17, [1, 3 if lab == 0 else 4])
                pos = nx.circular_layout(g)
                title = f'{title} (illustration, n=17; data: n=30–50)\n{CYC[lab]}'
            elif name.startswith(('TOPO', 'METRIC')):
                pos = ring_layout(g)
            else:
                pos = comp_layout(g)
            if name.startswith('BOTTLENECK') and lab == 1:
                # bridges = the two edges whose removal disconnects the clusters (min edge cut)
                hl = list(nx.minimum_edge_cut(g))
                pos = nx.kamada_kawai_layout(g)
            draw(ax, g, pos, title, mark=mark, highlight_edges=hl)
        ann = axes[r, 0].annotate(header, xy=(0, 1.30), xycoords='axes fraction', fontsize=10.5,
                                  fontweight='bold', color=INK, annotation_clip=False)
        ann.set_in_layout(False)   # otherwise tight_layout shrinks the axes to make room
    fig.text(0.5, 0.005, 'Node colour = connected component · orange nodes = marked nodes · '
             'orange edges = bottleneck.\nLeft = class 0, right = class 1. Every node in a graph has the same degree.',
             ha='center', fontsize=8.5, color='#6b6a66')
    fig.tight_layout(rect=(0, 0.025, 1, 0.985), h_pad=4.5)
    out = os.path.join(REPO, 'repro', 'output', 'probe_examples.png')
    fig.savefig(out, dpi=150)
    print(out)
