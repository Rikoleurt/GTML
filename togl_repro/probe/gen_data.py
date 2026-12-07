#!/usr/bin/env python
"""Generate controlled synthetic data sets that probe *when* TOGL helps.

    python repro/probe/gen_data.py            # writes data/SYNTHETIC/<NAME>/{graphs.txt,labels.pt}

Format and node features follow the paper's synthetic data (Sec. 5.2, data/SYNTHETIC/datagen.py):
1000 graphs, two balanced classes, 3-d standard-normal node features. Within one data set every
graph has the same number of nodes and every node the same degree, so neither size nor degree
leaks the label: WL[1] (and hence a message-passing GNN without the random features) cannot
separate the classes in any of these data sets.

Families
  REG3-COMP     symmetric, Betti numbers differ: connected random 3-regular graph on n nodes vs.
                disjoint union of two random 3-regular graphs on n/2 nodes (beta_0 = 1 vs 2).
  CSL-SKIP      symmetric, Betti numbers identical: circulant 4-regular C_n(1,3) vs C_n(1,4)
                (circular skip links, Murphy et al. 2019). Same n, m, beta_0 = 1, beta_1 = n + 1, and the
                same girth (4). They differ only in local cycle counts: C_n(1,3) has 2n 4-cycles and
                no 5-cycles, C_n(1,4) has n of each (checked by enumeration for n = 30..50).
  TOPO-r        long-range, topological: one cycle of length 2r vs two disjoint cycles of length r.
                Every node's r-1-hop neighbourhood is a path in both classes.
  METRIC-r      long-range, non-topological: one cycle of length 2r with two marked nodes
                (4th feature = 1) at distance r vs r/2. Identical topology (beta_0 = beta_1 = 1).
  BOTTLENECK-c  over-squashing: two random 3-regular clusters of c nodes; class 1 rewires one
                edge in each cluster into two bridges (connected through a 2-edge cut), class 0
                leaves them disconnected. Still 3-regular, same n and m.
"""
import os
import pickle
import sys
import zlib

import networkx as nx
import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(REPO, 'data', 'SYNTHETIC')
N_GRAPHS = 1000


def connected_regular(d, n, rng):
    while True:
        g = nx.random_regular_graph(d, n, seed=int(rng.integers(1 << 31)))
        if nx.is_connected(g):
            return g


def reg3_comp(label, rng):
    n = int(rng.choice([16, 20, 24, 28, 32]))
    if label == 0:
        return connected_regular(3, n, rng)
    return nx.disjoint_union(connected_regular(3, n // 2, rng), connected_regular(3, n // 2, rng))


def csl_skip(label, rng):
    n = int(rng.integers(30, 51))
    return nx.circulant_graph(n, [1, 3 if label == 0 else 4])


def topo(r):
    def f(label, rng):
        return nx.cycle_graph(2 * r) if label == 0 else nx.disjoint_union(nx.cycle_graph(r), nx.cycle_graph(r))
    return f


def metric(r):
    def f(label, rng):
        g = nx.cycle_graph(2 * r)
        d = r if label == 0 else r // 2
        nx.set_node_attributes(g, 0.0, 'mark')
        g.nodes[0]['mark'] = 1.0
        g.nodes[d]['mark'] = 1.0
        return g
    return f


def bottleneck(c):
    def f(label, rng):
        g1, g2 = connected_regular(3, c, rng), connected_regular(3, c, rng)
        # explicit relabelling: nx.disjoint_union renumbers in storage order, which would
        # make the edge ids below point at the wrong nodes
        g = nx.union(g1, nx.relabel_nodes(g2, lambda x: x + c))
        if label == 1:
            e1 = list(g1.edges())[rng.integers(g1.number_of_edges())]
            u, v = list(g2.edges())[rng.integers(g2.number_of_edges())]
            a, b = e1
            u, v = u + c, v + c
            g.remove_edges_from([(a, b), (u, v)])
            g.add_edges_from([(a, u), (b, v)])
        return g
    return f


FAMILIES = {
    'REG3-COMP': reg3_comp,
    'CSL-SKIP': csl_skip,
    **{f'TOPO-{r}': topo(r) for r in [4, 8, 16, 32]},
    **{f'METRIC-{r}': metric(r) for r in [8, 16, 32]},
    **{f'BOTTLENECK-{c}': bottleneck(c) for c in [8, 16, 32]},
}


def to_tensors(g, rng):
    perm = rng.permutation(g.number_of_nodes())          # random node order
    mapping = {old: int(perm[i]) for i, old in enumerate(g.nodes())}
    g = nx.relabel_nodes(g, mapping)
    n = g.number_of_nodes()
    x = torch.randn(n, 3)
    if any('mark' in d for _, d in g.nodes(data=True)):
        mark = torch.zeros(n, 1)
        for v, d in g.nodes(data=True):
            mark[v, 0] = d.get('mark', 0.0)
        x = torch.cat([x, mark], 1)
    e = torch.tensor(list(g.edges()), dtype=torch.long).T
    e = torch.cat([e, e.flip(0)], 1)
    return x, e


def main(names):
    for name in names:
        rng = np.random.default_rng(zlib.crc32(name.encode()))
        torch.manual_seed(int(rng.integers(1 << 31)))
        labels = rng.permutation(np.repeat([0, 1], N_GRAPHS // 2))
        xs, es = [], []
        for y in labels:
            x, e = to_tensors(FAMILIES[name](int(y), rng), rng)
            xs.append(x)
            es.append(e)
        d = os.path.join(OUT, name)
        os.makedirs(d, exist_ok=True)
        for f in ['processed']:                          # force PyG to re-process
            p = os.path.join(d, f)
            if os.path.isdir(p):
                import shutil
                shutil.rmtree(p)
        with open(os.path.join(d, 'graphs.txt'), 'wb') as fp:
            pickle.dump([xs, es], fp)
        torch.save(torch.tensor(labels), os.path.join(d, 'labels.pt'))
        # Build PyG's processed/ cache now, in one process. Otherwise parallel training jobs
        # race to write it and some read a half-written file (seen as a batch-size mismatch).
        sys.path.insert(0, REPO)
        from topognn.data_utils import SyntheticBaseDataset
        SyntheticBaseDataset(root=d)
        print(f'{name:14s} {len(xs)} graphs, nodes {min(x.shape[0] for x in xs)}..{max(x.shape[0] for x in xs)}, '
              f'feat {xs[0].shape[1]}')


if __name__ == '__main__':
    main(sys.argv[1:] or list(FAMILIES))
