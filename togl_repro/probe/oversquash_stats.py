#!/usr/bin/env python
"""Over-squashing proxies for the benchmark data sets vs. the TOGL gain.

    python repro/probe/oversquash_stats.py [--max-graphs 1000]

Per graph (largest connected component, undirected simple graph):
  spectral_gap   lambda_2 of the normalised Laplacian. Small = bottleneck (Cheeger: h >= lambda_2 / 2);
                 Topping et al. (ICLR 2022) and Karhadkar et al. (2023) tie small gaps to over-squashing.
  forman_min     minimum augmented Forman curvature 4 - d_u - d_v + 3 t_uv over edges
                 (t_uv = triangles on the edge); very negative edges are bottlenecks.
  frac_neg_edges share of edges with Forman curvature < -2 (clearly negatively curved).
Data-set value = median over graphs. Writes repro/output/oversquash_stats.csv and prints Spearman
correlations with the mean TOGL - GNN-4 gain (repro/output/togl_gain.csv). Exploratory: 6 / 8 data sets.
"""
import argparse
import os
import sys

import igraph as ig
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import laplacian
from scipy.sparse.linalg import eigsh
from scipy.stats import spearmanr

REPRO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPRO)
from graph_stats import load  # noqa: E402

OUT = os.path.join(REPRO, 'output')
DATASETS = ['DD', 'ENZYMES', 'PROTEINS_full', 'IMDB-BINARY', 'REDDIT-BINARY', 'MNIST', 'CIFAR10',
            'MOLHIV', 'PATTERN', 'CLUSTER', 'Cycles', 'Necklaces']


def per_graph(n, edges):
    g = ig.Graph(n=n, edges=edges.tolist()).components().giant()
    if g.vcount() < 3:
        return None
    A = np.array(g.get_adjacency().data, dtype=float) if g.vcount() <= 400 else None
    if A is not None:
        L = laplacian(A, normed=True)
        gap = np.sort(np.linalg.eigvalsh(L))[1]
    else:
        import scipy.sparse as sp
        el = np.array(g.get_edgelist())
        M = sp.coo_matrix((np.ones(len(el)), (el[:, 0], el[:, 1])), shape=(g.vcount(),) * 2)
        L = laplacian((M + M.T).tocsr(), normed=True)
        gap = np.sort(eigsh(L, k=2, sigma=-1e-3, which='LM', return_eigenvectors=False))[1]
    deg = np.array(g.degree())
    nbrs = [set(x) for x in g.get_adjlist()]
    curv = np.array([4 - deg[u] - deg[v] + 3 * len(nbrs[u] & nbrs[v]) for u, v in g.get_edgelist()])
    return {'spectral_gap': float(gap), 'forman_min': float(curv.min()),
            'frac_neg_edges': float((curv < -2).mean())}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--max-graphs', type=int, default=1000)
    a = ap.parse_args()
    rows = []
    for name in DATASETS:
        graphs = load(name, a.max_graphs, np.random.default_rng(0))
        st = pd.DataFrame([s for s in (per_graph(n, e) for n, e, _ in graphs) if s])
        rows.append(dict(dataset=name, **st.median().to_dict()))
        print(f'{name:14s}', {k: round(v, 3) for k, v in rows[-1].items() if k != 'dataset'}, flush=True)
    stats = pd.DataFrame(rows)
    stats.to_csv(os.path.join(OUT, 'oversquash_stats.csv'), index=False)

    g = pd.read_csv(os.path.join(OUT, 'togl_gain.csv'))
    s = stats.set_index('dataset')
    print('\nSpearman rho of mean TOGL gain vs proxy (exploratory)')
    for t in ['table1', 'table2']:
        mg = g[g.table == t].groupby('dataset').gain.mean()
        for col in ['spectral_gap', 'forman_min', 'frac_neg_edges']:
            rho, p = spearmanr(s.loc[mg.index, col], mg)
            print(f'  {t} {col:15s} rho={rho:+.2f} p={p:.2f} (n={len(mg)})')
