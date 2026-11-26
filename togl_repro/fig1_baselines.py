#!/usr/bin/env python
"""Non-neural baselines of Figure 1 on CYCLES / NECKLACES: WL subtree features and static PH.

Paper (Sec. 5.2, App. E): node degrees as labels; linear-kernel SVM whose C in
{1e-4, ..., 1e4} is chosen by 5-fold CV, repeated 10 times.
  * WL: label-count feature vectors of iterations 0..h (h = 1..8), using the
    repo's own topognn.weisfeiler_lehman.WeisfeilerLehman relabelling.
  * PH: static degree filtration (vertex value = degree, edge = max of endpoints).
    The paper does not state the vectorisation; we use Betti curves of
    dimension 0 and 1 over the integer degree thresholds (our choice).

Writes repro/results/fig1_baselines.json.
"""
import json
import os
import pickle
import sys

import igraph as ig
import numpy as np
import torch
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.svm import SVC

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from topognn.weisfeiler_lehman import WeisfeilerLehman  # noqa: E402

DATA = {'Cycles': 'data/SYNTHETIC/Cycles_3', 'Necklaces': 'data/SYNTHETIC/Necklaces'}
C_GRID = {'C': [10.0 ** i for i in range(-4, 5)]}


def load(path):
    with open(os.path.join(REPO, path, 'graphs.txt'), 'rb') as f:
        xs, edges = pickle.load(f)
    y = torch.load(os.path.join(REPO, path, 'labels.pt')).numpy().ravel()
    graphs = []
    for x, e in zip(xs, edges):
        e = e.numpy()
        pairs = sorted({(min(a, b), max(a, b)) for a, b in e.T if a != b})
        g = ig.Graph(n=x.shape[0], edges=pairs)
        g.vs['label'] = [int(d) for d in g.degree()]
        graphs.append(g)
    return graphs, y


def wl_features(graphs, h):
    wl = WeisfeilerLehman()
    res = wl.fit_transform([g.copy() for g in graphs], num_iterations=h)
    blocks = [[g.vs['label'] for g in graphs]]  # iteration 0: degrees
    for it in range(1, h + 1):
        blocks.append([res[it][i][1] for i in range(len(graphs))])
    feats = []
    for labels_per_graph in blocks:
        vocab = {l: j for j, l in enumerate(sorted({l for ls in labels_per_graph for l in ls}))}
        m = np.zeros((len(graphs), len(vocab)))
        for i, ls in enumerate(labels_per_graph):
            for l in ls:
                m[i, vocab[l]] += 1
        feats.append(m)
    return np.hstack(feats)


def ph_degree_betti_curves(graphs):
    """Betti curves (beta_0, beta_1) of the degree sublevel-set filtration."""
    max_deg = max(max(g.degree()) for g in graphs)
    ts = np.arange(0, max_deg + 1)
    out = []
    for g in graphs:
        f = np.array(g.degree())
        parent = list(range(g.vcount()))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
        dim0, dim1 = [], []  # (birth, death) pairs
        order = sorted(range(g.vcount()), key=lambda v: (f[v], v))
        born = {v: f[v] for v in order}
        for (a, b) in sorted(g.get_edgelist(), key=lambda e: max(f[e[0]], f[e[1]])):
            val = max(f[a], f[b])
            ra, rb = find(a), find(b)
            if ra == rb:
                dim1.append((val, np.inf))         # edge creates a cycle
            else:
                young, old = (ra, rb) if born[ra] >= born[rb] else (rb, ra)
                dim0.append((born[young], val))    # elder rule
                parent[young] = old
        roots = {find(v) for v in range(g.vcount())}
        dim0 += [(born[r], np.inf) for r in roots]
        curve = lambda D: [sum(b <= t < d for b, d in D) for t in ts]
        out.append(curve(dim0) + curve(dim1))
    return np.array(out, dtype=float)


def svm_cv(X, y, reps=10):
    accs = []
    for rep in range(reps):
        outer = StratifiedKFold(5, shuffle=True, random_state=rep)
        inner = GridSearchCV(SVC(kernel='linear'), C_GRID,
                             cv=StratifiedKFold(5, shuffle=True, random_state=100 + rep))
        accs.append(cross_val_score(inner, X, y, cv=outer).mean())
    return float(np.mean(accs)), float(np.std(accs))


if __name__ == '__main__':
    results = {}
    for name, path in DATA.items():
        graphs, y = load(path)
        X = ph_degree_betti_curves(graphs)
        X /= X.max() or 1
        m, s = svm_cv(X, y)
        results[f'{name}/PH'] = {'mean': m, 'std': s}
        print(f'{name:10s} PH        {100 * m:5.1f} ± {100 * s:.1f}', flush=True)
        for h in range(1, 9):
            X = wl_features(graphs, h)
            X /= X.max() or 1
            m, s = svm_cv(X, y)
            results[f'{name}/WL-h{h}'] = {'mean': m, 'std': s}
            print(f'{name:10s} WL h={h}   {100 * m:5.1f} ± {100 * s:.1f}', flush=True)
    os.makedirs(os.path.join(REPO, 'repro', 'results'), exist_ok=True)
    with open(os.path.join(REPO, 'repro', 'results', 'fig1_baselines.json'), 'w') as f:
        json.dump(results, f, indent=1)
