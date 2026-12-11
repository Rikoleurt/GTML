#!/usr/bin/env python
"""Structural statistics of the benchmark data sets vs. the gain from TOGL.

    python repro/graph_stats.py [--max-graphs 3000]

Writes
  repro/output/graph_stats.csv     one row per data set (medians over graphs)
  repro/output/togl_gain.csv       TOGL - GNN-4 per (table, data set, backbone), paired by fold/seed
  repro/output/graph_stats.md      both tables + Spearman correlations of gain vs. each statistic
  repro/output/graph_stats.png     gain vs. the most relevant statistics

Statistics are computed on the undirected simple graph (self-loops/duplicate edges removed).
The cycle rank beta_1 = m - n + c is exactly the dimension-1 homology of the graph that
TOGL's dim-1 persistence diagrams capture, so it is the central quantity here.

Caveat: with 6 (Table 1) or 8 (Table 2) data sets every correlation is exploratory.
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict

import igraph as ig
import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
RES = os.path.join(REPO, 'repro', 'results')
OUT = os.path.join(REPO, 'repro', 'output')

GRAPH_TASKS = ['DD', 'ENZYMES', 'PROTEINS_full', 'IMDB-BINARY', 'REDDIT-BINARY',
               'MNIST', 'CIFAR10', 'MOLHIV', 'Cycles', 'Necklaces']
NODE_TASKS = ['PATTERN', 'CLUSTER']
BACKBONES = ['GCN', 'GIN', 'GAT']


# ----------------------------------------------------------------------------- loading
def _pyg_graphs(name):
    """Return a list of torch_geometric Data objects covering the whole data set."""
    from torch.utils.data import ConcatDataset
    import topognn.data_utils as td
    if name in ['DD', 'ENZYMES', 'PROTEINS_full']:
        dm = td.dataset_map_dict()[name](batch_size=1, use_node_attributes=True, num_workers=0,
                                         benchmark_idx=True, legacy=True)
        dm.prepare_data()
        return dm.train.dataset  # Subset -> full underlying data set
    if name in ['IMDB-BINARY', 'REDDIT-BINARY']:
        dm = td.dataset_map_dict()[name](batch_size=1, use_node_attributes=True, num_workers=0,
                                         legacy=False)
        dm.prepare_data()
        return dm.train.dataset
    if name in ['MNIST', 'CIFAR10', 'PATTERN', 'CLUSTER']:
        from torch_geometric.datasets import GNNBenchmarkDataset
        root = os.path.join(td.DATA_DIR, name)
        return ConcatDataset([GNNBenchmarkDataset(root, name, split=s) for s in ['train', 'val', 'test']])
    if name == 'MOLHIV':
        from ogb.graphproppred import PygGraphPropPredDataset
        return PygGraphPropPredDataset(name='ogbg-molhiv', root=os.path.join(td.DATA_DIR, 'ogbg-molhiv'))
    if name in ['Cycles', 'Necklaces']:
        sub = 'Cycles_3' if name == 'Cycles' else 'Necklaces'
        return td.SyntheticBaseDataset(root=os.path.join(td.DATA_DIR, 'SYNTHETIC', sub))
    raise ValueError(name)


def load(name, max_graphs, rng):
    ds = _pyg_graphs(name)
    idx = np.arange(len(ds))
    if len(idx) > max_graphs:
        idx = np.sort(rng.choice(idx, max_graphs, replace=False))
    out = []
    for i in idx:
        d = ds[int(i)]
        n = int(d.num_nodes)
        e = d.edge_index.numpy().T
        e = e[e[:, 0] != e[:, 1]]
        e = np.unique(np.sort(e, axis=1), axis=0)
        y = d.y.view(-1).numpy()
        out.append((n, e, y))
    return out


# ----------------------------------------------------------------------------- statistics
def graph_stats(n, edges):
    g = ig.Graph(n=n, edges=edges.tolist(), directed=False)
    m = g.ecount()
    deg = np.array(g.degree())
    c = len(g.components())
    beta1 = m - n + c
    tri = sum(1 for _ in g.cliques(min=3, max=3)) if m < 200_000 else np.nan
    core = np.array(g.coreness())
    girth = g.girth() if beta1 > 0 else np.nan
    lcc = g.components().giant()
    return {
        'nodes': n,
        'edges': m,
        'avg_degree': 2 * m / max(n, 1),
        'degree_cv': deg.std() / deg.mean() if deg.mean() > 0 else 0.0,
        'density': 2 * m / (n * (n - 1)) if n > 1 else 0.0,
        'components': c,
        'cycle_rank': beta1,                                   # beta_1
        'cycle_rank_per_node': beta1 / max(n, 1),
        'is_forest': float(beta1 == 0),
        'girth': girth,
        'triangles_per_node': tri / max(n, 1),
        # fraction of independent cycles NOT accounted for by triangles (clipped to [0,1]);
        # long cycles are what a few message-passing layers cannot "see"
        'nontriangle_cycle_share': float(np.clip(1 - tri / beta1, 0, 1)) if beta1 > 0 else np.nan,
        'frac_in_2core': float((core >= 2).mean()) if n else 0.0,
        'clustering': g.transitivity_avglocal_undirected(mode='zero'),
        'diameter_lcc': lcc.diameter(directed=False) if lcc.vcount() > 1 else 0,
        'assortativity': g.assortativity_degree(directed=False) if m > 1 else np.nan,
    }


def topology_signal(rows, labels):
    """5-fold CV logistic-regression accuracy from size only vs. size + topology.

    The difference is a rough estimate of how much class signal lives in the cycle/
    connectivity structure *beyond* graph size."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer
    df = pd.DataFrame(rows)
    y = np.asarray(labels)
    size = ['nodes', 'edges']
    topo = size + ['components', 'cycle_rank', 'cycle_rank_per_node', 'girth', 'triangles_per_node',
                   'frac_in_2core', 'clustering', 'diameter_lcc']
    cv = StratifiedKFold(5, shuffle=True, random_state=0)

    def acc(cols):
        X = np.log1p(np.abs(df[cols].to_numpy(float))) * np.sign(df[cols].to_numpy(float))
        clf = make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(max_iter=2000))
        return cross_val_score(clf, X, y, cv=cv).mean()

    majority = np.bincount(y).max() / len(y)
    a_size, a_topo = acc(size), acc(topo)
    return {'probe_majority': majority, 'probe_size_acc': a_size, 'probe_topo_acc': a_topo,
            'probe_topo_gain': a_topo - a_size}


def homophily(n, edges, y):
    if len(edges) == 0:
        return np.nan
    return float((y[edges[:, 0]] == y[edges[:, 1]]).mean())


def dataset_stats(name, max_graphs, seed=0):
    rng = np.random.default_rng(seed)
    graphs = load(name, max_graphs, rng)
    rows = [graph_stats(n, e) for n, e, _ in graphs]
    df = pd.DataFrame(rows)
    summary = {'dataset': name, 'graphs_used': len(graphs)}
    for col in df.columns:
        summary[col] = df[col].median()
    summary['is_forest'] = df['is_forest'].mean()            # fraction of acyclic graphs
    summary['mean_cycle_rank'] = df['cycle_rank'].mean()
    summary['frac_girth_ge5'] = (df['girth'] >= 5).mean()    # cycles longer than a 4-layer receptive field "sees" as loops
    if name in NODE_TASKS:
        summary['label_homophily'] = np.nanmean([homophily(n, e, y) for n, e, y in graphs])
    else:
        summary.update(topology_signal(rows, [int(y[0]) for *_, y in graphs]))
    return summary


# ----------------------------------------------------------------------------- results
def runs_by_key():
    out = defaultdict(dict)  # (group, ds, label, variant) -> {fold: result}
    for f in glob.glob(os.path.join(RES, '*', '*', '*', '*', '*.json')):
        group, ds, label, variant, fname = os.path.relpath(f, RES).split(os.sep)
        out[(group, ds, label, variant)][fname[:-5]] = json.load(open(f))
    return out


def pick(res, group, ds, label):
    """Same variant selection as aggregate.cell: highest mean val acc."""
    best = None
    for variant in ['base', 'deepset', 'coord']:
        runs = res.get((group, ds, label, variant))
        if runs:
            v = np.mean([r['val']['val_acc'] for r in runs.values()])
            if best is None or v > best[0]:
                best = (v, runs)
    return best[1] if best else None


def gains():
    res = runs_by_key()
    rows = []
    for group in ['table1', 'table2']:
        dss = sorted({k[1] for k in res if k[0] == group})
        for ds in dss:
            metric = 'test_rocauc' if ds == 'MOLHIV' else 'test_acc'
            for bb in BACKBONES:
                base, togl = pick(res, group, ds, f'{bb}-4'), pick(res, group, ds, f'{bb}-3-TOGL-1')
                if not base or not togl:
                    continue
                keys = sorted(set(base) & set(togl))
                b = 100 * np.array([base[k]['test'][metric] for k in keys])
                t = 100 * np.array([togl[k]['test'][metric] for k in keys])
                d = t - b
                pooled = np.sqrt((b.var(ddof=1) + t.var(ddof=1)) / 2) if len(keys) > 1 else np.nan
                rows.append({'table': group, 'dataset': ds, 'backbone': bb, 'n_paired': len(keys),
                             'base': b.mean(), 'togl': t.mean(), 'gain': d.mean(),
                             'gain_sd': d.std(ddof=1) if len(keys) > 1 else np.nan,
                             'effect_size': d.mean() / pooled if pooled and pooled > 0 else np.nan,
                             'togl_wins': int((d > 0).sum())})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- report
STATS_FOR_CORR = ['nodes', 'avg_degree', 'density', 'cycle_rank', 'cycle_rank_per_node', 'is_forest',
                  'girth', 'frac_girth_ge5', 'triangles_per_node', 'nontriangle_cycle_share',
                  'frac_in_2core', 'clustering', 'diameter_lcc', 'degree_cv', 'probe_topo_gain']


def correlations(stats, g):
    from scipy.stats import spearmanr
    out = []
    for group in ['table1', 'table2']:
        mean_gain = g[g.table == group].groupby('dataset')['gain'].mean()
        mean_es = g[g.table == group].groupby('dataset')['effect_size'].mean()
        s = stats.set_index('dataset').reindex(mean_gain.index)
        for col in STATS_FOR_CORR:
            if col not in s or s[col].notna().sum() < 4:
                continue
            ok = s[col].notna()
            rho, p = spearmanr(s[col][ok], mean_gain[ok])
            rho_e, _ = spearmanr(s[col][ok], mean_es[ok])
            out.append({'table': group, 'statistic': col, 'n_datasets': int(ok.sum()),
                        'spearman_gain': rho, 'p': p, 'spearman_effect_size': rho_e})
    return pd.DataFrame(out)


def plot(stats, g, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cols = [('cycle_rank_per_node', 'cycle rank / node  (β₁/n)'),
            ('nontriangle_cycle_share', 'share of cycles that are not triangles'),
            ('clustering', 'avg. local clustering'),
            ('probe_topo_gain', 'label signal in topology beyond size\n(probe acc. gain)')]
    s = stats.set_index('dataset')
    fig, axes = plt.subplots(2, len(cols), figsize=(4 * len(cols), 7), sharey='row')
    for r, (group, title) in enumerate([('table1', 'Table 1 (structure only)'),
                                        ('table2', 'Table 2 (with node features)')]):
        gg = g[(g.table == group) & g.dataset.isin(s.index)]
        for c, (col, label) in enumerate(cols):
            if col not in s:
                continue
            ax = axes[r, c]
            for bb, mk in zip(BACKBONES, 'o^s'):
                sub = gg[gg.backbone == bb]
                ax.scatter(s.loc[sub.dataset, col], sub.gain, marker=mk, label=bb, alpha=.75)
            mg = gg.groupby('dataset').gain.mean()
            for ds, y in mg.items():
                ax.annotate(ds.replace('_full', '').replace('-BINARY', '-B'), (s.loc[ds, col], y),
                            fontsize=7, xytext=(3, 3), textcoords='offset points')
            ax.axhline(0, color='grey', lw=.8)
            ax.grid(alpha=.3)
            if r == 1:
                ax.set_xlabel(label)
            if c == 0:
                ax.set_ylabel(f'{title}\nTOGL − GNN-4 (pp)')
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)


def md_table(df, floatfmt='{:.3g}'):
    cols = list(df.columns)
    lines = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for _, r in df.iterrows():
        lines.append('| ' + ' | '.join(floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v)
                                      for v in r) + ' |')
    return '\n'.join(lines)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--max-graphs', type=int, default=3000)
    ap.add_argument('--datasets', nargs='*', default=GRAPH_TASKS + NODE_TASKS)
    ap.add_argument('--reuse', action='store_true', help='reuse output/graph_stats.csv rows that exist')
    ap.add_argument('--results', default=RES, help='Root directory of per-run JSON scores')
    ap.add_argument('--output', default=OUT, help='Directory for the structural analysis report')
    args = ap.parse_args()
    RES, OUT = args.results, args.output
    os.makedirs(OUT, exist_ok=True)
    stats_path = os.path.join(OUT, 'graph_stats.csv')
    prev = pd.read_csv(stats_path).set_index('dataset') if args.reuse and os.path.exists(stats_path) else None

    rows = []
    for name in args.datasets:
        if prev is not None and name in prev.index:
            rows.append(dict(prev.loc[name].to_dict(), dataset=name))
            continue
        print(f'== {name}', flush=True)
        rows.append(dataset_stats(name, args.max_graphs))
    stats = pd.DataFrame(rows)
    stats.to_csv(stats_path, index=False)

    g = gains()
    g.to_csv(os.path.join(OUT, 'togl_gain.csv'), index=False)
    corr = correlations(stats, g)
    corr.to_csv(os.path.join(OUT, 'graph_stats_corr.csv'), index=False)
    plot(stats, g, os.path.join(OUT, 'graph_stats.png'))

    show = ['dataset', 'graphs_used', 'nodes', 'avg_degree', 'cycle_rank', 'cycle_rank_per_node',
            'is_forest', 'girth', 'frac_girth_ge5', 'triangles_per_node', 'nontriangle_cycle_share',
            'frac_in_2core', 'clustering', 'diameter_lcc', 'probe_size_acc', 'probe_topo_acc',
            'probe_topo_gain', 'label_homophily']
    md = ['## Structural statistics (medians over graphs; is_forest/frac_girth_ge5 = fraction of graphs)', '',
          md_table(stats[[c for c in show if c in stats]]), '',
          '## TOGL − GNN-4, paired by fold/seed (pp; MOLHIV ROC-AUC)', '',
          md_table(g.round(2), '{:.2f}'), '',
          '## Spearman ρ of mean gain (over backbones) vs. statistic — exploratory, n = 6 / 8 data sets', '',
          md_table(corr.sort_values(['table', 'spearman_gain']).round(3), '{:.3f}'), '']
    with open(os.path.join(OUT, 'graph_stats.md'), 'w') as f:
        f.write('\n'.join(md))
    print('\n'.join(md))
