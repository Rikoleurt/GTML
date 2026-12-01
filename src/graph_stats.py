#!/usr/bin/env python
"""Compare local REDDIT-BINARY and CIFAR10 graphs without training models.

Usage: uv run python src/graph_stats.py [--max-graphs 3000] [--seed 0]
Outputs are written to comparison/REDDIT by default, relative to the repository.
Adapted from the reproduction's graph_stats.py. No data is downloaded or modified.
"""
import argparse
import html
import importlib.metadata
import json
import os
from pathlib import Path
import tempfile

# igraph may import Matplotlib, so configure writable caches before importing it.
os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'gtml-matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME', str(Path(tempfile.gettempdir()) / 'gtml-cache'))

import igraph as ig
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
DATASETS = ('REDDIT-BINARY', 'CIFAR10')
COLORS = ('#147d92', '#dc7937')
METRICS = {
    'nodes': 'Number of nodes', 'edges': 'Number of edges',
    'components': 'β₀ · connected components', 'cycle_rank': 'β₁ · independent cycles',
    'edges_per_node': 'Edges / nodes', 'cycle_rank_per_node': 'β₁ / nodes',
    'avg_degree': 'Mean degree', 'degree_cv': 'Degree variability (CV)',
    'max_degree': 'Maximum degree', 'density': 'Density',
    'clustering': 'Mean local clustering',
    'largest_component_fraction': 'Fraction of nodes in the largest component',
    'bridge_fraction': 'Fraction of bridge edges',
    'triangles_per_node': 'Triangles / nodes', 'frac_in_2core': 'Fraction of nodes in the 2-core',
    'isolated_fraction': 'Fraction of isolated nodes',
    'is_connected': 'Connected graph (0/1)', 'is_forest': 'Acyclic graph (0/1)',
}
SIZE_METRICS = list(METRICS)[:6]
LOCAL_METRICS = ['degree_cv', 'max_degree', 'density', 'clustering',
                 'largest_component_fraction', 'bridge_fraction']
CLASS_METRICS = ['nodes', 'components', 'cycle_rank_per_node', 'avg_degree',
                 'clustering', 'largest_component_fraction']
# CIFAR10 follows the original dataset's class order. The REDDIT name mapping
# is inferred by matching published per-class sizes; the asterisk is explained
# in README.md and on the affected figures, rather than presented as metadata.
CLASS_NAMES = {
    'CIFAR10': dict(enumerate(('Airplane', 'Automobile', 'Bird', 'Cat', 'Deer',
                             'Dog', 'Frog', 'Horse', 'Ship', 'Truck'))),
    'REDDIT-BINARY': {-1: 'Questions and answers*', 1: 'Discussions*'},
}
PLOT_TEXT = {
    'nodes': ('Graph size', 'Number of nodes'),
    'edges': ('Graph connections', 'Number of edges'),
    'components': ('Connected components', 'Number of connected components (β₀)'),
    'cycle_rank': ('Independent cycles', 'Number of independent cycles (β₁)'),
    'edges_per_node': ('Connections relative to graph size', 'Number of edges / number of nodes'),
    'cycle_rank_per_node': ('Cycles relative to graph size', 'Independent cycles / number of nodes\n(β₁ / number of nodes)'),
    'degree_cv': ('Variation in neighbor counts', 'Standard deviation / mean degree\n(dimensionless)'),
    'max_degree': ('Most connected node', 'Maximum number of neighbors'),
    'avg_degree': ('Mean number of neighbors', 'Neighbors per node, on average'),
    'density': ('Connection density', 'Present edges / possible edges (%)'),
    'clustering': ('Connections between neighbors', 'Mean local clustering\n(expressed as %)'),
    'largest_component_fraction': ('Size of the largest connected component', 'Nodes in the largest component\n(% of graph nodes)'),
    'bridge_fraction': ('Connections that hold components together', 'Edges whose removal creates an extra component\n(% of graph edges)'),
}
PERCENT_METRICS = {'density', 'clustering', 'largest_component_fraction', 'bridge_fraction'}
REDDIT_MAPPING_NOTE = '* Names matched to label codes using published graph statistics; see README.md for details.'
FIGURES = [
    ('01_topology_analysis.png', 'Size and topology'),
    ('02_local_structure.png', 'Local structure'),
    ('03_distributions.png', 'Distribution comparison'),
    ('04_reddit_struct_per_class.png', 'REDDIT: comparison across classes'),
    ('05_cifar10_struct_per_class.png', 'CIFAR10: comparison across classes'),
    ('06_all_classes.png', 'Graph class distribution'),
]


def simple_edges(n, edges):
    """Deduplicate undirected edges, remove loops, and retain isolated vertices."""
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    if n < 1 or (edges.size and (edges.min() < 0 or edges.max() >= n)):
        raise ValueError('Invalid graph size or edge endpoints.')
    edges = edges[edges[:, 0] != edges[:, 1]]
    return np.unique(np.sort(edges, axis=1), axis=0)


def graph_stats(n, edges):
    """Measure simple graphs: beta_1 counts independent cycles; beta_2 is zero."""
    g = ig.Graph(n=n, edges=simple_edges(n, edges).tolist(), directed=False) # Make the graphs
    m = g.ecount() # Number of edges
    deg = np.asarray(g.degree(), dtype=float) # Degree of each node
    components = g.components()
    c = len(components) # Number of connected components
    beta1 = m - n + c # Euler characteristic
    triangles = sum(1 for _ in g.cliques(min=3, max=3))  # min cycle
    return {
        'nodes': n, 'edges': m, 'components': c, 'cycle_rank': beta1,
        'edges_per_node': m / n, 'cycle_rank_per_node': beta1 / n,
        'avg_degree': 2 * m / n,
        'degree_cv': float(deg.std() / deg.mean()) if m else 0.,
        'max_degree': int(deg.max()),
        'density': 2 * m / (n * (n - 1)) if n > 1 else 0.,
        'clustering': g.transitivity_avglocal_undirected(mode='zero'),
        'largest_component_fraction': max(components.sizes()) / n,
        'bridge_fraction': len(g.bridges()) / m if m else 0.,
        'triangles_per_node': triangles / n,
        'frac_in_2core': float((np.asarray(g.coreness()) >= 2).mean()),
        'isolated_fraction': float((deg == 0).mean()),
        'is_connected': int(c == 1), 'is_forest': int(beta1 == 0),
    }


def label_counts(labels):
    values, counts = np.unique(labels, return_counts=True)
    return {str(int(v)): int(c) for v, c in zip(values, counts)}


def source_info(path):
    stat = path.stat()
    return {'path': str(path.resolve()), 'bytes': stat.st_size, 'modified_ns': stat.st_mtime_ns}


def load_reddit(root, limit, rng):
    """Read cleaned TU text files without relying on the original TOGL loader."""
    folder = root / 'REDDIT-BINARY/REDDIT-BINARY/raw_cleaned' # Our folder
    paths = [folder / f'REDDIT-BINARY_{s}.txt' for s in ('graph_indicator', 'graph_labels', 'A')] # The paths for the data
    indicator = np.loadtxt(paths[0], dtype=np.int64, ndmin=1) - 1 # The graph indicator
    labels = np.loadtxt(paths[1], dtype=np.int64, ndmin=1) # The labels
    edges = np.loadtxt(paths[2], dtype=np.int64, delimiter=',', ndmin=2) - 1 # Adjacency
    if (np.any(np.diff(indicator) < 0) or indicator.min() != 0
            or indicator.max() != len(labels) - 1):
        raise ValueError('Expected ordered TU graph indicators.')
    counts = np.bincount(indicator, minlength=len(labels))
    if np.any(counts == 0) or edges.min() < 0 or edges.max() >= len(indicator):
        raise ValueError('Invalid TU vertex membership or edge endpoint.')
    owners = indicator[edges[:, 0]]
    if np.any(owners != indicator[edges[:, 1]]):
        raise ValueError('A TU edge connects two different graphs.')
    edges = edges[np.argsort(owners, kind='stable')]
    edge_offsets = np.r_[0, np.cumsum(np.bincount(owners, minlength=len(labels)))]
    node_offsets = np.r_[0, np.cumsum(counts)]
    ids = np.arange(len(labels))
    if limit and len(ids) > limit:
        ids = np.sort(rng.choice(ids, limit, replace=False))
    graphs = [(f'cleaned:{i}', 'cleaned', int(labels[i]), int(counts[i]),
               edges[edge_offsets[i]:edge_offsets[i + 1]] - node_offsets[i]) for i in ids]
    return graphs, {'available_graphs': len(labels), 'version': 'TU cleaned',
                    'sources': [source_info(p) for p in paths],
                    'label_counts_available': label_counts(labels),
                    'node_features': 'No native node labels; reproduction uses normalized degree.'}


def load_cifar(root, limit, rng, split):
    """Read trusted local PyG files, including their original pre-2.0 format.

    Random priorities give a uniform sample over the pooled splits. Retaining
    only each split's top-k is sufficient to obtain the global top-k sample.
    """
    import torch
    splits = ('train', 'val', 'test') if split == 'all' else (split,)
    candidates, sources, available_counts = [], [], {}
    total = 0
    for current in splits:
        path = root / f'CIFAR10/CIFAR10/raw/CIFAR10_{current}.pt'
        data, slices = torch.load(path, map_location='cpu', weights_only=False)
        # Legacy Data objects store tensors directly, without a modern _store.
        tensors = vars(data) if 'x' in vars(data) else data.to_dict()
        x_slices, e_slices = np.asarray(slices['x']), np.asarray(slices['edge_index'])
        if not np.all(np.diff(np.asarray(slices['y'])) == 1):
            raise ValueError('Expected one graph label per CIFAR10 graph.')
        labels = tensors['y'].numpy().reshape(-1)
        print(labels)
        n_graphs = len(labels)
        total += n_graphs
        sources.append(dict(source_info(path), split=current, graphs=n_graphs))
        for key, count in label_counts(labels).items():
            available_counts[key] = available_counts.get(key, 0) + count
        priority = rng.random(n_graphs)
        ids = np.argsort(priority)[:limit] if limit else np.arange(n_graphs)
        for i in ids:
            n = int(x_slices[i + 1] - x_slices[i])
            edges = tensors['edge_index'][:, e_slices[i]:e_slices[i + 1]].numpy().T.copy()
            candidates.append((float(priority[i]), (f'{current}:{i}', current, int(labels[i]), n, edges)))
        if limit:
            candidates = sorted(candidates, key=lambda item: item[0])[:limit]
        print(f'  CIFAR10 {current}: {n_graphs} graphs available', flush=True)
        del data, tensors, slices
    graphs = [graph for _, graph in sorted(candidates, key=lambda item: item[1][0])]
    return graphs, {'available_graphs': total, 'version': 'GNNBenchmark superpixel graphs',
                    'sources': sources, 'label_counts_available': available_counts,
                    'node_features': 'Continuous superpixel features and positions, not node class labels.'}


def summarize(frame, group_columns):
    """Give equal weight to each graph, including within-class summaries."""
    rows = []
    for key, group in frame.groupby(group_columns, sort=True):
        identity = dict(zip(group_columns, key if isinstance(key, tuple) else (key,)))
        for metric in METRICS:
            v = group[metric]
            rows.append(dict(identity, metric=metric, count=len(v), mean=v.mean(),
                             std=v.std(ddof=1), minimum=v.min(), q25=v.quantile(.25),
                             median=v.median(), q75=v.quantile(.75), maximum=v.max()))
    return pd.DataFrame(rows)


def plotting():
    os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'gtml-matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'figure.facecolor': 'white',
                         'axes.titleweight': 'bold'})
    return plt


def finish_plot(plt, fig, output, filename, title, note):
    fig.suptitle(title, fontsize=17, fontweight='bold', y=.99)
    fig.text(.5, .015, note, ha='center', fontsize=9, color='#475569')
    fig.tight_layout(rect=(0, .085, 1, .95), h_pad=3, w_pad=3)
    fig.savefig(output / filename, dpi=150, facecolor='white')
    plt.close(fig)


def log_ticks(ax, values, direction):
    """Use spaced original-value ticks on a log1p axis, including zero."""
    upper = max(float(np.max(values)) * 1.08, 1)
    ticks = [0] + [factor * 10 ** power for power in range(8)
                   for factor in (1, 3) if factor * 10 ** power <= upper]
    if direction == 'y':
        ax.set_yscale('function', functions=(np.log1p, np.expm1))
        ax.set_yticks(ticks)
        ax.set_ylim(0, upper)
    else:
        ax.set_xscale('function', functions=(np.log1p, np.expm1))
        ax.set_xticks(ticks)
        ax.set_xlim(max(0, float(np.min(values)) * .9), upper)


def display_values(frame, metric):
    """Scale proportions only for display; the exported statistics stay unchanged."""
    return frame[metric].to_numpy() * (100 if metric in PERCENT_METRICS else 1)


def class_name(dataset, label):
    return CLASS_NAMES[dataset].get(int(label), f'Code {label} (name unknown)')


def format_metric_axis(ax, metric, direction):
    """Label the actual measured quantity and show percentage units explicitly."""
    from matplotlib.ticker import PercentFormatter
    title, label = PLOT_TEXT[metric]
    ax.set_title(title, fontsize=12, pad=12)
    if direction == 'y':
        ax.set_ylabel(label, fontsize=10)
        if metric in PERCENT_METRICS:
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    else:
        ax.set_xlabel(label, fontsize=10)
        if metric in PERCENT_METRICS:
            ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))


def boxplots(plt, frame, metrics, output, filename, dataset=None):
    """Explain dataset/class membership, quantities, units, and nonlinear scales."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    if dataset is None:
        groups = [frame[frame.dataset == name] for name in DATASETS]
        ticks = [f'{name}\n{len(g):,} graphs'.replace(',', ' ') for name, g in zip(DATASETS, groups)]
        colors = COLORS
        title = 'REDDIT and CIFAR10 · ' + ('size and topology' if metrics == SIZE_METRICS else 'local structure')
        xlabel = 'Dataset (number of graphs analyzed)'
    else:
        selected = frame[frame.dataset == dataset]
        labels = sorted(selected.label.unique())
        groups = [selected[selected.label == label] for label in labels]
        ticks = [class_name(dataset, label) for label in labels]
        if dataset == 'REDDIT-BINARY':
            ticks = [f'{name}\n{len(g):,} graphs'.replace(',', ' ') for name, g in zip(ticks, groups)]
        colors = [COLORS[DATASETS.index(dataset)]] * len(groups)
        title = f'{dataset} · structure by graph class'
        xlabel = 'Object shown in the image' if dataset == 'CIFAR10' else 'Community type of the Reddit thread'
    any_log = False
    for ax, metric in zip(axes.flat, metrics):
        arrays = [display_values(g, metric) for g in groups]
        values = np.concatenate(arrays)
        boxes = ax.boxplot(arrays, tick_labels=ticks, patch_artist=True, widths=.5,
                           medianprops={'color': '#172033', 'linewidth': 1.8},
                           flierprops={'marker': '.', 'markersize': 2, 'alpha': .25})
        for box, color in zip(boxes['boxes'], colors):
            box.set_facecolor(color)
            box.set_alpha(.65)
        format_metric_axis(ax, metric, 'y')
        if (metric in {'nodes', 'edges', 'components', 'cycle_rank', 'max_degree'}
                and values.max() / max(values.min(), 1) >= 10):
            log_ticks(ax, values, 'y')
            ax.set_ylabel(PLOT_TEXT[metric][1] + '\n(logarithmic scale allowing zero)', fontsize=10)
            any_log = True
        if metric in {'largest_component_fraction', 'bridge_fraction'}:
            ax.set_ylim(-2, 102)
            ax.set_yticks([0, 25, 50, 75, 100])
        if metric == 'components' and values.max() <= 5:
            ax.set_ylim(0, values.max() + .5)
            ax.set_yticks(np.arange(int(values.max()) + 1))
        ax.grid(axis='y', alpha=.18)
        ax.set_axisbelow(True)
        ax.set_xlabel(xlabel, fontsize=10, labelpad=8)
        if dataset == 'CIFAR10':
            plt.setp(ax.get_xticklabels(), rotation=40, ha='right', fontsize=9)
    notes = ['Line: median · box: middle 50% of graphs · dots: graphs beyond the whiskers.']
    if any_log:
        notes.append('Logarithmic axes: large quantities are compressed; tick labels show the actual quantities.')
    if dataset == 'REDDIT-BINARY':
        notes.append(REDDIT_MAPPING_NOTE)
    if dataset == 'CIFAR10':
        notes.append('Each graph represents an image; its nodes represent groups of pixels. Counts per class: figure 06.')
    finish_plot(plt, fig, output, filename, title, '\n'.join(notes))


def histograms(plt, frame, output):
    """Display percentage of graphs in shared intervals of each named quantity."""
    from matplotlib.ticker import PercentFormatter
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    for ax, metric in zip(axes.flat, CLASS_METRICS):
        arrays = [display_values(frame[frame.dataset == name], metric) for name in DATASETS]
        pooled = np.concatenate(arrays)
        format_metric_axis(ax, metric, 'x')
        if metric == 'components':
            bins = np.arange(pooled.min() - .5, pooled.max() + 1.5)
        elif metric == 'nodes' and np.ptp(pooled):
            bins = np.expm1(np.linspace(np.log1p(pooled.min()), np.log1p(pooled.max()), 26))
            bins[0], bins[-1] = pooled.min(), np.nextafter(pooled.max(), np.inf)
            log_ticks(ax, pooled, 'x')
            ax.set_xlabel('Number of nodes\n(logarithmic scale allowing zero)', fontsize=10)
        else:
            bins = np.linspace(pooled.min(), pooled.max(), 26) if np.ptp(pooled) else [pooled[0] - .5, pooled[0] + .5]
        for name, color, v in zip(DATASETS, COLORS, arrays):
            ax.hist(v, bins=bins, weights=np.full(len(v), 100 / len(v)),
                    histtype='step', linewidth=2, color=color, label=name)
        ax.set_ylabel('Percentage of graphs', fontsize=10)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        ax.grid(axis='y', alpha=.18)
    axes.flat[0].legend(frameon=False, fontsize=10)
    finish_plot(plt, fig, output, '03_distributions.png', 'How are properties distributed across graphs?',
                'Height: percentage of graphs in each horizontal interval; percentages sum to 100% for each color.\n'
                'Both datasets use the same intervals. Logarithmic node-count axis: read the tick labels.')


def class_counts_plot(plt, frame, output):
    from matplotlib.ticker import PercentFormatter
    fig, axes = plt.subplots(1, 2, figsize=(17, 6.5))
    for ax, name, color in zip(axes, DATASETS, COLORS):
        counts = frame.loc[frame.dataset == name, 'label'].value_counts().sort_index()
        names = [class_name(name, label) for label in counts.index]
        bars = ax.bar(names, 100 * counts / counts.sum(), color=color, alpha=.8)
        ax.bar_label(bars, labels=[f'{v}\ngraphs' for v in counts], padding=3, fontsize=9)
        xlabel = 'Object shown in the image' if name == 'CIFAR10' else 'Community type of the Reddit thread'
        ax.set(title=name, xlabel=xlabel, ylabel='Percentage of graphs')
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        ax.set_ylim(0, max(100 * counts / counts.sum()) * 1.25)
        ax.grid(axis='y', alpha=.18)
        ax.set_axisbelow(True)
        if name == 'CIFAR10':
            plt.setp(ax.get_xticklabels(), rotation=40, ha='right', fontsize=10)
    finish_plot(plt, fig, output, '06_all_classes.png', 'Which classes should the models recognize?',
                'Each class describes the whole graph: a Reddit community type or an object in a CIFAR10 image.\n'
                + REDDIT_MAPPING_NOTE)


def write_gallery(output, frame, metadata):
    """Write a local gallery explaining definitions, sampling, and limitations."""
    display = frame.groupby('dataset')[SIZE_METRICS].median().rename(columns=METRICS)
    counts = ' · '.join(f"{name}: {metadata['datasets'][name]['selected_graphs']:,} / "
                        f"{metadata['datasets'][name]['available_graphs']:,} graphs" for name in DATASETS)
    content = ["<!doctype html><html lang='en'><meta charset='utf-8'>",
               "<meta name='viewport' content='width=device-width,initial-scale=1'>",
               '<title>REDDIT and CIFAR10 — graph statistics</title>',
               '<style>body{font:16px/1.6 system-ui;color:#172033;background:#f5f7fa;margin:0 auto;max-width:1200px;padding:28px}'
               'h1,h2{line-height:1.2}figure{background:white;padding:16px;margin:28px 0;border-radius:12px}'
               'img{width:100%;height:auto}a{color:#147d92}table{border-collapse:collapse;width:100%;background:white;font-size:14px}'
               'td,th{padding:9px;text-align:right;border-bottom:1px solid #dce2e9}.scroll{overflow-x:auto}</style>',
               '<h1>REDDIT and CIFAR10</h1><p>Descriptive comparison of graphs, without model training.</p>',
               f'<p><strong>{html.escape(counts)}</strong></p>',
               f"<p>Uniform sampling without replacement, seed {metadata['seed']}. "
               f"CIFAR10 splits: {html.escape(metadata['cifar_split'])}; all = train + validation + test. REDDIT: cleaned version.</p>",
               "<p><a href='README.md'>Reading guide and class names</a> · "
               "<a href='graph_stats.csv'>Per-graph data</a> · <a href='summary.csv'>Statistics by dataset</a> · "
               "<a href='summary_by_class.csv'>Statistics by class</a> · <a href='manifest.json'>Provenance</a></p>",
               "<h2>Medians across the analyzed graphs</h2><div class='scroll'>",
               display.to_html(float_format=lambda x: f'{x:.3g}', border=0), '</div>',
               '<h2>Interpretation</h2><ul>',
               '<li><strong>Classes:</strong> CIFAR10: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck. '
               'REDDIT: questions and answers* and discussions*. REDDIT names are matched to label codes using '
               'published graph statistics, not a class legend supplied with the local files (see the guide).</li>',
               '<li><strong>Axes:</strong> each numeric axis states the measured quantity. On logarithmic axes, '
               'large values are compressed, but tick labels show the actual quantities. '
               'In the distributions, height indicates the percentage of graphs in each interval.</li>',
               '<li>Compare distributions across datasets, then across classes within each dataset. '
               'A difference between datasets does not prove that a property explains the gains from TOGL.</li>',
               '<li>Classes do not correspond across datasets. REDDIT provides graph labels, not node labels. '
               'The reproduction uses normalized degree as input; CIFAR10 has continuous superpixel attributes.</li>',
               '<li>β₀ counts components; β₁ = edges − nodes + β₀ counts independent cycles. '
               'β₂ is zero for these graphs without surfaces. These numbers do not describe the filtrations learned by TOGL.</li>',
               '<li>Mean degree equals 2 × edges/nodes. β₁/nodes = edges/nodes − 1 + β₀/nodes: '
               'these statistics are not independent pieces of information.</li>',
               '<li>Domains, attributes, sizes, and numbers of classes differ. Splits are pooled by default. '
               'This analysis is exploratory; it is not a predictive evaluation on an independent test set.</li>',
               '<li>A bridge is an edge whose removal increases the number of components. The 2-core is obtained '
               'by repeatedly removing nodes of degree less than two. CV = degree standard deviation / mean degree.</li>',
               '<li>Edges are undirected and unique; self-loops are removed and isolated nodes retained. '
               'Clustering is zero for nodes of degree less than two; the bridge fraction is set to zero for graphs without edges. '
               'Extreme values remain visible.</li></ul>',
               '<p>Reproduce: <code>uv run python src/graph_stats.py</code>. '
               'Options: <code>--max-graphs 3000 --seed 0 --cifar-split all</code>; '
               '<code>--max-graphs 0</code> analyzes all available graphs.</p>']
    for filename, title in FIGURES:
        content.append(f"<figure><h2>{title}</h2><a href='{filename}'><img src='{filename}' alt='{title}'></a></figure>")
    content.append('</html>')
    (output / 'index.html').write_text('\n'.join(content), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=REPO / 'data')
    parser.add_argument('--output', type=Path, default=REPO / 'comparison/REDDIT')
    parser.add_argument('--max-graphs', type=int, default=3000, help='Maximum per dataset; 0 uses all graphs.')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--cifar-split', choices=('all', 'train', 'val', 'test'), default='all')
    args = parser.parse_args()
    if args.max_graphs < 0 or args.seed < 0:
        parser.error('--max-graphs and --seed must be nonnegative.')
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = {'seed': args.seed, 'max_graphs_per_dataset': args.max_graphs,
                'cifar_split': args.cifar_split, 'sampling': 'uniform without replacement',
                'graph_representation': 'undirected simple graph; isolated vertices retained', 'datasets': {}}
    rows = []
    for name in DATASETS:
        print(f'Loading {name}…', flush=True)
        rng = np.random.default_rng(args.seed)
        # Load the datasets here
        if name == 'REDDIT-BINARY':
            graphs, info = load_reddit(args.data_root, args.max_graphs, rng)
        else:
            graphs, info = load_cifar(args.data_root, args.max_graphs, rng, args.cifar_split)
        info['selected_graphs'] = len(graphs)
        info['label_counts_selected'] = label_counts([g[2] for g in graphs])
        metadata['datasets'][name] = info
        for i, (graph_id, split, label, n, edges) in enumerate(graphs):
            rows.append(dict(dataset=name, graph_id=graph_id, split=split, label=label,
                             **graph_stats(n, edges)))
            if (i + 1) % 500 == 0 or i + 1 == len(graphs):
                print(f'  {name}: {i + 1}/{len(graphs)} graphs analyzed', flush=True)
        del graphs
    frame = pd.DataFrame(rows)
    frame.to_csv(args.output / 'graph_stats.csv', index=False)
    # Creates a csv with the data for boxplots
    summarize(frame, ['dataset']).to_csv(args.output / 'summary.csv', index=False)
    summarize(frame, ['dataset', 'label']).to_csv(args.output / 'summary_by_class.csv', index=False)
    metadata['package_versions'] = {name: importlib.metadata.version(name) for name in
                                    ('numpy', 'pandas', 'igraph', 'torch', 'torch-geometric', 'matplotlib')}
    (args.output / 'manifest.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    plt = plotting()
    boxplots(plt, frame, SIZE_METRICS, args.output, '01_topology_analysis.png')
    boxplots(plt, frame, LOCAL_METRICS, args.output, '02_local_structure.png')
    histograms(plt, frame, args.output)
    boxplots(plt, frame, CLASS_METRICS, args.output, '04_reddit_struct_per_class.png', 'REDDIT-BINARY')
    boxplots(plt, frame, CLASS_METRICS, args.output, '05_cifar10_struct_per_class.png', 'CIFAR10')
    class_counts_plot(plt, frame, args.output)
    write_gallery(args.output, frame, metadata)
    print(f"Results: {args.output.resolve() / 'index.html'}", flush=True)


if __name__ == '__main__':
    main()
