"""Audit synthetic cuts and draw ten examples without training any model."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import tempfile

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'gtml-matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME', str(Path(tempfile.gettempdir()) / 'gtml-cache'))

import igraph as ig
import numpy as np
import pandas as pd

from experiments.oversquashing.generate_dataset import CATEGORY_ALIASES, CATEGORIES, DEFAULT_DATA, ROOT, load_dataset
from src.graph_stats import graph_stats as base_graph_stats


def plotting():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def graph_statistics(arrays, index):
    """Combine existing project statistics with task-specific cut diagnostics."""
    adj = arrays['adj'][index]
    n = len(adj)
    edges = np.stack(np.where(np.triu(adj, 1)), axis=1)
    stats = base_graph_stats(n, edges)
    graph = ig.Graph(n=n, edges=edges.tolist(), directed=False)
    target = int(arrays['target'][index])
    query = int(arrays['query_source'][index])
    source = arrays['source_mask'][index]
    side = arrays['side'][index]
    degree = adj.sum(1)
    cross = int(adj[np.ix_(side == 0, side == 1)].sum())
    volumes = [float(degree[side == s].sum()) for s in (0, 1)]
    distances = np.asarray(graph.distances(source=[target])[0])[source]
    a = adj + np.eye(n)
    inv = 1 / np.sqrt(a.sum(1))
    operator = a * inv[:, None] * inv[None, :]
    propagation = np.linalg.matrix_power(operator, 3)[target]
    stats.update({
        'cut_edges': cross, 'cut_conductance': cross / min(volumes),
        'articulation_points': len(graph.articulation_points()),
        'source_target_distance_min': float(distances.min()),
        'source_target_distance_max': float(distances.max()),
        'sources_reachable_in_3': float((distances <= 3).mean()),
        'query_target_edge_connectivity': graph.edge_connectivity(query, target),
        'sources_per_cut_edge': int(source.sum()) / cross,
        'linear_gcn3_source_mass': float(propagation[source].sum()),
        'linear_gcn3_query_weight': float(propagation[query]),
    })
    return stats


def audit(manifest, splits):
    """Reject leakage, broken retrieval labels, and mismatched paired conditions."""
    seen_families, seen_signatures = set(), set()
    sources = manifest['sources']
    report = {}
    for split, arrays in splits.items():
        families = set(map(int, arrays['family']))
        signatures = set(arrays['value_signature'].tolist())
        if families & seen_families or signatures & seen_signatures:
            raise ValueError('Leakage across splits: repeated family or bit vector.')
        seen_families.update(families)
        seen_signatures.update(signatures)
        adj, x = arrays['adj'], arrays['x']
        if not np.isfinite(x).all() or not np.isfinite(adj).all():
            raise ValueError('Non-finite data.')
        if not np.isin(adj, [0, 1]).all() or not np.array_equal(adj, adj.transpose(0, 2, 1)):
            raise ValueError('Adjacency is not binary or symmetric.')
        if np.diagonal(adj, axis1=1, axis2=2).any():
            raise ValueError('Self-loops found in raw data.')
        for i in range(len(x)):
            query, target = arrays['query_source'][i], arrays['target'][i]
            if not arrays['source_mask'][i, query] or arrays['source_mask'][i, target]:
                raise ValueError('Invalid source or target.')
            if int(x[i, query, 0] > 0) != arrays['y'][i]:
                raise ValueError('Label does not match the queried source.')
            if x[i, target, 0] != 0 or not np.array_equal(x[i, query, 1:1 + sources], x[i, target, 1:1 + sources]):
                raise ValueError('Inconsistent query or answer exposed at the target.')
        for family in families:
            members = np.flatnonzero(arrays['family'] == family)
            if len(members) != 12:
                raise ValueError('Each family must contain twelve examples.')
            for counterfactual in (0, 1):
                for label in (0, 1):
                    ids = members[(arrays['y'][members] == label) &
                                  (arrays['counterfactual'][members] == counterfactual)]
                    ids = ids[np.argsort(arrays['category'][ids])]
                    if len(ids) != 3 or not np.array_equal(arrays['category'][ids], np.arange(3)):
                        raise ValueError('Missing categories within a family.')
                    if not all(np.array_equal(x[ids[0]], x[j]) for j in ids):
                        raise ValueError('Features differ across paired conditions.')
                    if not (np.all(adj[ids[2]] <= adj[ids[1]]) and np.all(adj[ids[1]] <= adj[ids[0]])):
                        raise ValueError('Cuts must be nested.')
            for i in members[arrays['counterfactual'][members] == 0]:
                j = members[(arrays['counterfactual'][members] == 1) &
                            (arrays['query_source'][members] == arrays['query_source'][i]) &
                            (arrays['category'][members] == arrays['category'][i])]
                if len(j) != 1:
                    raise ValueError('Missing counterfactual pair.')
                j = int(j[0])
                if (not np.array_equal(x[i, :, 1:], x[j, :, 1:])
                        or not np.array_equal(x[i, :, 0], -x[j, :, 0])
                        or not np.array_equal(adj[i], adj[j]) or arrays['y'][i] == arrays['y'][j]):
                    raise ValueError('Invalid counterfactual pair.')
        report[split] = {'families': len(families), 'graphs': len(x),
                         'positive_fraction': float(arrays['y'].mean()),
                         'query_only_optimal_accuracy': 0.5,
                         'graphs_per_category': {name: int((arrays['category'] == k).sum())
                                                 for k, name in enumerate(CATEGORIES)}}
    return {'passed': True, 'splits': report,
            'interpretation': 'Structural conditions verified; oversquashing in trained models is not guaranteed.'}


def draw_graph(ax, arrays, i, sources):
    """Use role-based columns, with a consistent layout across paired cuts."""
    from matplotlib.collections import LineCollection
    x, adj = arrays['x'][i], arrays['adj'][i]
    roles = x[:, sources + 1:sources + 6].argmax(1)
    positions = np.zeros((len(x), 2))
    for role, column in enumerate((-2., -.65, .65, 2., 2.)):
        ids = np.flatnonzero(roles == role)
        positions[ids, 0] = column
        positions[ids, 1] = np.linspace(-1, 1, len(ids)) if len(ids) > 1 else 0
    target = int(arrays['target'][i])
    positions[target] = (2.55, 0)
    edges = np.stack(np.where(np.triu(adj, 1)), axis=1)
    crossing = arrays['side'][i, edges[:, 0]] != arrays['side'][i, edges[:, 1]]
    for mask, color, width in ((~crossing, '#b7c4ce', .5), (crossing, '#222222', 1.4)):
        ax.add_collection(LineCollection(positions[edges[mask]], colors=color, linewidths=width, alpha=.7))
    colors = np.full(len(x), '#537a9b', dtype=object)
    source = arrays['source_mask'][i]
    colors[source & (x[:, 0] < 0)] = '#d77c46'
    colors[source & (x[:, 0] > 0)] = '#80b6d4'
    colors[target] = '#159b8f'
    ax.scatter(*positions.T, c=colors, s=35, edgecolors='white', linewidths=.5, zorder=3)
    query = int(arrays['query_source'][i])
    ax.scatter(*positions[query], s=95, facecolors='none', edgecolors='#a92883', linewidths=2, zorder=4)
    ax.text(2.55, .14, 'u', ha='center', fontsize=11)
    name = CATEGORIES[int(arrays['category'][i])]
    ax.set_title(f"{name} · {arrays['cut_edges'][i]} connections · label {arrays['y'][i]}", fontsize=10)
    ax.set_xlim(-2.3, 2.9)
    ax.set_ylim(-1.25, 1.3)
    ax.axis('off')


def plot_examples(output, arrays, sources):
    """Show three matched triplets and one extra example: ten graphs in total."""
    plt = plotting()
    families = np.unique(arrays['family'])
    chosen = []
    for family in families:
        for label in (0, 1):
            for category in range(3):
                ids = np.flatnonzero((arrays['family'] == family) & (arrays['y'] == label)
                                     & (arrays['counterfactual'] == 0)
                                     & (arrays['category'] == category))
                chosen.extend(ids[:1].tolist())
                if len(chosen) == 10:
                    break
            if len(chosen) == 10:
                break
        if len(chosen) == 10:
            break
    fig, axes = plt.subplots(4, 3, figsize=(15, 13))
    for ax, i in zip(axes.flat, chosen):
        draw_graph(ax, arrays, i, sources)
    for ax in list(axes.flat)[len(chosen):]:
        ax.axis('off')
    fig.suptitle(f'{len(chosen)} examples · same information, different cuts', fontsize=17)
    fig.text(.5, .025, 'Sources: orange = bit 0, light blue = bit 1 · purple ring = queried source\n'
             'Target u: green · edges between groups: black · prediction is at the target node',
             ha='center', fontsize=11)
    fig.tight_layout(rect=(0, .065, 1, .95))
    fig.savefig(output / 'examples_10.png', dpi=150)
    plt.close(fig)
    with (output / 'examples.json').open('w') as f:
        json.dump([{'split': 'train', 'index': int(i), 'family': int(arrays['family'][i]),
                    'category': CATEGORIES[arrays['category'][i]]} for i in chosen], f, indent=2)


def plot_statistics(output, frame):
    frame = frame.assign(category=frame['category'].replace(CATEGORY_ALIASES))
    plt = plotting()
    metrics = [('cut_edges', 'Edges between groups'), ('cut_conductance', 'Cut conductance'),
               ('sources_per_cut_edge', 'Sources / cut edge'),
               ('source_target_distance_max', 'Maximum source-to-target distance'),
               ('linear_gcn3_source_mass', 'Linear GCN propagation, 3 steps'),
               ('bridge_fraction', 'Fraction of bridge edges')]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, (metric, title) in zip(axes.flat, metrics):
        groups = [frame.loc[frame.category == c, metric] for c in CATEGORIES]
        ax.bar(CATEGORIES, [v.mean() for v in groups], color=['#53a98c', '#daa448', '#cf6a60'])
        ax.set_title(title, fontsize=11)
        ax.set_ylim(bottom=0)
    fig.suptitle('Descriptive statistics do not establish oversquashing', fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(output / 'statistics.png', dpi=150)
    plt.close(fig)


def plot_training(output, metrics, history):
    """Plot accuracy by cut and validation learning curves, with seed variation."""
    plt = plotting()
    models = list(dict.fromkeys(row['model'] for row in metrics))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7))
    for name in models:
        means, stds = [], []
        for category in CATEGORIES:
            values = [r['accuracy'] for r in metrics if r['model'] == name and
                      r['split'] == 'test' and CATEGORY_ALIASES.get(r['category'], r['category']) == category]
            means.append(np.mean(values))
            stds.append(np.std(values, ddof=1) if len(values) > 1 else 0)
        axes[0].errorbar(CATEGORIES, means, yerr=stds, marker='o', capsize=3, label=name)
        seeds = sorted({r['seed'] for r in history if r['model'] == name})
        for j, seed in enumerate(seeds):
            rows = [r for r in history if r['model'] == name and r['seed'] == seed]
            axes[1].plot([r['epoch'] for r in rows], [r['val_accuracy'] for r in rows],
                         label=f'{name} (seed {seed})', alpha=.8)
    axes[0].axhline(.5, color='gray', linestyle='--', label='Chance (50%)')
    control = metrics[0].get('graph_control', 'original')
    interface = metrics[0].get('task_interface', 'raw')
    head_activation = metrics[0].get('head_activation', 'relu')
    warmup_epochs = metrics[0].get('warmup_epochs', 0)
    category_label = 'Graph category before adding direct edges' if control == 'direct' else 'Bottleneck severity'
    axes[0].set(title='Test accuracy at the target node', xlabel=category_label, ylim=(0, 1.03))
    axes[1].set(title='Validation during main training', xlabel='Epoch (after optional warm-up)', ylim=(0, 1.03))
    for ax in axes:
        ax.set_ylabel('Accuracy')
        ax.legend(fontsize=8)
    fig.suptitle(f'TOGL H0 · {interface} · graphs: {control} · head: {head_activation} · warm-up: {warmup_epochs} epochs', fontsize=11)
    fig.tight_layout()
    fig.savefig(output / 'accuracy.png', dpi=150)
    plt.close(fig)


def run(data, output=None):
    manifest, splits = load_dataset(data)
    checks = audit(manifest, splits)
    rows = []
    for split, arrays in splits.items():
        for i in range(len(arrays['y'])):
            stats = graph_statistics(arrays, i)
            if stats['components'] != 1 or stats['source_target_distance_min'] != 3 or stats['source_target_distance_max'] != 3:
                raise ValueError('Disconnected graph or source-to-target distance differs from three.')
            if stats['cut_edges'] != arrays['cut_edges'][i]:
                raise ValueError('Incorrect cut edge count.')
            rows.append({'split': split, 'index': i, 'family': int(arrays['family'][i]),
                         'counterfactual': int(arrays['counterfactual'][i]),
                         'category': CATEGORIES[arrays['category'][i]], 'label': int(arrays['y'][i]), **stats})
    output = output or ROOT / 'artifacts' / 'stats' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output.mkdir(parents=True, exist_ok=False)
    frame = pd.DataFrame(rows)
    frame.to_csv(output / 'graph_stats.csv', index=False)
    numeric = [c for c in frame if c not in ('split', 'index', 'family', 'category', 'counterfactual')]
    summary = frame.groupby(['split', 'category'])[numeric].agg(['mean', 'std', 'min', 'max'])
    summary.columns = ['_'.join(c) for c in summary.columns]
    summary.to_csv(output / 'summary.csv')
    checks['all_source_target_distances_equal_3'] = True
    checks['dataset_manifest'] = manifest
    (output / 'audit.json').write_text(json.dumps(checks, indent=2, ensure_ascii=False) + '\n')
    plot_examples(output, splits['train'], manifest['sources'])
    plot_statistics(output, frame)
    print(f'Statistics and 10 examples: {output}\nAudit passed: disjoint splits, consistent labels, distances = 3.')
    print('Linear propagation scores are structural indicators, not measurements of the trained model.')
    return output


def main():
    parser = argparse.ArgumentParser(description='Dataset audit, connectivity statistics and ten examples.')
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    try:
        run(args.data, args.output)
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
