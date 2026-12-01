"""Generate paired graph cuts for binary prediction at one target node.

Run from the repository root with python -m oversquashing.generate_dataset.
This is a synthetic key/value retrieval task, not the original NeighborsMatch.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / 'artifacts' / 'dataset'
CATEGORIES = ('low', 'medium', 'high')
# Retain aliases for datasets and results generated before the English labels.
LEGACY_CATEGORIES = ('faible', 'moyen', 'eleve')
CATEGORY_ALIASES = dict(zip(LEGACY_CATEGORIES, CATEGORIES))
SCHEMA_VERSION = 2


def file_hash(path):
    """Hash a file for provenance and dataset identity checks."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_family(rng, sources, gateways, family_id, seen):
    """Build twelve examples: two queries, two bit states, three nested cuts.

    All sources connect to gateway zero and one other left gateway. The target
    connects to every right gateway, so every source-target distance is three
    for every cut. Node numbering is randomly permuted identically in a family.
    """
    while True:
        bits = np.zeros(sources, dtype=np.int64)
        bits[rng.choice(sources, sources // 2, replace=False)] = 1
        signature = ''.join(map(str, bits))
        if signature not in seen:
            seen.update((signature, ''.join(str(1 - b) for b in bits)))
            break
    n = 2 * (sources + gateways)
    left = np.arange(sources, sources + gateways)
    right = np.arange(sources + gateways, sources + 2 * gateways)
    receivers = np.arange(sources + 2 * gateways, n)
    target = int(receivers[0])
    adjacency = np.zeros((n, n), dtype=np.float32)

    def connect(a, b):
        adjacency[a, b] = adjacency[b, a] = 1

    # Shuffle balanced assignments so gateway populations remain comparable.
    left_assign = np.resize(np.arange(1, gateways), sources)
    right_assign = np.resize(np.arange(1, gateways), sources - 1)
    rng.shuffle(left_assign)
    rng.shuffle(right_assign)
    for u, other in enumerate(left_assign):
        connect(u, left[0])
        connect(u, left[other])
    for u, other in zip(receivers[1:], right_assign):
        connect(u, right[0])
        connect(u, right[other])
    for v in right:
        connect(target, v)

    # Nested cuts: one edge, a matching, then the complete gateway bipartite cut.
    cut_edges = [(int(left[i]), int(right[i])) for i in range(gateways)]
    extras = [(int(a), int(b)) for a in left for b in right if (int(a), int(b)) not in cut_edges]
    rng.shuffle(extras)
    cut_edges += extras
    counts = (gateways * gateways, gateways, 1)
    side = np.zeros(n, dtype=np.int64)
    side[sources + gateways:] = 1
    source_mask = np.arange(n) < sources
    # Features: value, key/query one-hot, five roles, independent continuous tag.
    x = np.zeros((n, sources + 7), dtype=np.float32)
    x[:sources, 0] = 2 * bits - 1
    x[:sources, 1:sources + 1] = np.eye(sources)
    role = sources + 1
    x[:sources, role] = 1
    x[left, role + 1] = 1
    x[right, role + 2] = 1
    x[target, role + 3] = 1
    x[receivers[1:], role + 4] = 1
    x[:, -1] = rng.uniform(-1, 1, n)
    permutation = rng.permutation(n)
    inverse = np.argsort(permutation)
    examples = []
    for label in (0, 1):
        query = int(rng.choice(np.flatnonzero(bits == label)))
        for counterfactual in (0, 1):
            features = x.copy()
            features[target, 1 + query] = 1
            if counterfactual:
                features[:, 0] *= -1
            for category, count in enumerate(counts):
                adj = adjacency.copy()
                for a, b in cut_edges[:count]:
                    adj[a, b] = adj[b, a] = 1
                examples.append({
                    'x': features[permutation], 'adj': adj[np.ix_(permutation, permutation)],
                    'y': label ^ counterfactual, 'target': int(inverse[target]),
                    'source_mask': source_mask[permutation], 'side': side[permutation],
                    'query_source': int(inverse[query]), 'counterfactual': counterfactual,
                    'category': category, 'family': family_id, 'cut_edges': count,
                    'value_signature': signature if not counterfactual else ''.join(str(1 - b) for b in bits),
                })
    return examples


def generate(output, train_families=128, val_families=32, test_families=32,
             sources=16, gateways=4, seed=0):
    """Save numeric NPZ files; related queries and cuts never cross splits."""
    import math
    counts = (train_families, val_families, test_families)
    if min(counts) < 1 or sources < 4 or sources % 2 or not 2 <= gateways <= sources:
        raise ValueError('Required: families >= 1, even sources >= 4, 2 <= gateways <= sources.')
    capacity = math.comb(sources, sources // 2)
    if sum(counts) > capacity // 2:
        raise ValueError('Too many families for distinct bit vectors; increase --sources.')
    output = Path(output)
    if output.exists():
        raise FileExistsError(f'{output} already exists; choose another --output to preserve existing data.')
    output.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    seen, family_id, files = set(), 0, {}
    for split, count in zip(('train', 'val', 'test'), counts):
        examples = []
        for _ in range(count):
            examples.extend(make_family(rng, sources, gateways, family_id, seen))
            family_id += 1
        order = rng.permutation(len(examples))
        arrays = {key: np.asarray([examples[i][key] for i in order]) for key in examples[0]}
        path = output / f'{split}.npz'
        np.savez_compressed(path, **arrays)
        files[split] = {'families': count, 'graphs': len(examples), 'sha256': file_hash(path)}
    manifest = {
        'schema_version': SCHEMA_VERSION, 'seed': seed, 'sources': sources, 'gateways': gateways,
        'nodes': 2 * (sources + gateways), 'categories': list(CATEGORIES),
        'cut_edges': dict(zip(CATEGORIES, (gateways ** 2, gateways, 1))),
        'task': 'binary_key_value_retrieval_at_target', 'chance_accuracy': 0.5,
        'source_target_distance': 3, 'directed': False,
        'features': ['source_value', f'{sources} key/query channels',
                     'source, left_gateway, right_gateway, target, receiver', 'independent_tag'],
        'split_unit': 'family (bit vector and complement, both queries, all three cuts)',
        'counterfactual_control': 'For each fixed query and topology, both complementary bit vectors occur.',
        'dataset_origin': 'Fully synthetic; hub/cut motifs, not extracted REDDIT or IMDB graphs.',
        'limitations': ['Structural bottlenecks do not establish learned oversquashing.',
                        'Adding cut edges also changes degrees, cycles and GCN normalization.',
                        'Balanced bits prevent a source-majority shortcut; this is not NeighborsMatch.'],
        'files': files, 'numpy_version': np.__version__, 'generator_sha256': file_hash(__file__),
    }
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
    print(f'Dataset: {output}')
    for split, info in files.items():
        print(f"  {split}: {info['graphs']} graphs ({info['families']} families), balanced classes")
    return manifest


def load_dataset(directory):
    """Load generated arrays with pickle disabled and validate their provenance."""
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text())
    categories = tuple(manifest['categories'])
    if manifest['schema_version'] != SCHEMA_VERSION or categories not in (CATEGORIES, LEGACY_CATEGORIES):
        raise ValueError('Incompatible dataset format.')
    splits = {}
    for split in ('train', 'val', 'test'):
        path = directory / f'{split}.npz'
        if file_hash(path) != manifest['files'][split]['sha256']:
            raise ValueError(f'Hash mismatch for {path}.')
        with np.load(path, allow_pickle=False) as loaded:
            splits[split] = {key: loaded[key] for key in loaded.files}
    return manifest, splits


def main():
    parser = argparse.ArgumentParser(description='Synthetic bottleneck dataset: binary prediction at the target node.')
    parser.add_argument('--output', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--train-families', type=int, default=128)
    parser.add_argument('--val-families', type=int, default=32)
    parser.add_argument('--test-families', type=int, default=32)
    parser.add_argument('--sources', type=int, default=16)
    parser.add_argument('--gateways', type=int, default=4)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    if args.seed < 0:
        parser.error('--seed must be nonnegative.')
    try:
        generate(**vars(args))
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
