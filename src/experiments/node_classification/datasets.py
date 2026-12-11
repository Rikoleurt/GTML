"""Read the local PyG benchmark splits and batch graphs of different sizes."""
from pathlib import Path

import torch
from torch_geometric.data import Data

from experiments.oversquashing.train import normalized_adjacency


CLASSES = {'PATTERN': 2, 'CLUSTER': 6}
SPLITS = ('train', 'val', 'test')


class GraphSplit:
    """Memory-map a PyG split with graph-local edge indices and native features."""

    def __init__(self, root, name, split, limit=None):
        self.path = Path(root) / name / name / 'processed' / f'{split}_data.pt'
        if not self.path.is_file():
            raise FileNotFoundError(f'Missing {self.path}. Supply the prepared benchmark with --data.')
        with torch.serialization.safe_globals([Data]):
            stored = torch.load(self.path, map_location='cpu', mmap=True, weights_only=True)
        data, slices = stored[:2]
        if isinstance(data, Data):
            # Older PyG files store attributes directly on Data, before GlobalStorage existed.
            data = data.to_dict() if '_store' in vars(data) else vars(data)
        self.x = data['x']
        self.y = data['y'].view(-1)
        self.edges = data['edge_index']
        self.nodes = slices['x']
        self.edge_offsets = slices['edge_index']
        if (self.x.ndim != 2 or len(self.x) != len(self.y) or
                not torch.equal(self.nodes, slices['y']) or len(self.nodes) != len(self.edge_offsets)):
            raise ValueError(f'Expected one label per node in {self.path}.')
        self.full_count = len(self.nodes) - 1
        self.count = min(self.full_count, limit) if limit is not None else self.full_count
        if self.count < 1:
            raise ValueError(f'Empty selection in {self.path}.')

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        lo, hi = self.nodes[index:index + 2].tolist()
        left, right = self.edge_offsets[index:index + 2].tolist()
        return self.x[lo:hi], self.edges[:, left:right], self.y[lo:hi]


def batch_graphs(graphs, name, with_topology):
    """Pad with isolated vertices. Masks exclude padding and revealed CLUSTER seeds."""
    size = max(len(x) for x, _, _ in graphs)
    x = torch.zeros(len(graphs), size, graphs[0][0].shape[1])
    labels = torch.full((len(graphs), size), -1, dtype=torch.long)
    adjacency = torch.zeros(len(graphs), size, size)
    edges = []
    for i, (features, edge_index, y) in enumerate(graphs):
        n = len(features)
        x[i, :n] = features
        labels[i, :n] = y
        adjacency[i, edge_index[0], edge_index[1]] = 1
        if with_topology:
            # Use the same upper-triangle ordering as the oversquashing model.
            edges.append(adjacency[i, :n, :n].triu(1).nonzero().numpy())
    task_mask = labels >= 0
    if name == 'CLUSTER':
        task_mask &= ~x.bool().any(dim=-1)
    return x, normalized_adjacency(adjacency), edges, labels, task_mask
