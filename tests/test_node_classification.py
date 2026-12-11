"""Check variable-size batching, label masks and benchmark metric aggregation."""
import unittest

import torch

from experiments.node_classification.datasets import batch_graphs
from experiments.node_classification.train import epoch_metrics
from experiments.oversquashing.train import MODEL_NAMES, NodeGCN


def path_graph(size):
    left = torch.arange(size - 1)
    right = left + 1
    edges = torch.stack([torch.cat([left, right]), torch.cat([right, left])])
    x = torch.zeros(size, 6)
    x[0, 0] = 1
    return x, edges, torch.arange(size) % 2


class NodeClassificationTests(unittest.TestCase):
    def test_batch_preserves_individual_graph_logits(self):
        graphs = [path_graph(3), path_graph(7)]
        for name in MODEL_NAMES:
            with self.subTest(name=name):
                torch.manual_seed(0)
                model = NodeGCN(name, 6, 6).eval()
                with torch.no_grad():
                    joint = model(*batch_graphs(graphs, 'CLUSTER', model.topo is not None)[:3])
                    for i, graph in enumerate(graphs):
                        single = model(*batch_graphs([graph], 'CLUSTER', model.topo is not None)[:3])
                        torch.testing.assert_close(joint[i, :len(graph[0])], single[0])

    def test_metrics_exclude_padding_and_score_hidden_communities(self):
        graphs = [path_graph(3), path_graph(5)]
        model = NodeGCN('GCN-3', 6, 6)
        with torch.no_grad():
            model.head[-1].weight.zero_()
            model.head[-1].bias.zero_()
        # Constant class zero is correct for both revealed nodes and 3/6 hidden nodes.
        for batch_size in (1, 2):
            stats = epoch_metrics(model, graphs, range(2), 'CLUSTER', torch.ones(6), batch_size)
            self.assertEqual(stats['nodes_total'], 8)
            self.assertEqual(stats['nodes_scored'], 6)
            self.assertEqual(stats['accuracy'], 3 / 6)
            self.assertEqual(stats['accuracy_all_nodes'], 5 / 8)
            self.assertEqual(stats['balanced_accuracy'], .5)
        _, _, _, labels, mask = batch_graphs(graphs, 'PATTERN', False)
        self.assertEqual(int(mask.sum()), 8)
        self.assertTrue(torch.equal(mask, labels >= 0))
