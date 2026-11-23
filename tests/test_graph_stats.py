"""Check graph invariants and local loaders on independently specified examples."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.graph_stats import graph_stats, load_reddit


class GraphStatisticsTests(unittest.TestCase):
    def test_triangle_tail_and_isolated_vertex(self):
        # A triangle with one attached leaf, plus an isolated fifth vertex.
        s = graph_stats(5, [(0, 1), (1, 2), (2, 0), (2, 3)])
        self.assertEqual(s['components'], 2)
        self.assertEqual(s['cycle_rank'], 1)
        self.assertAlmostEqual(s['largest_component_fraction'], .8)
        self.assertAlmostEqual(s['bridge_fraction'], .25)
        self.assertAlmostEqual(s['frac_in_2core'], .6)
        self.assertAlmostEqual(s['clustering'], 7 / 15)
        self.assertAlmostEqual(s['triangles_per_node'], .2)

    def test_duplicates_directions_and_loops_do_not_change_statistics(self):
        clean = [(0, 1), (1, 2), (2, 0)]
        noisy = clean + [(1, 0), (2, 1), (0, 2), (1, 1), (0, 1)]
        self.assertEqual(graph_stats(3, clean), graph_stats(3, noisy))

    def test_forest_and_edgeless_graph(self):
        tree = graph_stats(4, [(0, 1), (0, 2), (0, 3)])
        self.assertEqual(tree['cycle_rank'], 0)
        self.assertEqual(tree['bridge_fraction'], 1)
        self.assertEqual(tree['max_degree'], 3)
        empty = graph_stats(3, [])
        self.assertEqual(empty['components'], 3)
        self.assertEqual(empty['isolated_fraction'], 1)
        self.assertEqual(empty['largest_component_fraction'], 1 / 3)
        self.assertTrue(all(np.isfinite(v) for v in empty.values()))

    def test_independent_cycles_are_not_triangle_count(self):
        # K4 has four triangles but only three independent cycles.
        s = graph_stats(4, [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)])
        self.assertEqual(s['cycle_rank'], 3)
        self.assertEqual(s['triangles_per_node'], 1)

    def test_reddit_loader_keeps_graph_ids_labels_and_isolated_vertices(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / 'REDDIT-BINARY/REDDIT-BINARY/raw_cleaned'
            folder.mkdir(parents=True)
            fixtures = {'graph_indicator': '1\n1\n1\n2\n2\n',
                        'graph_labels': '-1\n1\n', 'A': '1,2\n2,1\n4,5\n5,4\n'}
            for suffix, content in fixtures.items():
                (folder / f'REDDIT-BINARY_{suffix}.txt').write_text(content)
            graphs, info = load_reddit(root, 0, np.random.default_rng(0))
            self.assertEqual(info['available_graphs'], 2)
            self.assertEqual([g[2] for g in graphs], [-1, 1])
            self.assertEqual([g[3] for g in graphs], [3, 2])
            self.assertEqual(graph_stats(graphs[0][3], graphs[0][4])['components'], 2)
            self.assertEqual(graph_stats(graphs[1][3], graphs[1][4])['edges'], 1)
            a, _ = load_reddit(root, 1, np.random.default_rng(7))
            b, _ = load_reddit(root, 1, np.random.default_rng(7))
            self.assertEqual(a[0][0], b[0][0])


if __name__ == '__main__':
    unittest.main()
