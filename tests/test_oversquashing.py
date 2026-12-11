"""Validate task semantics, graph reachability, and differentiable H0 pairings."""
import tempfile
import unittest
import contextlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from experiments.oversquashing.generate_dataset import CATEGORIES, LEGACY_CATEGORIES, generate, load_dataset
from experiments.oversquashing.graph_stats import audit, graph_statistics
from experiments.oversquashing.train import TargetGCN, TOGLH0, batch, h0_pair_indices, prepare, run


class DatasetTests(unittest.TestCase):
    def test_paired_cuts_reachability_balance_and_no_split_leakage(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'dataset'
            generate(root, 4, 2, 2, sources=8, gateways=3, seed=4)
            manifest, splits = load_dataset(root)
            self.assertEqual(manifest['categories'], list(CATEGORIES))
            self.assertTrue(audit(manifest, splits)['passed'])
            for arrays in splits.values():
                # Identical target features and topology carry both labels.
                for family in np.unique(arrays['family']):
                    members = np.flatnonzero(arrays['family'] == family)
                    for query in np.unique(arrays['query_source'][members]):
                        ids = members[(arrays['query_source'][members] == query) & (arrays['category'][members] == 0)]
                        self.assertEqual(len(ids), 2)
                        self.assertEqual(int(arrays['y'][ids].sum()), 1)
                        np.testing.assert_array_equal(arrays['x'][ids[0], arrays['target'][ids[0]]],
                                                      arrays['x'][ids[1], arrays['target'][ids[1]]])
                for i, y in enumerate(arrays['y']):
                    x = arrays['x'][i]
                    query_key = x[arrays['target'][i], 1:9].argmax()
                    # An oracle must match keys, not use the stored query_source.
                    candidates = np.flatnonzero(arrays['source_mask'][i])
                    source = candidates[x[candidates, 1:9].argmax(1) == query_key].item()
                    self.assertEqual(int(x[source, 0] > 0), y)
                    self.assertEqual(x[arrays['source_mask'][i], 0].sum(), 0)
                    stats = graph_statistics(arrays, i)
                    self.assertEqual(stats['source_target_distance_min'], 3)
                    self.assertEqual(stats['source_target_distance_max'], 3)
                    self.assertEqual(stats['cut_edges'], (9, 3, 1)[arrays['category'][i]])
            # Repeated generation is deterministic and cannot overwrite a run.
            other = Path(temp) / 'other'
            generate(other, 4, 2, 2, sources=8, gateways=3, seed=4)
            _, reproduced = load_dataset(other)
            for key in splits['train']:
                np.testing.assert_array_equal(splits['train'][key], reproduced['train'][key])
            with self.assertRaises(FileExistsError):
                generate(root, 4, 2, 2, sources=8, gateways=3, seed=4)
            # Legacy names remain readable without changing data or provenance.
            manifest['categories'] = list(LEGACY_CATEGORIES)
            manifest['cut_edges'] = dict(zip(LEGACY_CATEGORIES, (9, 3, 1)))
            manifest_path = root / 'manifest.json'
            manifest_path.write_text(json.dumps(manifest))
            saved_manifest = manifest_path.read_bytes()
            legacy_manifest, legacy_splits = load_dataset(root)
            self.assertEqual(legacy_manifest, manifest)
            self.assertEqual(manifest_path.read_bytes(), saved_manifest)
            for split in splits:
                for key in splits[split]:
                    np.testing.assert_array_equal(splits[split][key], legacy_splits[split][key])
            with (root / 'train.npz').open('ab') as f:
                f.write(b'changed')
            with self.assertRaises(ValueError):
                load_dataset(root)


class PersistenceTests(unittest.TestCase):
    def test_path_has_expected_nonzero_and_diagonal_bars(self):
        # The component born at .2 merges into the one born at 0 at level .8.
        values = np.array([[[0.], [.8], [.2]]])
        edges = [np.array([[0, 1], [1, 2]])]
        indices = h0_pair_indices(values, edges)
        np.testing.assert_array_equal(indices[0, :, 0], [1, 1, 1])
        # The new low edge merges the second component already at its birth.
        triangle = h0_pair_indices(values, [np.array([[0, 1], [1, 2], [0, 2]])])
        np.testing.assert_array_equal(triangle[0, :, 0], [1, 1, 2])

    def test_gradients_follow_birth_and_death_values(self):
        values = torch.tensor([[[.1], [.8], [.3]]], dtype=torch.double, requires_grad=True)
        edges = [np.array([[0, 1], [1, 2]])]

        def intervals(f):
            ids = torch.from_numpy(h0_pair_indices(f.detach().numpy(), edges))
            return torch.stack((f, torch.gather(f, 1, ids)), -1)

        self.assertTrue(torch.autograd.gradcheck(intervals, (values,)))
        intervals(values).sum().backward()
        torch.testing.assert_close(values.grad.flatten(), torch.tensor([1., 4., 1.], dtype=torch.double))

    def test_disconnected_components_do_not_share_terminal_values(self):
        values = np.array([[[.1], [.3], [.7]]])
        ids = h0_pair_indices(values, [np.array([[0, 1]])])
        np.testing.assert_array_equal(ids[0, :, 0], [1, 1, 2])


class ModelTests(unittest.TestCase):
    def test_leaky_head_keeps_gradient_for_negative_preactivations(self):
        """Exercise the actual prediction head without optimizer steps."""
        for activation, expected_slope in (('relu', 0.), ('leaky_relu', .1)):
            model = TargetGCN('GCN-3', features=15, width=4, head_activation=activation)
            with torch.no_grad():
                model.head[0].weight.copy_(torch.eye(4))
                model.head[0].bias.fill_(-2.)
                model.head[2].weight.fill_(1.)
                model.head[2].bias.zero_()
            target_embedding = torch.zeros(1, 4, requires_grad=True)
            gradient = torch.autograd.grad(model.head(target_embedding).sum(), target_embedding)[0]
            torch.testing.assert_close(gradient, torch.full_like(gradient, expected_slope))

    def test_keyed_interface_can_retrieve_every_bit_without_training(self):
        """A constructive weight assignment proves task expressibility.

        Positive and negative values travel in separate key-specific channels.
        This is an oracle weight construction, not a trained performance result.
        """
        with tempfile.TemporaryDirectory() as temp:
            generate(Path(temp) / 'data', 2, 1, 1, sources=8, gateways=3)
            _, splits = load_dataset(Path(temp) / 'data')
            data = prepare(splits['train'])
            for name in ('GCN-3', 'GCN-4', 'GCN-3-TOGL-1'):
                model = TargetGCN(name, features=15, width=16, task_interface='keyed').eval()
                with torch.no_grad():
                    for p in model.parameters():
                        p.zero_()
                    model.encoder[0].weight[:8, 15:] = torch.eye(8)
                    model.encoder[0].weight[8:, 15:] = -torch.eye(8)
                    model.encoder[2].weight.copy_(torch.eye(16))
                    for conv in model.convs:
                        conv.weight.copy_(torch.eye(16))
                    if model.extra is not None:
                        model.extra.weight.copy_(torch.eye(16))
                    model.head[0].weight.copy_(torch.eye(16))
                    model.head[2].weight[:, :8] = torch.eye(8)
                    model.head[2].weight[:, 8:] = -torch.eye(8)
                    logits = model(*batch(data, np.arange(len(data['y']))))
                    torch.testing.assert_close((logits > 0).float(), data['y'])
                # Perturbations must traverse the explicit binding, too.
                x, a, target, edges = batch(data, [0])
                x = x.clone().requires_grad_(True)
                result = model(x, a, target, edges)
                derivative = torch.autograd.grad(result.sum(), x)[0]
                queried = int(splits['train']['query_source'][0])
                self.assertGreater(float(derivative[0, queried, 0].abs()), 0)

    def test_direct_control_uses_all_sources_and_preserves_raw_graphs(self):
        with tempfile.TemporaryDirectory() as temp:
            generate(Path(temp) / 'data', 2, 1, 1, sources=8, gateways=3)
            _, splits = load_dataset(Path(temp) / 'data')
            raw = splits['train']
            saved_adj = raw['adj'].copy()
            data = prepare(raw, graph_control='direct')
            np.testing.assert_array_equal(raw['adj'], saved_adj)
            torch.testing.assert_close(data['y'], torch.from_numpy(raw['y']).float())
            for i, target in enumerate(raw['target']):
                source = np.flatnonzero(raw['source_mask'][i])
                self.assertTrue(torch.all(data['operator'][i, target, source] > 0))
                self.assertTrue(torch.all(data['operator'][i, source, target] > 0))

    def test_node_permutation_equivariance_and_batch_isolation(self):
        with tempfile.TemporaryDirectory() as temp:
            generate(Path(temp) / 'data', 2, 1, 1, sources=8, gateways=3)
            _, splits = load_dataset(Path(temp) / 'data')
            data = prepare(splits['train'])
            configurations = [(name, interface) for name in ('GCN-3', 'GCN-4', 'GCN-3-TOGL-1')
                              for interface in ('raw', 'keyed')]
            for name, interface in configurations:
                torch.manual_seed(7)
                model = TargetGCN(name, 15, width=8, task_interface=interface).eval()
                x, a, target, edges = batch(data, [0, 1])
                expected = model(x, a, target, edges)
                torch.testing.assert_close(expected[:1], model(*batch(data, [0])))
                permutation = np.random.default_rng(2).permutation(x.shape[1])
                inverse = np.argsort(permutation)
                new_edges = [np.stack(np.where(np.triu(splits['train']['adj'][i][np.ix_(permutation, permutation)], 1)), 1)
                             for i in (0, 1)]
                actual = model(x[:, permutation], a[:, permutation][:, :, permutation],
                               torch.as_tensor(inverse[target]), new_edges)
                torch.testing.assert_close(expected, actual, rtol=1e-4, atol=1e-6)
                changed = x.clone()
                changed[1] += 10
                torch.testing.assert_close(expected[0], model(changed, a, target, edges)[0])

            # Two local steps cannot read any source value three hops away.
            model = TargetGCN('GCN-3', 15, width=8).eval()
            x, a, target, _ = batch(data, [0])
            changed = x.clone()
            changed[0, splits['train']['source_mask'][0], 0] *= -1

            def two_steps(features):
                h = model.encoder(features)
                for conv in model.convs[:2]:
                    h = h + torch.relu(conv(torch.bmm(a, h)))
                return h[0, target.item()]

            torch.testing.assert_close(two_steps(x), two_steps(changed))

    def test_togl_filtrations_receive_training_gradients(self):
        torch.manual_seed(2)
        layer = TOGLH0(8, filtrations=2)
        h = torch.randn(1, 4, 8, requires_grad=True)
        edges = [np.array([[0, 1], [1, 2], [2, 3]])]
        layer(h, edges).square().sum().backward()
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in layer.filtration.parameters()), 0)


class WarmupProtocolTests(unittest.TestCase):
    def test_stage_order_train_only_and_weight_transfer_without_optimization(self):
        """Mock epoch updates: validate orchestration without any training."""
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temp)
            generate(root / 'data', 2, 1, 1, sources=8, gateways=3)
            args = SimpleNamespace(data=root / 'data', output=root / 'run', threads=1,
                                   graph_control='original', task_interface='keyed', head_activation='relu',
                                   warmup_epochs=2, epochs=1, patience=1, seeds=[0], width=8,
                                   filtrations=2, lr=.003, weight_decay=1e-5, diagnostic_graphs=0, batch_size=8)
            calls, warmup_optimizers = [], {}

            def fake_epoch(model, data, optimizer, order, batch_size):
                phase = len(calls) % 3
                families = set(data['arrays']['family'].tolist())
                self.assertEqual(families, {0, 1})
                self.assertEqual(set(order.tolist()), set(range(len(data['y']))))
                for i, target in enumerate(data['arrays']['target']):
                    values = data['operator'][i, target, data['arrays']['source_mask'][i]]
                    self.assertTrue(torch.all(values > 0) if phase < 2 else torch.all(values == 0))
                marker = model.encoder[0].bias
                if phase == 0:
                    warmup_optimizers[id(model)] = optimizer
                else:
                    torch.testing.assert_close(marker, torch.full_like(marker, 7.))
                    if phase == 1:
                        self.assertIs(optimizer, warmup_optimizers[id(model)])
                    else:
                        self.assertIsNot(optimizer, warmup_optimizers[id(model)])
                # A sentinel stands in for learned weights; no loss or optimizer
                # update is computed by this test.
                with torch.no_grad():
                    marker.fill_(7.)
                calls.append(phase)
                return .69, .5

            def fake_evaluate(model, data, batch_size):
                size = len(data['y'])
                return np.full(size, .5), np.full(size, .69), data['arrays']['y'] == 1

            with patch('experiments.oversquashing.train.train_epoch', side_effect=fake_epoch), \
                    patch('experiments.oversquashing.train.evaluate', side_effect=fake_evaluate), \
                    patch('experiments.oversquashing.graph_stats.plot_training'):
                output = run(args)
            self.assertEqual(calls, [0, 1, 2] * 3)
            for name in ('GCN-4', 'GCN-3', 'GCN-3-TOGL-1'):
                warmup = torch.load(output / f'{name}_seed0_warmup.pt', weights_only=True)
                selected = torch.load(output / f'{name}_seed0.pt', weights_only=True)
                self.assertEqual(warmup['graph_control'], 'direct')
                self.assertEqual(selected['graph_control'], 'original')
                self.assertEqual(selected['warmup_epochs'], 2)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
