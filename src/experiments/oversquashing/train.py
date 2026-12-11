"""Train three small CPU models on the same target-node retrieval task.

TOGL is an explicitly scoped H0 variant: learned lower-star filtrations,
exact union-find pairings, local tuple vectorization, and a residual update.
There is no H1 branch, DeepSets broadcast, or graph-level prediction pooling.
"""
import argparse
import copy
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.oversquashing.generate_dataset import CATEGORIES, DEFAULT_DATA, ROOT, file_hash, load_dataset


MODEL_NAMES = ('GCN-4', 'GCN-3', 'GCN-3-TOGL-1')


def normalized_adjacency(adjacency):
    """Compute the symmetric GCN operator with one self-loop per vertex."""
    a = adjacency + torch.eye(adjacency.shape[-1], device=adjacency.device)
    inv = a.sum(-1).rsqrt()
    return a * inv.unsqueeze(-1) * inv.unsqueeze(-2)


def h0_pair_indices(values, edge_lists):
    """Return death-vertex indices for lower-star H0, including diagonal pairs.

    Pairing is discrete and computed on detached values. The selected birth and
    death values are subsequently gathered from live tensors for autograd.
    Equal births use vertex order as a deterministic tie-break. Essential bars
    end at the maximum filtration value of their connected component.
    """
    batch, nodes, filtrations = values.shape
    death = np.empty((batch, nodes, filtrations), dtype=np.int64)
    for b, edges in enumerate(edge_lists):
        for k in range(filtrations):
            f = values[b, :, k]
            parent = list(range(nodes))
            death[b, :, k] = np.arange(nodes)

            def find(u):
                while parent[u] != u:
                    parent[u] = parent[parent[u]]
                    u = parent[u]
                return u

            if len(edges):
                edge_values = np.maximum(f[edges[:, 0]], f[edges[:, 1]])
                for edge_id in np.argsort(edge_values, kind='stable'):
                    u, v = map(int, edges[edge_id])
                    a, c = find(u), find(v)
                    if a == c:
                        continue
                    if (f[a], a) > (f[c], c):
                        a, c = c, a
                    parent[c] = a
                    death[b, c, k] = u if f[u] >= f[v] else v
            maxima = {}
            for u in range(nodes):
                root = find(u)
                if root not in maxima or f[u] > f[maxima[root]]:
                    maxima[root] = u
            for root, maximum in maxima.items():
                death[b, root, k] = maximum
    return death


class TOGLH0(nn.Module):
    """A local H0 TOGL variant; see the package README for its scope."""

    def __init__(self, width, filtrations=2):
        super().__init__()
        self.filtration = nn.Sequential(nn.Linear(width, width), nn.ReLU(),
                                        nn.Linear(width, filtrations))
        self.vectorize = nn.Sequential(nn.Linear(2 * filtrations, width), nn.ReLU(),
                                       nn.Linear(width, width))

    def persistence(self, h, edges):
        """Recompute pairings for each forward pass; only topology is cached."""
        birth = self.filtration(h)
        indices = h0_pair_indices(birth.detach().cpu().numpy(), edges)
        indices = torch.as_tensor(indices, device=h.device)
        death = torch.gather(birth, 1, indices)
        return torch.stack((birth, death), dim=-1).flatten(-2)

    def forward(self, h, edges):
        return h + self.vectorize(self.persistence(h, edges))


class NodeGCN(nn.Module):
    """Shared dense GCN backbone with a prediction head applied to each node."""

    def __init__(self, name, features, outputs, width=32, filtrations=2, head_activation='relu'):
        super().__init__()
        if name not in MODEL_NAMES:
            raise ValueError(f'Unknown model: {name}')
        if head_activation not in ('relu', 'leaky_relu'):
            raise ValueError(f'Unknown head activation: {head_activation}')
        self.head_activation = head_activation
        # Initialize shared modules before TOGL so paired seeds share weights.
        self.encoder = nn.Sequential(nn.Linear(features, width), nn.ReLU(),
                                     nn.Linear(width, width), nn.ReLU())
        self.convs = nn.ModuleList([nn.Linear(width, width) for _ in range(3)])
        activation = nn.ReLU() if head_activation == 'relu' else nn.LeakyReLU(negative_slope=.1)
        self.head = nn.Sequential(nn.Linear(width, width), activation,
                                  nn.Linear(width, outputs))
        self.extra = nn.Linear(width, width) if name == 'GCN-4' else None
        self.topo = TOGLH0(width, filtrations) if name == 'GCN-3-TOGL-1' else None

    def node_embeddings(self, x, operator, edges):
        h = self.encoder(x)
        for i, conv in enumerate(self.convs):
            h = h + F.relu(conv(torch.bmm(operator, h)))
            if i == 0:
                if self.topo is not None:
                    h = self.topo(h, edges)
                elif self.extra is not None:
                    h = h + F.relu(self.extra(torch.bmm(operator, h)))
        return h

    def forward(self, x, operator, edges):
        return self.head(self.node_embeddings(x, operator, edges))


class TargetGCN(NodeGCN):
    """Dense batched GCNs for small graphs, with a target-only output head."""

    def __init__(self, name, features, width=32, filtrations=2, task_interface='raw',
                 head_activation='relu'):
        if task_interface not in ('raw', 'keyed'):
            raise ValueError(f'Unknown interface: {task_interface}')
        query_keys = features - 7 if task_interface == 'keyed' else 0
        if task_interface == 'keyed' and query_keys < 1:
            raise ValueError('Features are incompatible with the generator key/value schema.')
        super().__init__(name, features + query_keys, query_keys or 1, width, filtrations, head_activation)
        self.query_keys = query_keys
        self.task_interface = task_interface

    def forward(self, x, operator, target, edges, return_hidden=False):
        # Bind only each node's own key and value before message passing.
        if self.query_keys:
            bound = x[:, :, :1] * x[:, :, 1:1 + self.query_keys]
            x = torch.cat((x, bound), dim=-1)
        h = self.node_embeddings(x, operator, edges)
        selected = h[torch.arange(len(h), device=h.device), target]
        scores = self.head(selected)
        if self.query_keys:
            # The query is already an observed local target feature. This head
            # selects a key-specific score computed from the target embedding.
            query = x[torch.arange(len(h), device=h.device), target, 1:1 + self.query_keys]
            logits = (scores * query).sum(-1)
        else:
            logits = scores.squeeze(-1)
        return (logits, h) if return_hidden else logits


def prepare(arrays, graph_control='original'):
    """Prepare original graphs or an explicitly labeled direct-source control."""
    if graph_control not in ('original', 'direct'):
        raise ValueError(f'Unknown graph control: {graph_control}')
    adj = torch.from_numpy(arrays['adj']).float().clone()
    if graph_control == 'direct':
        for i, target in enumerate(arrays['target']):
            sources = torch.from_numpy(np.flatnonzero(arrays['source_mask'][i]))
            adj[i, target, sources] = 1
            adj[i, sources, target] = 1
    return {'x': torch.from_numpy(arrays['x']).float(),
            'operator': normalized_adjacency(adj),
            'target': torch.from_numpy(arrays['target']).long(),
            'y': torch.from_numpy(arrays['y']).float(),
            'edges': [np.stack(np.where(np.triu(a, 1)), axis=1) for a in adj.numpy()],
            'arrays': arrays}


def batch(data, ids):
    return (data['x'][ids], data['operator'][ids], data['target'][ids],
            [data['edges'][i] for i in ids])


@torch.no_grad()
def evaluate(model, data, batch_size):
    model.eval()
    logits = torch.cat([model(*batch(data, ids)) for ids in
                        np.array_split(np.arange(len(data['y'])),
                                       max(1, int(np.ceil(len(data['y']) / batch_size))))])
    losses = F.binary_cross_entropy_with_logits(logits, data['y'], reduction='none').numpy()
    correct = ((logits >= 0) == data['y'].bool()).numpy()
    return logits.sigmoid().numpy(), losses, correct


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train_epoch(model, data, optimizer, order, batch_size):
    """Run one epoch on the explicitly supplied split and graph condition."""
    model.train()
    total_loss, total_correct = 0., 0
    for start in range(0, len(order), batch_size):
        ids = order[start:start + batch_size]
        optimizer.zero_grad(set_to_none=True)
        logits = model(*batch(data, ids))
        y = data['y'][ids]
        loss = F.binary_cross_entropy_with_logits(logits, y)
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite loss during training.')
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        total_loss += loss.item() * len(ids)
        total_correct += int(((logits.detach() >= 0) == y.bool()).sum())
    return total_loss / len(order), total_correct / len(order)


def diagnostics(model, data, per_category, seed, name, stage):
    """Measure source-value sensitivities and finite perturbations at the target.

    These are numerical probes, not causal estimates of useful information.
    Gradients use logits rather than saturated probabilities. A source bit flip
    is also evaluated, including its expected direction for the queried source.
    """
    model.eval()
    rows = []
    arrays = data['arrays']
    for category in range(3):
        ids = np.flatnonzero(arrays['category'] == category)[:per_category]
        for i in ids:
            x, operator, target, edges = batch(data, [i])
            x = x.clone().requires_grad_(True)
            logits, hidden = model(x, operator, target, edges, return_hidden=True)
            grad = torch.autograd.grad(logits.sum(), x)[0][0, :, 0].detach().abs().numpy()
            sources = arrays['source_mask'][i]
            query = int(arrays['query_source'][i])
            with torch.no_grad():
                changed = x.detach().clone()
                changed[0, query, 0] *= -1
                flipped = float(model(changed, operator, target, edges).item())
                delta = flipped - float(logits.item())
                centered = hidden - hidden.mean(1, keepdim=True)
                dispersion = float(centered.square().sum() / (hidden.square().sum() + 1e-12))
                selected = hidden[torch.arange(len(hidden)), target]
                head_hidden = model.head[1](model.head[0](selected))
                zero_fraction = float((head_hidden == 0).float().mean())
            rows.append({'model': name, 'seed': seed, 'stage': stage,
                         'head_activation': model.head_activation,
                         'category': CATEGORIES[category], 'family': int(arrays['family'][i]),
                         'counterfactual': int(arrays['counterfactual'][i]),
                         'graph_index': int(i), 'query_gradient': float(grad[query]),
                         'mean_source_gradient': float(grad[sources].mean()),
                         'query_gradient_share': float(grad[query] / (grad[sources].sum() + 1e-12)),
                         'bit_flip_logit_delta': delta,
                         'bit_flip_expected_direction': int(delta * (1 - 2 * arrays['y'][i]) > 0),
                         'head_zero_activation_fraction': zero_fraction,
                         'embedding_relative_dispersion': dispersion})
    return rows


def run(args):
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    manifest, raw = load_dataset(args.data)
    print(f'Interface: {args.task_interface}; graphs: {args.graph_control}; head: {args.head_activation}', flush=True)
    if args.graph_control == 'direct':
        print('Control: each source connects directly to the target; categories refer to the original graphs.', flush=True)
    datasets = {split: prepare(arrays, args.graph_control) for split, arrays in raw.items()}
    # Only the training split is used for warm-up; validation and test retain
    # their original topology and never contribute to optimizer updates.
    warmup_data = prepare(raw['train'], 'direct') if args.warmup_epochs else None
    output = args.output or ROOT / 'artifacts' / 'runs' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output.mkdir(parents=True, exist_ok=False)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update({'output': str(output), 'torch_version': torch.__version__, 'numpy_version': np.__version__,
                   'device': 'cpu', 'dataset_manifest': manifest,
                   'training_script_sha256': file_hash(__file__),
                   'protocol': 'One model per seed, trained jointly on all three cut categories.',
                   'variant': 'TOGL H0 learned/local/residual; no H1, no DeepSets, no batch normalization.',
                   'selection': 'Lowest pooled validation BCE; test evaluated after selection only.'})
    config['task_interface_description'] = (
        'Local signed key/value channels and query-selected target head; shared by all models.'
        if args.task_interface == 'keyed' else 'Original raw features and scalar MLP target head.')
    config['graph_control_description'] = (
        'Direct source-target edges added in memory in every split; original categories are only provenance labels.'
        if args.graph_control == 'direct' else 'Original graph cuts and three-hop source-target distances.')
    config['warmup_description'] = (
        'Fixed-budget training on train-only direct graphs, then original graphs; '
        'weights carried over, optimizer reset, validation selection only in the original phase.'
        if args.warmup_epochs else 'No warm-up.')
    (output / 'config.json').write_text(json.dumps(config, indent=2, ensure_ascii=False) + '\n')
    history, metrics, predictions, sensitivity, warmup_history = [], [], [], [], []
    for seed in args.seeds:
        for name in MODEL_NAMES:
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            model = TargetGCN(name, raw['train']['x'].shape[-1], args.width, args.filtrations,
                              task_interface=args.task_interface, head_activation=args.head_activation)
            checkpoint_info = {'model': name, 'width': args.width, 'filtrations': args.filtrations,
                               'features': raw['train']['x'].shape[-1], 'seed': seed,
                               'task_interface': args.task_interface, 'graph_control': args.graph_control,
                               'head_activation': args.head_activation, 'warmup_epochs': args.warmup_epochs}
            sensitivity.extend(diagnostics(model, datasets['val'], args.diagnostic_graphs, seed, name, 'initial'))
            warmup_seconds = 0.
            if warmup_data is not None:
                warmup_rng = np.random.default_rng(seed)
                warmup_optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
                warmup_started = time.perf_counter()
                print(f'{name}: direct warm-up, {args.warmup_epochs} epochs on the training split only.', flush=True)
                for warmup_epoch in range(1, args.warmup_epochs + 1):
                    order = warmup_rng.permutation(len(warmup_data['y']))
                    loss, accuracy = train_epoch(model, warmup_data, warmup_optimizer, order, args.batch_size)
                    warmup_history.append({'model': name, 'seed': seed, 'epoch': warmup_epoch,
                                           'graph_control': 'direct', 'train_online_loss': loss,
                                           'train_online_accuracy': accuracy})
                    if warmup_epoch == 1 or warmup_epoch % 10 == 0 or warmup_epoch == args.warmup_epochs:
                        print(f'  Warm-up {name} {warmup_epoch}: train={accuracy:.1%}, loss={loss:.6f}', flush=True)
                warmup_seconds = time.perf_counter() - warmup_started
                torch.save({**checkpoint_info, 'state_dict': model.state_dict(), 'epoch': args.warmup_epochs,
                            'graph_control': 'direct', 'stage': 'warmup'}, output / f'{name}_seed{seed}_warmup.pt')
                write_csv(output / 'warmup_history.csv', warmup_history)
                sensitivity.extend(diagnostics(model, datasets['val'], args.diagnostic_graphs, seed, name, 'after_warmup'))
                print(f'{name}: switching to original graphs, direct edges removed.', flush=True)
            # Reset Adam moments while retaining learned weights. The original
            # phase keeps the same minibatch order as a run without warm-up.
            optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            best_loss, best_epoch, stale = float('inf'), 0, 0
            started = time.perf_counter()
            for epoch in range(1, args.epochs + 1):
                order = rng.permutation(len(datasets['train']['y']))
                train_loss, train_accuracy = train_epoch(model, datasets['train'], optimizer, order, args.batch_size)
                _, val_losses, val_correct = evaluate(model, datasets['val'], args.batch_size)
                val_loss = float(val_losses.mean())
                history.append({'model': name, 'seed': seed, 'epoch': epoch,
                                'train_online_loss': train_loss,
                                'train_online_accuracy': train_accuracy,
                                'val_loss': val_loss, 'val_accuracy': float(val_correct.mean())})
                if val_loss < best_loss - 1e-5:
                    best_loss, best_epoch, stale = val_loss, epoch, 0
                    best_state = copy.deepcopy(model.state_dict())
                else:
                    stale += 1
                if epoch == 1 or epoch % 10 == 0:
                    print(f'{name} seed={seed} epoch={epoch}: train={train_accuracy:.1%}, '
                          f'val={val_correct.mean():.1%}, train loss={train_loss:.6f}, '
                          f'val loss={val_loss:.6f}', flush=True)
                if stale >= args.patience:
                    break
            training_seconds = time.perf_counter() - started
            # Keep the final state as well as the validation-selected checkpoint:
            # an early best epoch must not conceal later optimization failures.
            torch.save({**checkpoint_info, 'state_dict': model.state_dict(), 'epoch': epoch},
                       output / f'{name}_seed{seed}_last.pt')
            model.load_state_dict(best_state)
            torch.save({**checkpoint_info, 'state_dict': best_state, 'best_epoch': best_epoch},
                       output / f'{name}_seed{seed}.pt')
            for split, data in datasets.items():
                start = time.perf_counter()
                probability, losses, correct = evaluate(model, data, args.batch_size)
                evaluation_seconds = time.perf_counter() - start
                for category in (-1, 0, 1, 2):
                    mask = np.ones(len(correct), dtype=bool) if category == -1 else raw[split]['category'] == category
                    metrics.append({'model': name, 'seed': seed, 'split': split,
                                    'task_interface': args.task_interface, 'graph_control': args.graph_control,
                                    'head_activation': args.head_activation,
                                    'warmup_epochs': args.warmup_epochs,
                                    'category': 'all' if category == -1 else CATEGORIES[category],
                                    'graphs': int(mask.sum()), 'accuracy': float(correct[mask].mean()),
                                    'loss': float(losses[mask].mean()), 'best_epoch': best_epoch,
                                    'epochs_run': epoch, 'parameters': sum(p.numel() for p in model.parameters()),
                                    'training_seconds': training_seconds,
                                    'warmup_seconds': warmup_seconds,
                                    'total_training_seconds': warmup_seconds + training_seconds,
                                    'split_evaluation_seconds': evaluation_seconds})
                if split == 'test':
                    for i, p in enumerate(probability):
                        predictions.append({'model': name, 'seed': seed, 'graph_index': i,
                                            'family': int(raw[split]['family'][i]),
                                            'counterfactual': int(raw[split]['counterfactual'][i]),
                                            'query_key': int(raw[split]['x'][i, raw[split]['target'][i], 1:1 + manifest['sources']].argmax()),
                                            'category': CATEGORIES[raw[split]['category'][i]],
                                            'label': int(raw[split]['y'][i]), 'probability': float(p),
                                            'prediction': int(p >= .5)})
                    print(f'  Test {name}: {correct.mean():.1%}, total training time {training_seconds + warmup_seconds:.1f}s, '
                          f'checkpoint selected by validation loss: epoch {best_epoch}', flush=True)
            sensitivity.extend(diagnostics(model, datasets['val'], args.diagnostic_graphs, seed, name, 'trained'))
            for filename, rows in [('history.csv', history), ('metrics.csv', metrics),
                                   ('predictions.csv', predictions), ('sensitivity.csv', sensitivity)]:
                write_csv(output / filename, rows)
    # Report variation across seeds, not folds or independent graph families.
    summary = []
    for name in MODEL_NAMES:
        for category in CATEGORIES:
            selected = [r for r in metrics if r['model'] == name and r['split'] == 'test' and r['category'] == category]
            values = [r['accuracy'] for r in selected]
            summary.append({'model': name, 'category': category, 'seeds': len(values),
                            'task_interface': args.task_interface, 'graph_control': args.graph_control,
                            'head_activation': args.head_activation,
                            'warmup_epochs': args.warmup_epochs,
                            'test_accuracy_mean': float(np.mean(values)),
                            'test_accuracy_std': float(np.std(values, ddof=1)) if len(values) > 1 else '',
                            'parameters': selected[0]['parameters'],
                            'training_seconds_mean': float(np.mean([r['training_seconds'] for r in selected])),
                            'warmup_seconds_mean': float(np.mean([r['warmup_seconds'] for r in selected])),
                            'total_training_seconds_mean': float(np.mean([r['total_training_seconds'] for r in selected]))})
    write_csv(output / 'summary.csv', summary)
    for row in summary:
        print(f"  {row['model']:15s} {row['category']:6s} : {row['test_accuracy_mean']:.1%}")
    from experiments.oversquashing.graph_stats import plot_training
    plot_training(output, metrics, history)
    print(f'Results: {output}\nA pilot alone cannot establish a causal effect of oversquashing.')
    return output


def main():
    parser = argparse.ArgumentParser(description='Quick CPU pilot: GCN-4, GCN-3, GCN-3-TOGL-1 (H0).')
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--warmup-epochs', type=int, default=0,
                        help='Warm up on the training split with direct edges before using original graphs; 0 disables warm-up.')
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--width', type=int, default=32)
    parser.add_argument('--filtrations', type=int, default=2)
    parser.add_argument('--task-interface', choices=('raw', 'keyed'), default='raw',
                        help='raw: original protocol; keyed: explicit key/value binding and query-conditioned readout.')
    parser.add_argument('--graph-control', choices=('original', 'direct'), default='original',
                        help='direct adds source-to-target edges as a control that bypasses the cut.')
    parser.add_argument('--head-activation', choices=('relu', 'leaky_relu'), default='relu',
                        help='Target head activation only; leaky_relu uses a slope of 0.1 for negative inputs.')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0])
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--lr', type=float, default=.003)
    parser.add_argument('--weight-decay', type=float, default=1e-5)
    parser.add_argument('--diagnostic-graphs', type=int, default=3, help='Number of validation graphs per category; 0 disables diagnostic probes.')
    args = parser.parse_args()
    if args.warmup_epochs < 0 or (args.warmup_epochs and args.graph_control != 'original'):
        parser.error('--warmup-epochs must be >= 0 and requires --graph-control original when enabled.')
    if min(args.epochs, args.patience, args.batch_size, args.width, args.filtrations, args.threads) < 1:
        parser.error('Sizes and budgets must be strictly positive.')
    if (args.diagnostic_graphs < 0 or args.lr <= 0 or args.weight_decay < 0
            or not np.isfinite([args.lr, args.weight_decay]).all()
            or min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds)):
        parser.error('Check unique seeds, learning rate and numeric parameters.')
    try:
        run(args)
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
