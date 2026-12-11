"""Compare GCN and local H0 TOGL on two node classification benchmarks."""
import argparse
import copy
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.node_classification.datasets import CLASSES, SPLITS, GraphSplit, batch_graphs
from experiments.oversquashing.train import MODEL_NAMES, NodeGCN, write_csv


ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def training_weights(train, name):
    """Freeze complement-frequency class weights using supervised training nodes only."""
    stop = int(train.nodes[len(train)])
    labels = train.y[:stop]
    if name == 'CLUSTER':
        labels = labels[~train.x[:stop].bool().any(dim=1)]
    counts = torch.bincount(labels, minlength=CLASSES[name])
    if len(counts) != CLASSES[name] or counts.min() == 0:
        raise ValueError(f'Training selection must contain all {CLASSES[name]} classes for {name}.')
    return 1 - counts.float() / counts.sum()


def balanced_accuracy(confusion):
    support = confusion.sum(dim=1)
    present = support > 0
    return (confusion.diag()[present] / support[present]).mean().item()


def epoch_metrics(model, split, order, name, weights, batch_size, optimizer=None):
    """Accumulate node-level metrics across variable-sized graphs and minibatches."""
    training = optimizer is not None
    model.train(training)
    classes = CLASSES[name]
    confusion = torch.zeros(classes, classes, dtype=torch.long)
    anchors = torch.zeros_like(confusion)
    numerator = denominator = 0.
    with torch.set_grad_enabled(training):
        for start in range(0, len(order), batch_size):
            graphs = [split[i] for i in order[start:start + batch_size]]
            x, operator, edges, labels, supervised = batch_graphs(graphs, name, model.topo is not None)
            scores = model(x, operator, edges)
            y = labels[supervised]
            weighted_sum = F.cross_entropy(scores[supervised], y, weight=weights, reduction='sum')
            weight_sum = weights[y].sum()
            loss = weighted_sum / weight_sum
            if not torch.isfinite(loss):
                raise ValueError(f'Non-finite loss for {name}.')
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                optimizer.step()
            numerator += weighted_sum.item()
            denominator += weight_sum.item()
            predictions = scores.detach().argmax(dim=-1)
            ids = classes * y + predictions[supervised]
            confusion += torch.bincount(ids, minlength=classes ** 2).reshape(classes, classes)
            if name == 'CLUSTER':
                revealed = (labels >= 0) & ~supervised
                ids = classes * labels[revealed] + predictions[revealed]
                anchors += torch.bincount(ids, minlength=classes ** 2).reshape(classes, classes)
    all_nodes = confusion + anchors
    return {'loss': numerator / denominator, 'accuracy': int(confusion.diag().sum()) / int(confusion.sum()),
            'balanced_accuracy': balanced_accuracy(confusion), 'nodes_scored': int(confusion.sum()),
            'accuracy_all_nodes': int(all_nodes.diag().sum()) / int(all_nodes.sum()),
            'balanced_accuracy_all_nodes': balanced_accuracy(all_nodes), 'nodes_total': int(all_nodes.sum())}


def append_history(path, row):
    new_file = not path.exists()
    with path.open('a', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=row)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def fit(name, architecture, seed, splits, weights, args, output):
    torch.manual_seed(seed)
    features = splits['train'].x.shape[1]
    model = NodeGCN(architecture, features, CLASSES[name], args.width, args.filtrations)
    metadata = {'dataset': name, 'model': architecture, 'seed': seed, 'features': features,
                'outputs': CLASSES[name], 'width': args.width, 'filtrations': args.filtrations}
    best_loss = float('inf')
    best_epoch = 0
    best_state = None
    elapsed = {}
    for phase, budget in [('warmup', args.warmup_epochs), ('main', args.epochs)]:
        # Each phase starts with fresh Adam moments and the same seeded graph order.
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        rng = np.random.default_rng(seed)
        started = time.perf_counter()
        for epoch in range(1, budget + 1):
            train = epoch_metrics(model, splits['train'], rng.permutation(len(splits['train'])),
                                  name, weights, args.batch_size, optimizer)
            row = {**metadata, 'phase': phase, 'epoch': epoch,
                   'train_online_loss': train['loss'], 'train_online_accuracy': train['accuracy'],
                   'val_loss': '', 'val_accuracy': '', 'val_balanced_accuracy': ''}
            if phase == 'main':
                val = epoch_metrics(model, splits['val'], range(len(splits['val'])), name, weights, args.batch_size)
                row.update({f'val_{key}': val[key] for key in ('loss', 'accuracy', 'balanced_accuracy')})
                if val['loss'] < best_loss - 1e-5:
                    best_loss, best_epoch = val['loss'], epoch
                    best_state = copy.deepcopy(model.state_dict())
            append_history(output / 'history.csv', row)
            if epoch == 1 or epoch % 10 == 0:
                print(f'{name} {architecture} seed={seed} {phase} {epoch}/{budget} '
                      f'train loss={train["loss"]:.4f}', flush=True)
            if phase == 'main' and epoch - best_epoch >= args.patience:
                break
        elapsed[phase] = time.perf_counter() - started if budget else 0.
    model.load_state_dict(best_state)
    torch.save({**metadata, 'best_epoch': best_epoch, 'state_dict': best_state},
               output / f'{name}_{architecture}_seed{seed}.pt')
    test_start = time.perf_counter()
    test = epoch_metrics(model, splits['test'], range(len(splits['test'])), name, weights, args.batch_size)
    return {**metadata, 'best_epoch': best_epoch, 'val_loss_at_selection': best_loss,
            'epochs_run': epoch, 'parameters': sum(p.numel() for p in model.parameters()),
            'warmup_seconds': elapsed['warmup'], 'main_seconds': elapsed['main'],
            'total_training_seconds': sum(elapsed.values()), 'test_seconds': time.perf_counter() - test_start,
            **{f'test_{key}': value for key, value in test.items()}}


def run(args):
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    output = args.output or ROOT / 'node_classification/artifacts' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output.mkdir(parents=True, exist_ok=False)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update({'torch_version': str(torch.__version__), 'numpy_version': np.__version__, 'device': 'cpu',
                   'models': MODEL_NAMES, 'output': str(output), 'optimizer': 'Adam', 'gradient_clip': 5.,
                   'head_activation': 'relu', 'variant': 'learned local residual H0',
                   'warmup': 'original training graphs, optimizer reset before main phase',
                   'selection': 'minimum weighted validation cross-entropy, tolerance 1e-5',
                   'source_sha256': {p: sha256(ROOT / p) for p in
                                     ('node_classification/train.py', 'node_classification/datasets.py',
                                      'oversquashing/train.py')}, 'data_manifest': {}})
    metrics, summary = [], []
    for name in args.datasets:
        splits = {split: GraphSplit(args.data, name, split, args.limit_graphs) for split in SPLITS}
        weights = training_weights(splits['train'], name)
        manifest = {s: {'path': str(d.path.resolve()), 'sha256': sha256(d.path),
                        'graphs_used': len(d), 'graphs_available': d.full_count} for s, d in splits.items()}
        config['data_manifest'][name] = {**manifest, 'training_class_weights': weights.tolist(),
                                         'scored_nodes': 'unrevealed' if name == 'CLUSTER' else 'all'}
        (output / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
        for architecture in MODEL_NAMES:
            runs = []
            for seed in args.seeds:
                result = fit(name, architecture, seed, splits, weights, args, output)
                runs.append(result)
                metrics.append(result)
                write_csv(output / 'metrics.csv', metrics)
            row = {'dataset': name, 'model': architecture, 'seeds': len(runs), 'parameters': runs[0]['parameters']}
            for key in ('test_accuracy', 'test_balanced_accuracy', 'test_accuracy_all_nodes',
                        'test_balanced_accuracy_all_nodes', 'total_training_seconds'):
                values = [r[key] for r in runs]
                row[key + '_mean'] = float(np.mean(values))
                row[key + '_std'] = float(np.std(values, ddof=1)) if len(values) > 1 else ''
            summary.append(row)
            write_csv(output / 'summary.csv', summary)
    print(f'Results: {output}', flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=CLASSES, default=list(CLASSES))
    parser.add_argument('--data', type=Path, default=ROOT.parent / 'data')
    parser.add_argument('--output', type=Path, help='New directory for this run.')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--limit-graphs', type=int, default=128, help='Use the first N graphs per split (default: 128).')
    selection.add_argument('--full-splits', dest='limit_graphs', action='store_const', const=None,
                           help='Use every graph in each official split.')
    parser.add_argument('--warmup-epochs', type=int, default=10)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--patience', type=int, default=30)
    parser.add_argument('--width', type=int, default=32)
    parser.add_argument('--filtrations', type=int, default=2)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--lr', type=float, default=.003)
    parser.add_argument('--weight-decay', type=float, default=1e-5)
    args = parser.parse_args()
    if (min(args.epochs, args.patience, args.width, args.filtrations, args.batch_size, args.threads) < 1
            or args.warmup_epochs < 0 or (args.limit_graphs is not None and args.limit_graphs < 1)
            or not np.isfinite([args.lr, args.weight_decay]).all() or args.lr <= 0 or args.weight_decay < 0
            or min(args.seeds) < 0 or len(args.seeds) != len(set(args.seeds))
            or len(args.datasets) != len(set(args.datasets))):
        parser.error('Check budgets, sizes, seeds, datasets and optimizer parameters.')
    try:
        run(args)
    except (FileExistsError, FileNotFoundError, ValueError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
