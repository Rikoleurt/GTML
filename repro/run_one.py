#!/usr/bin/env python
"""Run one TOGL/GNN training job and write its metrics to a JSON file.

Thin wrapper around topognn/train_model.py: identical model, data, optimiser,
LR schedule and stop-on-min-lr logic, but without the hard-coded W&B logger
(which points at the authors' private `topo_gnn` entity). Results are written
to --results_file so they can be aggregated into the paper's tables.

Reported metrics follow the original script: test/val metrics of the
checkpoint with the lowest validation loss ("restored_*" in the authors' W&B).
"""
import argparse
import json
import os
import shutil
import sys
import time

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import LearningRateMonitor
from pytorch_lightning.callbacks.model_checkpoint import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.utilities.seed import seed_everything

# abspath normalises 'repro/..' lexically, so this also works when repro/ is a symlink into a TOGL checkout
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'topognn')))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))
import topognn.data_utils as topo_data  # noqa: E402
from topognn.cli_utils import str2bool  # noqa: E402
from train_model import MODEL_MAP, StopOnMinLR  # noqa: E402


def to_float(d):
    return {k: float(v) for k, v in d.items()}


@torch.no_grad()
def test_rocauc(model, loader):
    from sklearn.metrics import roc_auc_score
    model.eval()
    ys, ps = [], []
    for batch in loader:
        batch = batch.to(model.device)
        y = batch.y.view(-1)
        p = torch.softmax(model(batch), -1)[:, 1]
        mask = y != -100
        ys.append(y[mask].cpu())
        ps.append(p[mask].cpu())
    y, p = torch.cat(ys).numpy(), torch.cat(ps).numpy()
    return float(roc_auc_score(y, p)) if len(set(y.tolist())) == 2 else float('nan')


def main(model_cls, dataset_cls, args):
    t0 = time.time()
    args.training_seed = seed_everything(args.training_seed)
    dataset = dataset_cls(**vars(args))
    dataset.prepare_data()

    model = model_cls(
        **vars(args),
        num_node_features=dataset.node_attributes,
        num_classes=dataset.num_classes,
        task=dataset.task,
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    run_dir = os.path.splitext(args.results_file)[0] + '_run'
    # Leftovers of an interrupted attempt (no results JSON yet): start clean so
    # stale checkpoints / CSV logs are not mixed into this run.
    shutil.rmtree(run_dir, ignore_errors=True)
    logger = CSVLogger(save_dir=run_dir, name='')
    # Optional live monitoring: set WANDB_PROJECT (and optionally WANDB_ENTITY)
    # in the environment; one W&B run per training run, named by its results path.
    wandb_logger = None
    if os.environ.get('WANDB_PROJECT') and os.environ.get('WANDB_MODE') != 'disabled':
        from pytorch_lightning.loggers import WandbLogger
        rel = os.path.relpath(os.path.splitext(args.results_file)[0],
                              os.path.join(os.path.dirname(__file__), 'results'))
        parts = rel.split(os.sep)  # group/dataset/model/variant/rep
        wandb_logger = WandbLogger(
            name=rel, project=os.environ['WANDB_PROJECT'],
            entity=os.environ.get('WANDB_ENTITY'),
            group='/'.join(parts[:4]), job_type=parts[0],
            tags=parts[:4], save_dir=run_dir, log_model=False)
        wandb_logger.log_hyperparams(
            {k: v for k, v in vars(args).items()
             if isinstance(v, (int, float, str, bool, type(None)))})
        logger = [logger, wandb_logger]
    checkpoint_cb = ModelCheckpoint(dirpath=os.path.join(run_dir, 'ckpt'),
                                    monitor='val_loss', mode='min')
    gpu = torch.cuda.is_available() and torch.cuda.device_count() > 0
    trainer = pl.Trainer(
        gpus=1 if gpu else None,
        logger=logger,
        log_every_n_steps=5,
        max_epochs=args.max_epochs,
        callbacks=[StopOnMinLR(args.min_lr), checkpoint_cb,
                   LearningRateMonitor('epoch')],
        progress_bar_refresh_rate=0,
        weights_summary=None,
    )
    trainer.fit(model, datamodule=dataset)
    # Evaluate without a logger: models.py's test_epoch_end otherwise tries to
    # push a wandb confusion matrix to the logger.
    t2 = pl.Trainer(logger=False, gpus=1 if gpu else None,
                    progress_bar_refresh_rate=0)
    last_test = t2.test(model, test_dataloaders=dataset.test_dataloader(),
                        verbose=False)[0]

    best = model_cls.load_from_checkpoint(checkpoint_cb.best_model_path)
    val = t2.test(best, test_dataloaders=dataset.val_dataloader(),
                  verbose=False)[0]
    test = t2.test(best, test_dataloaders=dataset.test_dataloader(),
                   verbose=False)[0]
    if dataset.num_classes == 2:
        # ROC-AUC (reported for MOLHIV in Table 1); the repo's own AUROC
        # logging is commented out, so compute it from the best checkpoint.
        test['test_rocauc'] = test_rocauc(best, dataset.test_dataloader())

    out = {
        'args': {k: v for k, v in vars(args).items()
                 if isinstance(v, (int, float, str, bool, type(None)))},
        'n_params': n_params,
        'epochs': trainer.current_epoch + 1,
        'seconds': time.time() - t0,
        'val': {k.replace('test', 'val'): float(v) for k, v in val.items()},
        'test': to_float(test),
        'last_epoch_test': to_float(last_test),
    }
    tmp = args.results_file + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(out, f, indent=1)
    os.replace(tmp, args.results_file)
    if wandb_logger is not None:
        run = wandb_logger.experiment
        run.summary.update({'restored_' + k: v for k, v in out['test'].items()})
        run.summary.update({'restored_' + k: v for k, v in out['val'].items()})
        run.summary.update({'n_params': n_params, 'epochs': out['epochs']})
        run.finish()
    print(json.dumps({'results_file': args.results_file,
                      'test': out['test'], 'epochs': out['epochs']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--model', type=str, choices=MODEL_MAP.keys())
    parser.add_argument('--dataset', type=str,
                        choices=topo_data.dataset_map_dict().keys())
    parser.add_argument('--training_seed', type=int, default=None)
    parser.add_argument('--max_epochs', type=int, default=1000)
    parser.add_argument('--paired', type=str2bool, default=False)
    parser.add_argument('--merged', type=str2bool, default=False)
    parser.add_argument('--results_file', type=str, required=True)
    # DataLoader workers. The datamodules default to 2-4, which on macOS
    # (spawn start method, Rosetta) re-imports torch in every worker each epoch
    # and dominates runtime for small graphs. 0 = load in the main process.
    parser.add_argument('--num_workers', type=int, default=0)
    partial, _ = parser.parse_known_args()
    model_cls = MODEL_MAP[partial.model]
    dataset_cls = topo_data.get_dataset_class(**vars(partial))
    parser = model_cls.add_model_specific_args(parser)
    parser = dataset_cls.add_dataset_specific_args(parser)
    args = parser.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.results_file)),
                exist_ok=True)
    main(model_cls, dataset_cls, args)
