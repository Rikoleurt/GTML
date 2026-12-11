# Model architectures and hyperparameters for the oversquashing experiment

All three models predict a binary label for the target node in each synthetic graph. With the default task interface (`raw`), the encoder takes 23 features per node and the prediction head outputs one logit for the target node.

## Layer order in `forward`

| Model | Layers between the encoder and the prediction head |
| --- | --- |
| GCN-3-TOGL-1 | GCN 1 → TOGLH0 → GCN 2 → GCN 3 |
| GCN-3 | GCN 1 → GCN 2 → GCN 3 |
| GCN-4 | GCN 1 → additional GCN layer (`extra`) → GCN 2 → GCN 3 |

## Default hyperparameters

| Setting | Value | Scope or details |
| --- | --- | --- |
| Hidden width (`--width`) | 32 | All three models |
| Learned filtrations (`--filtrations`) | 2 | TOGLH0 only |
| Hidden activation in the prediction head (`--head-activation`) | ReLU | All three models |
| Task interface and graph topology (`--task-interface`, `--graph-control`) | `raw`, `original` | Original node features and edges from the synthetic dataset |
| Optimizer | Adam | All three models |
| Learning rate (`--lr`) | 0.003 | All three models |
| Weight decay (`--weight-decay`) | 0.00001 | All three models |
| Batch size (`--batch-size`) | 64 graphs | All three models |
| Maximum epochs (`--epochs`) | 40 | All three models |
| Warm-up (`--warmup-epochs`) | 0 epochs | All three models |
| Early stopping (`--patience`) | 10 epochs without improvement | Validation loss must decrease by more than 0.00001 from the previous best |
| Loss function | Binary cross-entropy with logits | Mean validation loss determines which model weights are selected |
| Training seed (`--seeds`) | 0 | One initialization per model |
| Execution (`--threads`) | CPU, 1 thread | Deterministic PyTorch algorithms |

[Default settings](train.py#L416-L439) · [Optimization and checkpoint selection](train.py#L329-L357)

## Output of `print(model)`

### GCN-3-TOGL-1

```text
TargetGCN(
  (encoder): Sequential(
    (0): Linear(in_features=23, out_features=32, bias=True)
    (1): ReLU()
    (2): Linear(in_features=32, out_features=32, bias=True)
    (3): ReLU()
  )
  (convs): ModuleList(
    (0-2): 3 x Linear(in_features=32, out_features=32, bias=True)
  )
  (head): Sequential(
    (0): Linear(in_features=32, out_features=32, bias=True)
    (1): ReLU()
    (2): Linear(in_features=32, out_features=1, bias=True)
  )
  (topo): TOGLH0(
    (filtration): Sequential(
      (0): Linear(in_features=32, out_features=32, bias=True)
      (1): ReLU()
      (2): Linear(in_features=32, out_features=2, bias=True)
    )
    (vectorize): Sequential(
      (0): Linear(in_features=4, out_features=32, bias=True)
      (1): ReLU()
      (2): Linear(in_features=32, out_features=32, bias=True)
    )
  )
)
```

### GCN-3

```text
TargetGCN(
  (encoder): Sequential(
    (0): Linear(in_features=23, out_features=32, bias=True)
    (1): ReLU()
    (2): Linear(in_features=32, out_features=32, bias=True)
    (3): ReLU()
  )
  (convs): ModuleList(
    (0-2): 3 x Linear(in_features=32, out_features=32, bias=True)
  )
  (head): Sequential(
    (0): Linear(in_features=32, out_features=32, bias=True)
    (1): ReLU()
    (2): Linear(in_features=32, out_features=1, bias=True)
  )
)
```

### GCN-4

```text
TargetGCN(
  (encoder): Sequential(
    (0): Linear(in_features=23, out_features=32, bias=True)
    (1): ReLU()
    (2): Linear(in_features=32, out_features=32, bias=True)
    (3): ReLU()
  )
  (convs): ModuleList(
    (0-2): 3 x Linear(in_features=32, out_features=32, bias=True)
  )
  (head): Sequential(
    (0): Linear(in_features=32, out_features=32, bias=True)
    (1): ReLU()
    (2): Linear(in_features=32, out_features=1, bias=True)
  )
  (extra): Linear(in_features=32, out_features=32, bias=True)
)
```
