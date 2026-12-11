# Node classification on PATTERN and CLUSTER

From the repository root, `make node-classification` reproduces the [reference protocol](results/reference/config.json) in a fresh directory under `results/node_classification/` at the repository root. The archived measurements come from run `20261207T161450740666Z`. The commands below expose individual steps and optional settings.


Does adding the local H₀ TOGL layer improve a GCN’s ability to recognize a planted motif or recover community assignments? Both tasks predict labels for individual nodes in previously unseen graphs.

| Dataset | Input | Prediction and primary evaluation |
|---|---|---|
| PATTERN | Graph edges and native node features | Predict whether each node belongs to the planted pattern (2 classes). Score all nodes. |
| CLUSTER | Graph edges and one revealed node per community, identified by its nonzero feature vector | Predict which of 6 communities each unrevealed node belongs to. The revealed nodes participate in message passing. Only unrevealed nodes contribute to training loss, model selection and primary accuracy. |

## Run from the repository root

The Make target extracts [the six pilot splits](inputs/pilot-splits.zip) into the new run directory. They contain graphs 0–127 from each official training, validation and test split of PATTERN and CLUSTER. The archive preserves the features, graph-local edges, node labels and graph order used by the training code. The source split hashes are recorded in the [reference configuration](results/reference/config.json). A new run records the hashes of its extracted inputs.

For custom budgets or full splits, set `GTML_DATA` to the full prepared PyG data directory when using Make, or pass `--data` directly to the module. The module commands below assume the full splits are already available under `src/data/`.

```bash
PYTHONPATH=src:. .venv/bin/python -m experiments.node_classification.train
```

The default pilot compares three architectures on both datasets with training seeds 0, 1 and 2 (18 fits). Each fit uses the first 128 graphs of each official training, validation and test split. Use `--seeds 0` to repeat the single-seed pilot or `--datasets PATTERN` or `--datasets CLUSTER` to run one dataset. The following command runs a quick execution check.

```bash
PYTHONPATH=src:. .venv/bin/python -m experiments.node_classification.train --limit-graphs 5 --batch-size 3 --seeds 0 --warmup-epochs 1 --epochs 2
```

`--limit-graphs N` changes the number of graphs used per split. `--full-splits` uses every graph. Each run gets a new timestamped directory under `artifacts`.

## Comparison protocol

GCN-3, GCN-4 and GCN-3-TOGL-1 share the residual convolutions and ReLU head of oversquashing run `20261130T220352519418Z`. TOGL uses two learned H₀ filtrations after the first convolution. All three models use width 32, Adam with learning rate 0.003 and weight decay 0.00001, gradient clipping at 5 and one CPU thread. The reduced budget uses batches of 16 graphs (8 optimizer steps per epoch). Within each dataset, all architectures use the same graphs, initialization of shared layers and minibatch order.

Training starts with 10 epochs on the original training graphs. The main phase retains the weights, resets Adam and runs for 30 epochs with patience 30. The lowest weighted validation cross-entropy selects the checkpoint (improvement tolerance 0.00001). Test evaluation occurs after selection.

The head outputs two or six logits per node. To account for unequal class sizes, cross-entropy uses weight `1 − class frequency`, estimated once from the supervised training nodes and reused for validation and test. The reproduction pipeline computes similar weights per minibatch. On CLUSTER it scores all nodes, including the revealed examples. These differences matter when comparing against published benchmark results.

## Reading the outputs

- `summary.csv` reports test accuracy, balanced accuracy (mean recall over represented classes), elapsed training time and parameter count for each dataset and architecture. Means and sample standard deviations summarize variation across training seeds on the same graph splits.
- `metrics.csv` contains one row per fit, including the selected epoch, scored node counts, warm-up and main-phase timings, and test evaluation time. Metrics ending in `_all_nodes` include the revealed CLUSTER nodes. Training time includes warm-up and main-phase validation.
- `history.csv` records training and validation by epoch. `config.json` records hyperparameters, class weights, split sizes and file hashes. Each `.pt` checkpoint includes the model dimensions and validation-selected weights.
