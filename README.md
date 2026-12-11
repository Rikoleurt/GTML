# When does TOGL improve a graph neural network?

University of Fribourg · GTML project

This repository contains the code, archived reference results, and single-command reproduction pipelines for our study of Topological Graph Neural Networks (TOGL) relative to conventional GNNs across **graph classification**, **synthetic target-node retrieval (oversquashing)**, and **node classification**.

> **Scope note:** The full reproduction of Horn et al. (2022) took ~754 cumulative GPU/CPU hours across 1,086 runs and does **not** need to be re-run. All experiments below run from the repository root in a single command; the archived paper reproduction tables and plots can also be rebuilt in seconds from stored run metrics.

---

## 1. Setup (`uv`, Python 3.9, `make`)

### Prerequisites

- **OS:** macOS (Apple Silicon or Intel) or Linux. All default commands run on **CPU** (no GPU required).
- **`git`** and **`make`** (on macOS, Xcode Command Line Tools provides both; if `make` is not installed, see the direct `uv run` commands in Section 2).
- **`uv`** (Python environment & package manager):
  ```sh
  # macOS / Linux
  curl -LsSf https://astral.sh/uv/install.sh | sh
  # or via Homebrew on macOS
  brew install uv
  ```

### Install the local environment

Clone the repository and run a single setup command from the repository root:

```sh
git clone https://github.com/Rikoleurt/GTML
cd GTML
make setup
```

`make setup` executes `uv sync --locked --python 3.9`. `uv` automatically fetches Python 3.9 if needed, creates `.venv/`, and installs the exact locked dependencies from `pyproject.toml` and `uv.lock` (`torch`, `torch-geometric`, `numpy`, `pandas`, `scipy`/`scikit-learn`, `igraph`, `matplotlib`).

(Optional) Verify the installation with the unit test suite (~1 second):

```sh
make test
```

### Optional: historical Python 3.8 environment (only to re-train `topology-probes` from scratch)

The synthetic **graph classification** probes (`topology-probes`) use the original TOGL H₀+H₁ C++ persistent homology extension from Horn et al. (2022), which requires Python 3.8, PyTorch 1.8.1, and PyG 1.6.3.

- To **rebuild the probe table and figure** from our 180 archived runs, you do **not** need this environment — just run `make probe-figures` in the default Python 3.9 `.venv`.
- To **re-generate the 12 synthetic datasets and re-train all 180 runs** (`make topology-probes`):
  - **macOS** (requires Conda and, on Apple Silicon, Rosetta 2 via `/usr/sbin/softwareupdate --install-rosetta`):
    ```sh
    make setup-togl
    make check-togl
    ```
  - **Linux:** follow the Conda Python 3.8 instructions in [src/experiments/paper_reproduction/README.md](src/experiments/paper_reproduction/README.md), then export `TOGL_ROOT` and `TOGL_PYTHON` and verify with `make check-togl`.

---

## 2. Run the experiments (single command from the repository root)

Every experiment is launched from the **repository root** in one command and writes its outputs to a fresh timestamped folder under `results/<experiment>/<timestamp>/` at the repository root (e.g. `results/oversquashing/`, `results/node_classification/`, `results/topology_probes/`, printed at startup). Archived reference outputs remain in `src/experiments/<experiment>/results/reference/`.

> **Without `make`:** replace `make <target>` with `uv run python scripts/run_experiment.py <target>` (after running `uv sync --locked --python 3.9`).

### Quick overview

| Command (from root) | Task type | TOGL variant | Env | Approx. CPU time | Output folder & key files |
|---|---|---|---|---|---|
| `make oversquashing` | Target-node retrieval (oversquashing) | Local H₀ (residual) | Python 3.9 (`.venv`) | ~3 min training (+ gen/stats/plots) | `results/oversquashing/<ts>/` (`training/summary.csv`, `training/accuracy.png`, `stats/audit.json`) |
| `make node-classification` | Node classification (`PATTERN`, `CLUSTER`) | Local H₀ (residual) | Python 3.9 (`.venv`) | ~4.5 min training | `results/node_classification/<ts>/` (`training/summary.csv`, `training/metrics.csv`) |
| `make probe-figures` | Graph classification (12 synthetic probes, archived runs) | Full H₀ + H₁ (DeepSet) | Python 3.9 (`.venv`) | <5 s | `results/topology_probes/<ts>/` (`probe_results.md`, `probe_results.csv`, `probe_results.png`) |
| `make topology-probes` *(optional)* | Graph classification (full retraining, 180 runs) | Full H₀ + H₁ (DeepSet) | Python 3.8 (`.venv-togl`) | ~13.4 CPU-h (~2 h with `JOBS=7`) | `results/topology_probes/<ts>/` (`summary/probe_results.md`, `summary/probe_results.png`, dataset cards) |
| `make paper-figures` | Paper reproduction tables & plots (1,086 archived runs) | Full H₀ + H₁ | Python 3.9 (`.venv`) | ~15 s | `results/paper_reproduction/<ts>/` (`tables.md`, `figure1.png`, `plots/index.html`) |
| `make benchmark-summary` | Paired TOGL gains vs. structural stats (archived) | Full H₀ + H₁ | Python 3.9 (`.venv`) | <5 s | `results/benchmark_structure/<ts>/` (`graph_stats.md`, `togl_gain.csv`, `graph_stats.png`) |

---

### 2.1 Graph classification — Synthetic topology probes

Tests *which* structural properties TOGL helps with across **12 balanced synthetic graph-classification datasets** (1,000 graphs each, same degree for all nodes within each dataset):
- `REG3-COMP`: connected vs. 2-component 3-regular graphs ($\beta_0$ differs).
- `CSL-SKIP`: 4-regular circulant graphs $C_n(1,3)$ vs. $C_n(1,4)$ (identical Betti numbers and girth 4; local cycle counts differ).
- `TOPO-{4,8,16,32}`: one $2r$-cycle vs. two disjoint $r$-cycles (long-range topological difference).
- `METRIC-{8,16,32}`: one $2r$-cycle with two marked nodes at distance $r$ vs. $r/2$ (long-range metric, identical topology).
- `BOTTLENECK-{8,16,32}`: two 3-regular clusters of size $c$, disconnected vs. joined by a 2-edge cut ($\beta_0$ also differs).

Five models are compared over 3 seeds (180 runs total): `GCN-4`, `GCN-3-TOGL-1`, `GCN-3-TOGL-1 (static)` (`fake=True` ablation), `GIN-4`, and `GIN-3-TOGL-1`.

- **Fast reproduction of summary table and figure from archived runs (Python 3.9):**
  ```sh
  make probe-figures
  ```
- **Optional full data generation + 180 training runs + all figures (requires `make setup-togl`):**
  ```sh
  make topology-probes
  # or parallelize across CPU cores, e.g. 4 workers:
  JOBS=4 make topology-probes
  ```

Reference results: [probe_results.md](src/experiments/topology_probes/results/reference/probe_results.md).

---

### 2.2 Target-node retrieval — Synthetic oversquashing pilot

Tests whether narrowing a graph cut (16 → 4 → 1 cut edges) degrades retrieval of a queried source bit at a target node at fixed 3-hop distance, comparing `GCN-4`, `GCN-3`, and `GCN-3-TOGL-1` (local H₀ variant).

```sh
make oversquashing
```

This single command automatically:
1. Generates the synthetic dataset (1,536 train / 384 val / 384 test graphs, 40 nodes each, 16 sources, nested cuts of 16 / 4 / 1 edges, balanced counterfactual bit pairs).
2. Computes structural statistics, reachability audits, and example plots (`stats/`).
3. Trains all 3 architectures across 3 random seeds on the fixed split (`training/`).

Reference results: [RESULT.md](src/experiments/oversquashing/results/reference/RESULT.md) · [summary.csv](src/experiments/oversquashing/results/reference/summary.csv) · [detailed notes](src/experiments/oversquashing/README.md).

---

### 2.3 Node classification — PATTERN and CLUSTER pilot

Evaluates `GCN-4`, `GCN-3`, and `GCN-3-TOGL-1` (local H₀ variant) on two inductive node-classification benchmarks:
- **PATTERN** (2 classes): predict whether each node belongs to the planted motif; all nodes are scored.
- **CLUSTER** (6 classes): predict the community of each unrevealed node given one revealed node per community; revealed anchor nodes participate in message passing, while only unrevealed nodes contribute to training loss, validation selection, and primary accuracy.

```sh
make node-classification
```

This command extracts the bundled pilot splits (`src/experiments/node_classification/inputs/pilot-splits.zip`, containing the first 128 graphs of each official train/val/test split) and trains all 3 models over 3 seeds on both datasets (18 fits total).

To run on full local PyG splits instead, point `GTML_DATA` to a directory containing `PATTERN/` and `CLUSTER/` (see [src/experiments/node_classification/README.md](src/experiments/node_classification/README.md)).

Reference results: [summary.csv](src/experiments/node_classification/results/reference/summary.csv) · [config.json](src/experiments/node_classification/results/reference/config.json).

---

### 2.4 Archived paper figures & benchmark structure analyses

- **Paper reproduction tables & plots (no training):**
  ```sh
  make paper-figures
  ```
  Rebuilds Figure 1, Tables 1–2, and all per-dataset plots from the 1,086 archived runs in `src/experiments/paper_reproduction/results/reference/metrics.zip`. Reference: [tables.md](src/experiments/paper_reproduction/results/reference/tables.md).
- **Benchmark graph statistics & paired TOGL gains (no training):**
  ```sh
  make benchmark-summary
  ```
  Recomputes paired fold/seed TOGL gains and exploratory Spearman correlations against archived graph statistics. Reference: [graph_stats.md](src/experiments/benchmark_structure/results/reference/graph_stats.md).
- **Descriptive dataset comparisons (IMDB-BINARY & REDDIT-BINARY vs. CIFAR10):**
  Precomputed interactive HTML reports are included in the repository: [IMDB comparison](src/experiments/dataset_comparisons/results/reference/IMDB/index.html) (full IMDB-BINARY, 1,000 graphs; note that the paper reproduction uses cleaned IMDB-BINARY with 493 graphs) and [REDDIT comparison](src/experiments/dataset_comparisons/results/reference/REDDIT/index.html). If raw datasets are placed under `src/data/` (or `GTML_DATA` / `IMDB_ROOT`), they can be regenerated with `make dataset-comparisons`.

---

## 3. Hyperparameters

### 3.1 Graph classification — Synthetic topology probes (`topology-probes`)

Defined in [src/experiments/topology_probes/experiments.py](src/experiments/topology_probes/experiments.py) (follows Table 1 / Figure 1 of the reproduction, with DeepSet only, 3 seeds, and `max_epochs = 300`).

| Hyperparameter | Value | Details |
|---|---|---|
| Datasets | 12 synthetic families | 1,000 balanced graphs each; 3-d $\mathcal{N}(0,1)$ node features (+1 binary mark in `METRIC-*`); random node permutation |
| Models | `GCN-4`, `GCN-3-TOGL-1`, `GCN-3-TOGL-1 (static)`, `GIN-4`, `GIN-3-TOGL-1` | `static` sets `fake=True` (no persistence pairing) |
| Hidden dimension (`hidden_dim`) | `146` | All models |
| Depth (`depth`) | `4` (baselines) / `3` + TOGL at `togl_position=1` | TOGL replaces the 2nd GNN layer |
| Residual connections / BatchNorm / Dropout | `True` / `True` / `0.0` | Applied in every GNN layer (`GIN` uses `train_eps=True`) |
| TOGL homology dimensions | H₀ + H₁ (`dim1=True`) | `dim0_out_dim = 32`, `dim1_out_dim = 32` |
| TOGL filtrations | `8` learned filtrations | Shared MLP (`share_filtration_parameters=True`), hidden dim `32` |
| TOGL embedding | DeepSet (`deepset=True`, `deepset_type='full'`) | `aggregation_fn='mean'`, `residual_and_bn=True` |
| Optimizer | Adam | `lr = 1e-3`, `weight_decay = 0.0` |
| Learning rate schedule | `ReduceLROnPlateau` on `val_loss` | Factor `0.5`, patience `10`, `min_lr = 1e-5`; training stops at `min_lr` |
| Maximum epochs / Batch size | `300` / `32` | Best validation-loss checkpoint evaluated on test |
| Loss function | Cross-entropy | 2 balanced graph classes |
| Repetitions (`seed`, `training_seed`) | `3` seeds (`0, 1, 2`) | Random split + initialization per seed |

### 3.2 Target-node retrieval (`make oversquashing`) and Node classification (`make node-classification`)

Both pilots share the exact same lightweight local H₀ TOGL implementation and optimizer settings (recorded in [oversquashing config.json](src/experiments/oversquashing/results/reference/config.json) and [node_classification config.json](src/experiments/node_classification/results/reference/config.json)).

| Hyperparameter | `make oversquashing` | `make node-classification` |
|---|---|---|
| Models compared | `GCN-4`, `GCN-3`, `GCN-3-TOGL-1` | `GCN-4`, `GCN-3`, `GCN-3-TOGL-1` |
| TOGL variant | Local residual H₀ (no H₁, no DeepSets, no BatchNorm) | Local residual H₀ (no H₁, no DeepSets, no BatchNorm) |
| Hidden width (`--width`) | `32` | `32` |
| Learned H₀ filtrations (`--filtrations`) | `2` | `2` |
| Head hidden activation | `ReLU` | `ReLU` |
| Optimizer | Adam (`lr = 0.003`, `weight_decay = 1e-5`) | Adam (`lr = 0.003`, `weight_decay = 1e-5`) |
| Gradient clipping | Global L2 norm `5.0` | Global L2 norm `5.0` |
| Batch size (`--batch-size`) | `64` graphs | `16` graphs (8 steps/epoch) |
| Warm-up phase (`--warmup-epochs`) | `20` epochs on **train-only direct edges** (Adam reset afterwards) | `10` epochs on **original training graphs** (Adam reset afterwards) |
| Main training epochs (`--epochs`) | `100` | `30` |
| Early stopping patience (`--patience`) | `100` (tolerance `1e-5`) | `30` (tolerance `1e-5`) |
| Checkpoint selection | Lowest pooled validation BCE | Lowest weighted validation cross-entropy |
| Loss function | Binary cross-entropy with logits (target node only) | Weighted cross-entropy (`weight = 1 − class_freq`, estimated once on supervised training nodes) |
| Dataset & split sizes | Synthetic: 1,536 train / 384 val / 384 test (40 nodes/graph; cuts: 16 / 4 / 1 edges; 3 hops) | `PATTERN` (2 classes, all nodes) & `CLUSTER` (6 classes, unrevealed nodes): first `128` graphs per official train/val/test split |
| Task interface / Graph control | `--task-interface keyed` (23 raw + 16 bound key×value = 39 features), `--graph-control original` | Native node features (`PATTERN`: 3, `CLUSTER`: 6), original graphs |
| Repetitions (`--seeds`) | `3` seeds (`0, 1, 2`) on **one fixed split** (not CV folds) | `3` seeds (`0, 1, 2`) on **one fixed split** (not CV folds) |
| Execution (`--threads`) | CPU, `1` thread, deterministic PyTorch | CPU, `1` thread, deterministic PyTorch |

> **Note:** Calling `experiments.oversquashing.train` directly without flags uses its shorter CLI defaults (`--task-interface raw`, `40` epochs, `0` warm-up, `10` patience, seed `0`; see [HYPERPARAMETERS.md](src/experiments/oversquashing/HYPERPARAMETERS.md)). `make oversquashing` runs the published reference protocol shown in the table above.

---

## 4. GCN model architectures

Two distinct GCN + TOGL families are used across the project and must not be conflated:
1. **Local residual GCN + local H₀ TOGL** (`NodeGCN` / `TargetGCN` in [src/experiments/oversquashing/train.py](src/experiments/oversquashing/train.py)), used in `make oversquashing` and `make node-classification`.
2. **Benchmarking-GNNs GCN + full H₀+H₁ TOGL** (`LargerGCNModel` / `LargerTopoGNNModel` in `topognn/models.py`), used in `topology-probes` (graph classification).

---

### 4.1 Local residual GCN & local H₀ TOGL (`oversquashing` and `node-classification`)

#### Layer order in `forward`

| Architecture | Forward pass between `encoder` and `head` |
|---|---|
| `GCN-3` | `Encoder` → `GCN 1` → `GCN 2` → `GCN 3` → `Head` |
| `GCN-4` | `Encoder` → `GCN 1` → `GCN extra` → `GCN 2` → `GCN 3` → `Head` |
| `GCN-3-TOGL-1` | `Encoder` → `GCN 1` → **`TOGLH0`** → `GCN 2` → `GCN 3` → `Head` |

#### Layer definitions

- **Graph convolution (`GCN`):** symmetric normalized adjacency with one self-loop per vertex, $\hat{A} = \tilde{D}^{-1/2}(A + I)\tilde{D}^{-1/2}$, and residual update:
  $$H^{(l+1)} = H^{(l)} + \mathrm{ReLU}\!\left(\hat{A}\, H^{(l)} W^{(l)} + b^{(l)}\right), \quad W^{(l)} \in \mathbb{R}^{32 \times 32}.$$
  There is **no** BatchNorm, GraphNorm, dropout, or global pooling.
- **Local H₀ topological block (`TOGLH0`, inserted after `GCN 1`):**
  1. **Learned node filtrations:** 2-layer MLP `Linear(32 → 32) → ReLU → Linear(32 → 2)` outputs 2 scalar filtration values per vertex. Edge filtration values are $\max(f(u), f(v))$.
  2. **Exact H₀ persistence pairings:** lower-star union-find computes `(birth, death)` per vertex and filtration (essential bars terminate at the component maximum; zero-persistence diagonal pairs are kept; gradients flow through gathered birth/death values).
  3. **Local vectorization & residual update:** concatenating `(birth, death)` across the 2 filtrations gives 4 features per node, mapped via `Linear(4 → 32) → ReLU → Linear(32 → 32)` and added residually to $H$.
  - *Scope:* This block has **no H₁ cycle branch**, **no DeepSets cross-node pooling**, and **no BatchNorm**.
- **Readout differences between tasks:**
  - **`TargetGCN` (`make oversquashing`, `keyed` interface):** locally appends `value × one_hot_key` at each node (`23 → 39` input features), extracts only the target node embedding $h_u \in \mathbb{R}^{32}$, passes it through `head` (`32 → 32 → 16`), and selects the logit matching the target's local query key via dot product.
  - **`NodeGCN` (`make node-classification`):** applies `head` (`32 → 32 → C`) independently to every node (`PATTERN`: $F_{\text{in}}=3, C=2$; `CLUSTER`: $F_{\text{in}}=6, C=6$).

#### PyTorch module layout (`GCN-3-TOGL-1`, showing `F_in → F_out`)

```text
NodeGCN / TargetGCN(
  (encoder): Sequential(
    (0): Linear(in_features=F_in, out_features=32, bias=True)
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
    (2): Linear(in_features=32, out_features=F_out, bias=True)
  )
  (topo): TOGLH0(                                   # GCN-3-TOGL-1 only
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
  # GCN-4 replaces (topo) with (extra): Linear(in_features=32, out_features=32, bias=True)
  # GCN-3 omits both (topo) and (extra)
)
```

#### Parameter counts (local H₀ pilots)

| Experiment (`F_in → F_out`) | `GCN-3` | `GCN-4` | `GCN-3-TOGL-1` |
|---|---:|---:|---:|
| Oversquashing (`keyed`: `39 → 16`) | 7,088 | 8,144 | 9,426 |
| Node classification — `PATTERN` (`3 → 2`) | 5,474 | 6,530 | 7,812 |
| Node classification — `CLUSTER` (`6 → 6`) | 5,702 | 6,758 | 8,040 |

---

### 4.2 Benchmarking-GNNs GCN & full TOGL (`topology-probes` graph classification)

Implemented in the original TOGL codebase (`topognn/models.py` and `topognn/layers.py`, Horn et al. 2022).

#### Layer order in `forward`

| Architecture | Forward pass |
|---|---|
| `GCN-4` | `Linear(F_in → 146)` → `GCNLayer 1` → `GCNLayer 2` → `GCNLayer 3` → `GCNLayer 4` → `global_mean_pool` → `MLP(146 → 73 → 36 → 2)` |
| `GCN-3-TOGL-1` | `Linear(F_in → 146)` → `GCNLayer 1` → **`SimpleSetTopoLayer (H₀ + H₁)`** → `GCNLayer 2` → `GCNLayer 3` → `global_mean_pool` (+ concat 32-d H₁) → `MLP(178 → 73 → 36 → 2)` |
| `GCN-3-TOGL-1 (static)` | Same as `GCN-3-TOGL-1` with `fake=True` (bypasses persistent homology pairing) → `global_mean_pool` → `MLP(146 → 73 → 36 → 2)` |

*(The probe suite also evaluates `GIN-4` and `GIN-3-TOGL-1`, which swap `GCNLayer` for `GINLayer` with `train_eps=True` and `global_add_pool`.)*

#### Layer definitions

- **`GCNLayer`:** `GCNConv(146, 146, add_self_loops=False)` → `BatchNorm1d(146)` → `ReLU` (`Identity` on the last layer) → residual addition `+ x` → `Dropout(0.0)`.
- **`SimpleSetTopoLayer` (inserted at `togl_position=1`, after `GCNLayer 1`):**
  - Computes 8 learned node filtrations via a shared MLP (`146 → 32 → 8`) and edge filtrations via endpoint maximum.
  - Runs the C++ batched persistent homology extension (`torch_persistent_homology`) for both **H₀** (connected components) and **H₁** (cycles).
  - Embeds persistence pairs with a full DeepSet module (`dim0_out_dim = 32`, `dim1_out_dim = 32`, mean aggregation), adds the H₀ representation back to node embeddings with residual + BatchNorm, and concatenates the 32-d graph-level H₁ vector before the classifier MLP.
- **Graph readout & classifier:** `global_mean_pool` over nodes, followed by a 3-layer MLP (`Linear(dim → 73) → ReLU → Linear(73 → 36) → ReLU → Linear(36 → 2)`).

#### Parameter counts (`topology-probes` GCN models)

| Input node features (`F_in`) | `GCN-4` | `GCN-3-TOGL-1` (DeepSet) | `GCN-3-TOGL-1` (static) |
|---|---:|---:|---:|
| `3` (`REG3-COMP`, `CSL-SKIP`, `TOPO-*`, `BOTTLENECK-*`) | 101,069 | 100,593 | 100,593 |
| `4` (`METRIC-*`, includes binary mark feature) | 101,215 | 100,739 | 100,739 |

---

## 5. Repository layout

```text
.
├── Makefile                          # Single-command entry points from the root
├── pyproject.toml / uv.lock          # Locked Python 3.9 CPU environment
├── results/                          # Fresh run outputs, grouped by experiment (gitignored)
├── scripts/
│   ├── run_experiment.py             # Dispatcher invoked by make targets
│   └── setup_togl_macos.sh           # Optional macOS installer for Python 3.8 TOGL env
├── src/
│   ├── experiments/
│   │   ├── oversquashing/            # Target-node bottleneck pilot (local H0 TOGL)
│   │   ├── node_classification/      # PATTERN & CLUSTER pilot + bundled pilot-splits.zip
│   │   ├── topology_probes/          # 12 synthetic graph-classification probes + archived metrics
│   │   ├── benchmark_structure/      # Structural statistics & paired TOGL gain correlations
│   │   ├── dataset_comparisons/      # Precomputed IMDB/REDDIT vs. CIFAR10 HTML reports
│   │   └── paper_reproduction/       # Archived 1,086-run metrics & figure/table scripts
│   ├── graph_stats.py                # REDDIT-BINARY vs. CIFAR10 structural comparison script
│   └── graph_stats_imdb.py           # IMDB-BINARY vs. CIFAR10 structural comparison script
└── tests/                            # Unit tests (make test)
```
