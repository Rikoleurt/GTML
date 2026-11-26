# Reproducing TOGL — Figure 1, Table 1, Table 2

Reproduction of Horn et al., *Topological Graph Neural Networks* (ICLR 2022), plus a follow-up
graph-structure analysis. This one file covers how to run everything and logs every decision that
departs from, or is not pinned down by, the paper and the original code.

Scripts added on top of the original code (nothing in `topognn/` was modified):

| File | Purpose |
|---|---|
| `run_one.py` | One training run → `results/<group>/<dataset>/<model>/<variant>/<fold|seed>.json`. Same model/data/LR schedule/stop-on-min-lr as `topognn/train_model.py`, minus the hard-coded W&B logger (authors' private entity). Reports the best-val-loss checkpoint ("restored_*" in the original). Adds ROC-AUC for binary tasks (MOLHIV). |
| `experiments.py` | The full run matrix (1086 runs). `list`, `run` (local, parallel, resumable), `slurm` (emit commands). |
| `fig1_baselines.py` | WL-subtree and static-PH + linear SVM baselines for Figure 1. |
| `aggregate.py` | → `output/figure1.png`, `output/figure1.csv`, `output/tables.md` (ours next to paper values). |
| `graph_stats.py` | Structural statistics per data set vs. TOGL − GNN-4 gain → `output/graph_stats.{md,csv,png}`, `togl_gain.csv`, `graph_stats_corr.csv` (see section 7 of the decision log). |
| `slurm_array.sh` | Job array for the GPU-scale data sets. |

## Using this folder from the GTML repository

This folder holds only our additions. The original TOGL code (`topognn/`, `data/`, the
persistent-homology extension) is **not copied here**: fetch it at the exact commit we used, then link this
folder into it as `repro/`. Every script expects to live in `<TOGL checkout>/repro/` and runs unchanged.

```bash
git clone https://github.com/BorgwardtLab/TOGL.git && cd TOGL
git checkout d0c986cf829ca6bbae1a23e5cdab1c99146503cd          # the commit we reproduced
git config submodule.repos/torch_persistent_homology.url \
    https://github.com/ExpectationMax/torch_persistent_homology.git   # upstream uses SSH
git submodule update --init                                       # extension at eea8801
sed -i '' 's/"setuptools", "torch"]/"setuptools", "torch==1.8.1"]/' \
    repos/torch_persistent_homology/pyproject.toml                 # see decision log §1 (GNU sed: drop '')
ln -s /path/to/GTML/togl_repro repro                               # this folder, as TOGL/repro
```

Then follow "Local environment" below from inside the TOGL checkout. Results, logs and generated data are
written into this folder (`results/`, `logs/`) or the TOGL checkout (`data/`) and are git-ignored.

**Raw per-run results and logs are not on this branch** (following the GTML convention of not committing
`reproduction/results/table*`). All numbers are in `output/`. The raw JSONs and logs (≈2100 files) are on the
GTML branches `togl-repro` (reproduction) and `dev` (reproduction + probes), under `repro/results/` and
`repro/logs/`. Copy them into this folder to re-run `aggregate.py` or `graph_stats.py` without retraining.

Note: `graph_stats.py` here is the TOGL-gain analysis (decision log §7); it is unrelated to `src/graph_stats.py`
at the GTML root.

## Local environment (Apple Silicon)

The code pins Python 3.8 / torch 1.8.1 / PyG 1.6.3 / DGL 0.6, which have no arm64
builds, so the env is x86_64 under Rosetta:

```bash
export MAMBA_ROOT_PREFIX=~/mamba
micromamba create -n togl --platform osx-64 -c conda-forge python=3.8 pip
PY=~/mamba/envs/togl/bin/python
$PY -m pip install torch==1.8.1 numpy==1.21.6 scipy==1.7.3
$PY -m pip install torch-scatter torch-sparse torch-cluster torch-spline-conv \
    -f https://data.pyg.org/whl/torch-1.8.0+cpu.html --only-binary=:all:
$PY -m pip install torch-geometric==1.6.3 pytorch-lightning==1.2.10 torchmetrics==0.2.0 \
    wandb==0.10.33 giotto-tda==0.4.0 python-igraph==0.8.3 networkx==2.6.3 scikit-learn==0.24.2 \
    pandas==1.3.5 dgl==0.6.1 ogb==1.3.3 tadasets==0.0.4 protobuf==3.20.3 tensorboard==2.9.0 \
    numba==0.55.2 llvmlite==0.38.1 googledrivedownloader==0.4 rdflib==6.1.1 h5py==3.7.0 \
    ase==3.22.1 "setuptools<60" matplotlib
# C++ persistent-homology extension (built in place) + repo on sys.path
(cd repos/torch_persistent_homology && $PY -c "import build,setuptools,sys; kw=dict(name='torch_persistent_homology',version='0.1.0',packages=['torch_persistent_homology']); build.build(kw); sys.argv=['setup.py','develop','--no-deps']; setuptools.setup(**kw)")
echo "$PWD" > ~/mamba/envs/togl/lib/python3.8/site-packages/togl.pth
# NECKLACES is not shipped; regenerate it
(cd data/SYNTHETIC && $PY datagen.py --dataset Necklaces)
```

## Running

```bash
PY=~/mamba/envs/togl/bin/python
$PY repro/experiments.py list                                # status per group/data set
caffeinate -i $PY repro/experiments.py run --where local --jobs 7   # resumable
$PY repro/fig1_baselines.py
$PY repro/aggregate.py
$PY repro/graph_stats.py                                     # needs CIFAR10/PATTERN/CLUSTER locally (prepare_data.py)
```

## Cluster setup (Linux + CUDA) for MNIST, CIFAR10, PATTERN, CLUSTER, MOLHIV

These 216 runs take ~8–15 h each on a laptop CPU. On a GPU node:

```bash
conda create -n togl python=3.8 && conda activate togl
pip install torch==1.8.1+cu111 -f https://download.pytorch.org/whl/torch_stable.html
pip install torch-scatter torch-sparse torch-cluster torch-spline-conv -f https://data.pyg.org/whl/torch-1.8.0+cu111.html
# then the same pip line as above with plain dgl==0.6.1 (only used to load TU data) and wandb==0.24.2
# (0.10.33 rejects the current 86-character W&B API keys); install conda-forge gxx_linux-64=9
# (torch 1.8 headers fail with GCC 13) and cudatoolkit=11.1 (libcusparse for torch-sparse);
# build the PH extension with CC/CXX from the env, add togl.pth, run repro/prepare_data.py in a CPU job
python repro/experiments.py slurm --where cluster > repro/cluster_jobs.txt
sbatch --array=1-$(wc -l < repro/cluster_jobs.txt)%16 repro/slurm_array.sh
```
Copy `repro/results/` back next to the local results and re-run `aggregate.py`.

### Moving unfinished local runs to the cluster
A run counts as done once its `results/.../*.json` exists, and every command skips
finished runs. To hand the rest over: stop the local runner (runs in progress are
lost and redone), copy the repo **with** `repro/results/` (the `*_run/` checkpoint
dirs can be excluded), then generate jobs for everything still missing with
`--where all` instead of `--where cluster`. Don't keep the local runner going after
generating the job list, or both machines will run the same jobs.
The persistent-homology computation itself is CPU-only C++ even on GPU nodes,
so give each job a few CPUs.

## Decision log — where this reproduction differs from the paper

The original model code in `topognn/` is **unmodified**. Every change lives in `repro/`.

Status as of 2026-11-18: all 1086 runs finished (one JSON each under `results/`, plus `results/fig1_baselines.json`). Numbers are in
[output/tables.md](output/tables.md) and [output/figure1.csv](output/figure1.csv).

---

### 1. Software environment

| Decision | Original | Ours | Why |
|---|---|---|---|
| Platform (local) | Linux, Py 3.7/3.8 | macOS arm64, x86_64 env under Rosetta (micromamba, `--platform osx-64`) | torch 1.8.1 / PyG 1.6.3 / DGL 0.6 have no arm64 builds |
| Dependency manager | `poetry` + `install_deps_*` | pinned `pip` install (see "Local environment" above) | poetry lock no longer resolves cleanly |
| Platform (cluster) | — | torch 1.8.1+cu111, cudatoolkit 11.1, conda-forge `gxx_linux-64=9` | torch 1.8 headers fail with GCC 13; torch-sparse needs libcusparse |
| W&B version (cluster) | 0.10.33 | 0.24.2 | 0.10.33 rejects current 86-character API keys |
| PH extension | installed via poetry | `torch_persistent_homology` built in place + `togl.pth` on `sys.path` | same code, different install route |
| PH extension build requirement | `repos/torch_persistent_homology/pyproject.toml`: `requires = [..., "torch"]` | changed locally to `"torch==1.8.1"` | otherwise the build pulls a newer torch. This edit is inside a third-party submodule and is **not** in this repo, so redo it by hand after cloning |
| Exact package versions | — | [requirements-repro.txt](requirements-repro.txt) (`pip freeze` of the local env) | for reference; install order still matters, follow "Local environment" |
| Submodule URL | SSH (`git@github.com:`) | HTTPS | clones without a GitHub SSH key |

### 2. Training and evaluation

| Decision | Paper / code default | Ours | Notes |
|---|---|---|---|
| Logger | hard-coded W&B logger, authors' private entity | removed in `run_one.py` (results go to JSON) | can't log to their entity |
| Reported checkpoint | "restored_*" metrics | best-validation-loss checkpoint | we believe this matches; last-epoch test is also saved in each JSON |
| DataLoader workers | 2–4 | `num_workers=0` | 15–30× faster on macOS. Side effect: random node features (Table 1) come from a different RNG stream |
| Hidden dim | 138–146, tuned to match parameter counts | **146 for every model** | TOGL models land within ~10 % of the GNN-4 parameter count |
| Batch size | not stated per data set | TU: 20; MNIST/CIFAR10/PATTERN/CLUSTER/MOLHIV: 128 (Dwivedi et al.); synthetic: 32 | |
| Repetitions | not fully stated | DD/ENZYMES/PROTEINS_full: 10 benchmark folds. IMDB-B/REDDIT-B: 5 stratified folds (code's fixed `n_splits=5`). Fixed-split data sets: 4 seeds. Synthetic: 5 seeds (split + init) | |
| TOGL embedding | DeepSet vs. coordinate functions | both run; **higher mean val acc wins** per table cell (marked ᴰ / ᶜ) | our reading of App. I |
| TOGL homology dims | paper uses dim 0 + dim 1 | `--dim1 True` | the CLI default is `False`; we follow the paper |
| TOGL placement | GNN-3-TOGL-1 | `--depth 3 --togl_position 1` (TOGL replaces the 2nd layer) | follows App. D/E |
| Other TOGL settings | Tables S5–S6 | 8 filtrations, filtration hidden 32, 3 coordinate functions, residual + BN, shared filtration params, dropout 0 | follows paper |
| LR schedule | Table S5 | TU: 7e-4 → 1e-6, patience 25. Others: 1e-3 → 1e-5, patience 10. Stop at min LR | follows paper |
| GAT heads | not stated | 1 (code default) | |
| MOLHIV metric | ROC-AUC | added ROC-AUC computation to `run_one.py` | original code logs accuracy only |

### 3. Data sets

| Data set | Decision | Why / consequence |
|---|---|---|
| PROTEINS (Table 1) | run as **PROTEINS_full** | gives benchmark folds; the paper's column name is ambiguous |
| IMDB-BINARY, REDDIT-BINARY | `--legacy False` (PyG `TUDataset`, `cleaned=True`) | the legacy DGL loader maps REDDIT-B labels {-1,1} → {0,2} (crash) and drops degree features |
| ↳ consequence | **cleaned versions are used: IMDB-B 493 graphs (not 1000), REDDIT-B 1998 (not 2000)** | isomorphic duplicates removed. Not directly comparable to papers using the full sets |
| Structure-only (Table 1) | `--use_node_attributes False` → 3-d random node features | PATTERN keeps its own (random-by-construction) features |
| NECKLACES | regenerated with `data/SYNTHETIC/datagen.py` | not shipped with the repo, so this is **not the authors' exact data** |
| CYCLES | loaded from `data/SYNTHETIC/Cycles_3` | the code appends `_{min_cycle}` to the name |

### 4. Figure 1 baselines (`fig1_baselines.py`)

| Baseline | Paper | Ours |
|---|---|---|
| PH | vectorisation not specified | degree-filtration Betti curves + linear SVM |
| WL | not fully specified | repo WL relabelling, degree labels, linear SVM; C ∈ {1e-4 … 1e4} by inner 5-fold CV; 10 × outer 5-fold CV |

### 5. Not re-run

GatedGCN, WL and WL-OA rows of Table 2 are literature citations in the paper; we did not reproduce them.

### 6. Notable differences from the paper's numbers

These are differences between our results and the paper's, beyond the expected noise.
See [output/tables.md](output/tables.md) for everything.

* **Table 1 MNIST, GCN-3-TOGL-1**: 78.0 vs. 84.8 (GCN-4 also lower: 72.1 vs. 76.2).
* **Table 2 ENZYMES, GCN-4**: 55.7 vs. 65.8. ENZYMES fold variance is very high (std up to 16 pp).
* **Table 2 GAT-4 on REDDIT-B / ENZYMES**: much *higher* than the paper (74.6 vs. 44.2; 45.3 vs. 26.8).
  So the TOGL gain there is smaller than reported.
* **Table 2 IMDB-B, GCN-4**: 74.4 vs. 68.6. This may be due to the cleaned data set (section 3).
* **Table 1 PATTERN, GAT**: GAT-3-TOGL-1 beats GAT-4 here (69.8 vs. 63.0). The paper has the opposite (59.6 vs. 73.1).

### 7. Graph-structure analysis (`graph_stats.py`, added 2026-11-18)

Not part of the paper.

| Decision | Choice |
|---|---|
| Graph representation | undirected simple graph (self-loops and duplicate edges removed) |
| Sampling | at most 3000 graphs per data set, `numpy` seed 0 (affects MNIST, CIFAR10, MOLHIV, PATTERN, CLUSTER) |
| Loaders | the same as training (legacy for DD/ENZYMES/PROTEINS_full; cleaned TU for IMDB-B/REDDIT-B; all splits pooled) |
| Data-set summary | median over graphs; `is_forest` and `frac_girth_ge5` are fractions of graphs |
| Central quantity | cycle rank β₁ = m − n + c (the dim-1 homology TOGL sees). β₁/n is nearly a linear function of average degree, so the two are redundant |
| "Topology signal" probe | 5-fold CV logistic regression: size features (n, m) vs. size + topology features. The difference estimates label signal in structure beyond size. Graph-level tasks only. PATTERN/CLUSTER get edge label-homophily instead |
| TOGL gain | TOGL − GNN-4 per backbone, **paired by fold/seed**, using the same DeepSet/coord selection as `aggregate.py` |
| Correlations | Spearman across data sets of the gain (averaged over backbones). Only 6 (Table 1) / 8 (Table 2) data sets, so **treat every correlation as exploratory** |
| Extra downloads | CIFAR10, PATTERN, CLUSTER downloaded locally via `prepare_data.py` (they had only been on the cluster) |

### 8. Probe experiments — when does TOGL help? (`probe/`, added 2026-11-25)

Not part of the paper. Controlled synthetic data sets that each isolate one property, to test *which* kinds of
structure TOGL helps with. Results: `output/probe_results.{md,csv,png}`; example graphs: `output/probe_examples.png`.

```bash
python repro/probe/gen_data.py                 # data + PyG caches (serially; parallel jobs must not build caches)
python repro/probe/experiments.py run --jobs 7 # 12 data sets x 5 models x 3 seeds = 180 runs, resumable
python repro/probe/aggregate.py                # table + figure
python repro/probe/draw_examples.py            # example graphs
python repro/probe/draw_verdicts.py            # where it works / fails, with explanations
python repro/probe/draw_datasets.py            # the four main families: examples, results, limitations
python repro/probe/draw_dataset_cards.py       # one card per data set -> output/probe_datasets/
python repro/probe/oversquash_stats.py         # spectral gap / Forman curvature vs. TOGL gain on the benchmarks
```

| Decision | Choice |
|---|---|
| Data format | as the paper's SYNTHETIC data: 1000 graphs, balanced, 3-d N(0,1) node features (+1 "mark" feature in METRIC), random node order, seed `zlib.crc32(name)` |
| Data sets | REG3-COMP (3-regular, 1 vs 2 components), CSL-SKIP (C_n(1,3) vs C_n(1,4), n = 30–50), TOPO-r (2r-cycle vs two r-cycles, r = 4…32), METRIC-r (2r-cycle, marks at distance r vs r/2, r = 8…32), BOTTLENECK-c (two 3-regular clusters of c nodes, disconnected vs joined by a 2-edge cut, c = 8…32). Within a data set all nodes have the same degree |
| Models | GCN-4, GCN-3-TOGL-1, GCN-3-TOGL-1 static (`fake=True`), GIN-4, GIN-3-TOGL-1 |
| Settings | as Table 1 (batch 32, LR 1e-3 → 1e-5, patience 10, hidden 146, 8 filtrations, dim 0 + dim 1, TOGL at position 1) **except**: DeepSet embedding only (no coord-function variant), 3 seeds, `max_epochs` 300 |
| Correction | CSL-SKIP was first described as differing in girth (4 vs 5). Wrong: both have girth 4. C_n(1,3) has 2n 4-cycles and no 5-cycles; C_n(1,4) has n of each |
| Known confound | BOTTLENECK class 0 is disconnected, so β₀ differs (2 vs 1). It tests "connectivity through a bottleneck", **not** over-squashing of information inside a connected graph |
| Rook vs Shrikhande | analytic check only (not trained): identical dim-0/1 diagrams under degree filtrations; under 2000 random filtrations KS p = 0.31 (dim 0) and 0.94 (dim 1) |

Findings (test accuracy %, mean over 3 seeds, chance 50):

* **TOGL helps when the label is a Betti number, and the gain does not depend on distance.** TOPO-8…32 and
  BOTTLENECK-8…32: TOGL ≈ 97–100 for both backbones, GNNs ≈ 50–64; REG3-COMP 93–97 vs 64–68. The static ablation is
  at chance, so the gain comes from persistent homology, not from extra parameters.
* **When the structure is within reach of message passing, TOGL adds nothing.** TOPO-4 (r = 4 lies inside the
  4-hop receptive field): all models ≈ 96–100.
* **GNNs fail to count components even when each component is small.** In BOTTLENECK-8 every cluster lies within
  3 hops (component diameter ≤ 3; 5–6 when the two are joined), yet GCN-4/GIN-4 reach only 59–64; REG3-COMP
  (component diameter 3–8) gives 64–68. (Corrected 2026-11-25: an earlier version said these graphs fit entirely
  inside 4 hops, which is not true for the connected class.)
* **TOGL hurts when the label is local cycle structure or distance, because it replaces a message-passing layer.**
  METRIC-8 (marks 4 hops apart): GCN-4 100, GCN-3-TOGL-1 47, static 52. Three message-passing layers cannot connect
  marks 4 hops apart, and the static model fails the same way, so the cost is the lost layer, not the topology.
  CSL-SKIP: −9 (GCN) and −4 (GIN).
* **Neither helps with long-range metric information.** METRIC-16/32: every model is at chance.
* **Over-squashing on the benchmarks:** spectral gap and Forman curvature do not explain the TOGL gain (ρ = −0.37 / 0.00
  for the spectral gap; Forman |ρ| ≈ 0.6 with p = 0.11–0.21, confounded by degree). Inconclusive with 6–8 data sets.
