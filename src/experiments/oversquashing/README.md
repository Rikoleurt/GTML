# Oversquashing pilot

From the repository root, `make oversquashing` reproduces the [reference protocol](results/reference/config.json) in a fresh directory under `results/oversquashing/` at the repository root. The archived measurements come from run `20261130T220352519418Z`. The commands below expose individual steps and optional settings.


The aim is to observe whether difficulty transmitting information to a target
node depends on the bottleneck, then compare GCN-4, GCN-3 and GCN-3-TOGL-1.
Statistics describe structural constraints; they do not guarantee oversquashing
in a trained model.

## Quick start

From the repository root, using the dependencies declared in `../../../pyproject.toml`:

```bash
PYTHONPATH=src:. .venv/bin/python -m experiments.oversquashing.generate_dataset
PYTHONPATH=src:. .venv/bin/python -m experiments.oversquashing.graph_stats
PYTHONPATH=src:. .venv/bin/python -m experiments.oversquashing.train
```

Use the module commands above with `--help` to inspect their options.

The default dataset is saved in `artifacts/dataset`.
Generation refuses to overwrite an existing directory. Once the dataset exists,
run the other two commands directly, or choose a different `--output` for generation.
Statistics and training each create a timestamped output directory. All artifacts
are excluded from Git but remain on disk.

Plot labels, terminal messages and newly generated category names are in English:
`low`, `medium`, `high` refer to **bottleneck severity**, not connectivity.
Existing datasets with category names `faible`, `moyen`, `eleve` remain readable;
there is no need to regenerate them. Plotting functions also accept these legacy
names in existing metrics and statistics. Existing artifacts are not rewritten,
and loaded manifests retain their original provenance metadata.

Defaults: 1,536 training graphs, 384 validation graphs and 384 test graphs;
40 nodes per graph; one training seed; one CPU thread; width 32; up to 40 epochs;
early stopping after 10 epochs without improvement in validation loss.
No installation, download or external service is required at runtime.
All three categories are mixed during training: **one model per architecture and
seed**, then separate evaluation within each category.

For a brief execution check, which cannot assess learning:

```bash
PYTHONPATH=src:. .venv/bin/python -m experiments.oversquashing.train --epochs 2 --diagnostic-graphs 1
```

To examine variation after the pilot:

```bash
PYTHONPATH=src:. .venv/bin/python -m experiments.oversquashing.train --seeds 0 1 2
```

These are seeds on **one fixed split**, not cross-validation folds.
Runtime depends on the machine. Increase the budget only if the curves indicate
that learning has not converged. Chance-level performance with a short budget
does not establish oversquashing.

## If all three models stay at 50%

In the initial 200-epoch run, loss stayed close to 0.693 and predictions changed
very little when source values were modified. This observation does not isolate
oversquashing: the protocol also required learning key/value binding and selecting
the answer by key. Initial tests validated the data and gradients but did not
establish that an easier control could be learned. Additional epochs alone do
not resolve this diagnostic problem.

Two options separate these difficulties without regenerating or modifying the
dataset. Defaults retain the original protocol.

1. `--task-interface keyed` appends each source's locally indexed values
   (`value × one-hot key`). The head produces a score per key from the target
   representation, then selects the score corresponding to the local query.
   Binding and selection are explicit. There is no access to labels, global
   pooling or selection of the queried source before propagation. This change
   applies identically to all three architectures and is **a controlled task
   variant**, distinct from the original raw protocol.
2. `--graph-control direct` connects every source directly to the target, bypassing
   the cut. Both the message-passing adjacency and the adjacency used by TOGL are
   changed in memory. Original files, features, labels and splits remain identical.
   Categories then refer only to the original graphs.

Start with the easier control:

```bash
PYTHONPATH=src:. .venv/bin/python -m experiments.oversquashing.train --task-interface keyed --graph-control direct --epochs 100 --patience 100
```

Then use the same interface and budget on the bottlenecks:

```bash
PYTHONPATH=src:. .venv/bin/python -m experiments.oversquashing.train --task-interface keyed --graph-control original --epochs 100 --patience 100
```

If even the control stays at 50%, diagnose optimization before interpreting the
cuts. If it learns while the original graphs fail, information transmission
merits investigation. Adding edges also changes distances and degrees, so this
comparison alone is not causal proof. The 100-epoch budget was proposed for
diagnosis; these commands were left to the user when the options were introduced.

A test without optimization explicitly constructs weights that solve the keyed
task in all three categories. It verifies that the representation permits a
solution, **not that training will find it**. Final `_last.pt` checkpoints are
saved alongside the best validation checkpoint, and losses are printed during
training.

### Diagnosing an inactive ReLU head

In the final keyed/original checkpoints from November 30, 2026, only one of the
32 hidden head units was active on the 16 validation examples examined, for each
architecture. Mean logit sensitivity to source values was approximately 1e-13.
The direct control learned on the training split but showed a substantial
train/validation gap and highly confident, sometimes incorrect predictions.

`--head-activation leaky_relu` replaces only the hidden head ReLU with a LeakyReLU
with negative slope 0.1. The backbone and TOGL retain the selected configuration.
This option applies to all three models and is recorded in outputs. The default
remains `relu` for reproducibility. The proposed controlled diagnostic command was:

```bash
PYTHONPATH=src:. .venv/bin/python -m experiments.oversquashing.train --task-interface keyed --graph-control original --head-activation leaky_relu --epochs 100 --patience 100
```

This avoids an exactly zero head gradient for negative preactivations. It does
not guarantee learning or establish ReLU as the sole cause of the plateau.
The associated test checks the gradient slope without optimizer steps. No training
was launched when this option was added.

`sensitivity.csv` includes `head_zero_activation_fraction`. Reported test scores
always use the checkpoint with the lowest validation loss, which may differ from
the final epoch. Validation accuracy can increase while loss also increases if
incorrect predictions become more confident; an early checkpoint may then be
selected.

### Learn with direct edges first, then retain the three-hop task

`--warmup-epochs` adds a fixed-budget warm-up phase. Weights are retained, but all
source-to-target edges added for warm-up are removed before main training.
All three architectures follow the same protocol, with identical widths, labels
and splits.

```bash
PYTHONPATH=src:. .venv/bin/python -m experiments.oversquashing.train --task-interface keyed --graph-control original --warmup-epochs 20 --epochs 100 --patience 100
```

The procedure is:

1. Initialize the model and measure diagnostics on the original validation graphs.
2. Run 20 epochs on **the training split only**, with direct edges. All three
   original categories remain mixed. Use the final warm-up weights, without
   consulting the test split to choose the duration.
3. Return to the original three-hop graphs, retain weights, reset Adam optimizer
   state and run up to 100 additional epochs.
4. Select the checkpoint using validation loss on original graphs, then evaluate
   the test split with those same original topologies.

For a given seed, main-phase minibatches follow the same order as without warm-up.
TOGL pairings use the same edges as the GCN in each phase. Dataset files remain
unchanged. Warm-up is disabled by default and requires `--graph-control original`.
No training was launched when this protocol was implemented.

The motivation was a diagnostic without additional training: on a validation
pair, GCN-3 weights learned with direct edges retained a difference between target
representations when applied to the original graph. GCN-3 trained from scratch on
that graph produced an almost zero difference. **A signal does not guarantee a
correct prediction**: direct transfer without further training remained at 50%
validation accuracy. The second phase is intended to learn how to use that signal
on the original topology; its effectiveness must be measured.

Additional outputs:

- `warmup_history.csv`: warm-up history, separate from `history.csv`.
- `*_warmup.pt`: final warm-up weights, marked as `direct`.
- `sensitivity.csv`, stage `after_warmup`: probes on original graphs immediately
  after warm-up.
- `warmup_seconds` and `total_training_seconds`: include warm-up cost when comparing
  models. `training_seconds` remains the cost of the main phase alone.

Success would indicate that this protocol facilitates optimization. It would not
establish TOGL superiority or oversquashing as the sole cause of the earlier
plateau. Compare all three models with identical warm-up and check multiple seeds
before drawing conclusions.

## Data and task

The dataset is fully synthetic, inspired by hub and cut motifs. It contains no
graphs extracted from REDDIT-BINARY or IMDB-BINARY and does not reuse their labels.
It is not an exact reproduction of Tree-NeighborsMatch.

- Left group: 16 sources and 4 gateways. Each source has a unique one-hot key and
  a bit encoded as -1 or +1.
- Right group: 4 gateways, one target `u` and 15 other nodes.
- The target receives a query key and must predict the corresponding source bit.
  The answer is never supplied at the target.
- Half the source bits are 0 and half are 1, so a simple majority cannot solve the
  task. Both labels are balanced; chance accuracy is 50%.
- A continuous attribute independent of the label reduces filtration ties.
  Node indices are randomly permuted.

Each family provides two queries, two bit states (original and complement), and
three cuts, for twelve examples: **low = 16 edges, medium = 4, high = 1** under the
default gateway count. Cuts are nested. Features, query, answer and node count are
identical across the three versions of each query and bit state. Every source is
**three hops** from the target, including in the single-edge version.

For each query and topology, both answers occur with exactly the same target-side
features: only source bits are inverted. A model ignoring source values therefore
cannot exceed 50%, even on training data. This neutralizes accidental key/label
correlations.

Each family stays entirely within one split. Key-indexed bit vectors are also
distinct across families, including across splits. Paired examples must not be
treated as independent observations in statistical analysis: the grouping unit
is the family.

NPZ files contain `x`, `adj`, `y`, `target`, `source_mask`, `side`, `query_source`,
`category`, `family`, `counterfactual`, `cut_edges` and `value_signature`. Only `x`,
adjacency and target index enter the model; other metadata support checks.
`manifest.json` records parameters and file SHA-256 hashes.

## Models and scope of TOGL

All models share a local MLP encoder, equal width, normalized GCN convolutions
with self-loops and residual connections, and the same binary head applied
**only at the target**. No global pooling, BatchNorm or GraphNorm provides a
shortcut to the GCNs. For a given seed, shared modules start with identical
weights and minibatches follow the same order.

- GCN-3: three local convolutions.
- GCN-4: four local convolutions.
- GCN-3-TOGL-1: GCN → TOGL → GCN → GCN.

The topological block is a **lightweight reimplementation of the node-level H0
variant**: two MLP-learned filtrations, edge filtration by the maximum of endpoint
values, exact union-find pairings, local vectorization of birth/death pairs, and
residual addition. Essential bars end at the maximum filtration value within
their component. Zero-persistence pairs are retained. Gradients pass through the
selected values, not discrete pairing decisions. Pairings are recomputed every
forward pass; only edges and fixed GCN normalization are cached.

**This is not the full TOGL Table 2 configuration**: there is no H1 branch,
DeepSets with global interaction, or BatchNorm. Official code requires a native
extension absent from this environment; this H0 implementation uses NumPy and
PyTorch without compilation. Filtration ties are resolved by vertex order;
pairings and derivatives can be ambiguous at exact ties. Results for this variant
must not be attributed to all TOGL variants.

Design references: [TOGL paper, §4](https://arxiv.org/pdf/2102.07835),
[official layers](https://github.com/BorgwardtLab/TOGL/blob/main/topognn/layers.py),
[NeighborsMatch](https://arxiv.org/html/2006.05205v4#S4.SS1).

## Outputs and interpretation

`graph_stats.py` reuses `graph_stats` from `src/graph_stats.py` and writes:

- `graph_stats.csv`, `summary.csv`: degrees, connectivity, bridges, articulation
  points, independent cycles, cut conductance, distances, queried-source-to-target
  connectivity and sources per cut edge.
- `linear_gcn3_*`: weights of the normalized three-step propagation operator,
  without learned weights or nonlinearities; structural indicators only.
- `audit.json`: split leakage checks, task validity, paired conditions and
  reachability within three layers.
- `examples_10.png`, `examples.json`: ten graphs and their identifiers (fewer if
  the training split contains fewer than ten graphs).
- `statistics.png`: descriptive comparison of all three categories.

`train.py` selects the checkpoint using validation loss only, then evaluates the
test split. It produces:

- `metrics.csv`: accuracy and loss by split/category, parameters, epochs and time.
  Repeated training times on multiple rows refer to the same run and must not
  be summed.
- `summary.csv`: mean test accuracy and standard deviation across seeds. Standard
  deviation is blank for one seed; it is not a confidence interval.
- `history.csv`, `accuracy.png`: learning curves and accuracy by bottleneck.
- `predictions.csv`: test predictions matchable by family/category/key/counterfactual state.
- `sensitivity.csv`: probes on the **same validation graphs** at initialization
  and after training: logit gradients with respect to source values, sensitivity
  share of the queried source, effect of flipping its bit and relative embedding
  dispersion. The bit flip is a local probe outside the balanced-bit constraint;
  it is not used to measure test accuracy. A large gradient alone does not prove
  useful transmission.
- `.pt` checkpoints and `config.json`: weights, settings, versions and provenance.
  `_last.pt` denotes the final epoch; unsuffixed checkpoints use the best validation
  epoch. To reload a model, also pass
  `task_interface=checkpoint.get('task_interface', 'raw')` and
  `head_activation=checkpoint.get('head_activation', 'relu')` to `TargetGCN`;
  prepare graphs with `graph_control=checkpoint.get('graph_control', 'original')`.

Additional edges also change degrees, cycles and GCN normalization. Parameter
counts differ across architectures. Higher accuracy with TOGL alone cannot
isolate oversquashing. More convincing evidence would be a smaller degradation
in **both accuracy and transmission** as the bottleneck tightens, repeated across
seeds. A capacity-matched control would be needed for a stronger scientific
conclusion. No pilot result establishes general TOGL superiority on REDDIT-BINARY
or IMDB-BINARY.

## Tests

```bash
PYTHONPATH=src:. .venv/bin/python -m unittest discover -s tests -p 'test_oversquashing.py' -v
```

Tests cover a retrieval oracle, distances, splits, reproducibility, known H0
intervals and gradients, permutation equivariance and batch isolation. The warm-up
protocol test mocks training and evaluation to check phase order and weight
transfer without optimizer steps.
