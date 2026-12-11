# When does a TOGL layer improve a GNN?

In this GTML project at the University of Fribourg, we studied when the topological information captured by TOGL improves predictions and how much computation it costs. The experiments below follow the order of the study.

## 1. Reproduce the paper’s results

We reproduced Figure 1 and Tables 1 and 2 from *Topological Graph Neural Networks* (Horn et al., 2022) to measure the performance differences between the baseline GNNs and their TOGL variants.

| Goal | Command from the repository root |
|---|---|
| Rebuild the figures and tables from our recorded measurements | `make paper-figures` |
| Repeat all 1,086 training runs and the baseline evaluations | `make paper-reproduction` |

[Our results alongside the paper’s values](src/experiments/paper_reproduction/results/reference/tables.md)

## 2. Investigate the performance differences

| Analysis | Command |
|---|---|
| Examine whether TOGL gains are associated with graph properties such as connectivity and cycles. Pair model scores by fold or training seed. | `make benchmark-structure` |
| Compare graph size and structure in IMDB-BINARY and REDDIT-BINARY with those of CIFAR10 superpixel graphs. | `make dataset-comparisons` |

These correlations are exploratory. The descriptive comparison uses the full IMDB-BINARY dataset (1,000 graphs). The paper reproduction uses the cleaned version (493 graphs). [Graph statistics and gains by benchmark](src/experiments/benchmark_structure/results/reference/graph_stats.md)

## 3. Test the limits of TOGL on classification tasks

| Task | Command |
|---|---|
| **Graph classification** — compare GCN, GIN and their TOGL variants on 12 synthetic datasets whose labels depend on connectivity, cycles or distance. | `make topology-probes` |
| **Target-node prediction** — narrow a bottleneck and measure whether a node can retrieve information from three hops away, with and without the local H₀ variant of TOGL. | `make oversquashing` |
| **Node classification** — evaluate the same H₀ variant on motif detection in PATTERN and community identification in CLUSTER. | `make node-classification` |

[Graph classification results](src/experiments/topology_probes/results/reference/probe_results.md) · [Target-node results](src/experiments/oversquashing/results/reference/RESULT.md) · [PATTERN and CLUSTER results](src/experiments/node_classification/results/reference/summary.csv)

## Run an experiment

From the repository root, install the environment with `uv sync --locked --python 3.9`. To check the paper reproduction, run **`make paper-figures`**. The repository includes the measurements it needs.

Each experiment stores its published results in `src/experiments/<experiment>/results/reference/`. A new run writes to `results/runs/<timestamp>/` and prints the path. The full paper reproduction, synthetic probes and benchmark structure analysis also require the historical TOGL environment. [Environment and dataset setup](src/experiments/paper_reproduction/README.md#setup)
