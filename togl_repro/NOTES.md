# Project notes — TOGL reproduction and "when does TOGL help?"

Working notes for collaborators. They cover everything tried so far, why it was tried, what came out, where
the files are, and the mistakes caught along the way. Setup details and the full list of deviations from the
paper are in [README.md](README.md); this file explains and indexes it.

*Last updated 2026-11-26. All times are local (CET). Dates come from git commits, file modification times and
the working-session log.*

Paper: Horn et al., *Topological Graph Neural Networks*, ICLR 2022 (arXiv 2102.07835). Original code:
`BorgwardtLab/TOGL`, unmodified in `topognn/`; everything we added lives in `repro/`.

---

## 1. Summary

1. **Reproduction.** We re-ran Figure 1, Table 1 and Table 2: 1086 runs, finished 2026-11-18. Most numbers are
   within noise of the paper. Five cells differ clearly ([§4.3](#43-where-we-differ-from-the-paper)).
2. **Benchmark structure vs. TOGL gain.** Structural statistics of the benchmark graphs barely predict where
   TOGL helps. With only 6–8 data sets, every correlation is exploratory. The clearest pattern is
   *headroom*: TOGL gains most where the base GNN is weak.
3. **Controlled probe experiments** (12 synthetic data sets × 5 models × 3 seeds = 180 runs, finished
   2026-11-25) give a clear rule:
   - **TOGL helps (+30 to +48 points)** when the label is a *count of connected components or cycles*, at any
     scale. Its gain does not shrink as the structure grows beyond what message passing can see.
   - **TOGL hurts (−4 to −53 points)** when the label is *local cycle structure* or a *distance*. It replaces a
     message-passing layer, so the network loses one hop of reach.
   - **TOGL is not needed** when the structure is small enough for the GNN to see.
   - **No model wins** on long-range signals that are not topological.
   - **TOGL is blind** to differences in cliques (Rook vs Shrikhande).
4. **Oversquashing is still open.** The benchmark check was inconclusive, and our BOTTLENECK probe turned out to
   be a component-count task ([§7](#7-corrections-and-mistakes-caught)).

---

## 2. Where everything is

### Code (all in `repro/`)

| File | What it does |
|---|---|
| [run_one.py](run_one.py) | One training run → one JSON. Used by every experiment, including the probes |
| [experiments.py](experiments.py) | Reproduction run matrix (1086 runs): `list`, `run`, `slurm` |
| [fig1_baselines.py](fig1_baselines.py) | WL and static-PH baselines for Figure 1 |
| [aggregate.py](aggregate.py) | Reproduction → `output/figure1.*`, `output/tables.md` |
| [graph_stats.py](graph_stats.py) | Structural statistics of the benchmarks vs. TOGL gain |
| [prepare_data.py](prepare_data.py), [slurm_array.sh](slurm_array.sh), [status.sh](status.sh) | Data download, cluster jobs, progress check |
| [probe/gen_data.py](probe/gen_data.py) | Generates the 12 probe data sets into `data/SYNTHETIC/<NAME>/` |
| [probe/run_probe.py](probe/run_probe.py) | Registers the probe data sets, then calls `run_one.py` (no library code changed) |
| [probe/experiments.py](probe/experiments.py) | Probe run matrix (180 runs) |
| [probe/aggregate.py](probe/aggregate.py) | Probe results → `output/probe_results.*` |
| [probe/oversquash_stats.py](probe/oversquash_stats.py) | Spectral gap and Forman curvature of the benchmarks vs. TOGL gain |
| [probe/draw_examples.py](probe/draw_examples.py), [draw_verdicts.py](probe/draw_verdicts.py), [draw_datasets.py](probe/draw_datasets.py), [draw_dataset_cards.py](probe/draw_dataset_cards.py) | Explanatory figures (below) |

### Results and figures (in `repro/output/`)

| File | Content | Use it for |
|---|---|---|
| [tables.md](output/tables.md) | Table 1 and Table 2, ours next to the paper's | Reproduction numbers |
| [figure1.png](output/figure1.png), [figure1.csv](output/figure1.csv) | Figure 1 (CYCLES, NECKLACES vs. depth) | Reproduction |
| [graph_stats.md](output/graph_stats.md) (+ `.csv`, `.png`, `graph_stats_corr.csv`, `togl_gain.csv`) | Benchmark structure, paired TOGL gains, correlations | §5 |
| [oversquash_stats.csv](output/oversquash_stats.csv) | Spectral gap and curvature per benchmark | §5.3 |
| [probe_results.md](output/probe_results.md) (+ `.csv`) | **Main probe table** | §6 |
| [probe_results.png](output/probe_results.png) | Probe accuracy vs. size, all models | §6 overview |
| [probe_examples.png](output/probe_examples.png) | One example graph per class for each family | Showing the data |
| [probe_where_it_works.png](output/probe_where_it_works.png), [probe_where_it_fails.png](output/probe_where_it_fails.png) | Examples grouped by verdict, with explanations | **Explaining the findings** |
| [probe_datasets.png](output/probe_datasets.png) | The four main families: examples, results, limitations | Discussing limitations |
| [probe_datasets/](output/probe_datasets/) `<DATASET>.png` | One card per probe data set (12) | Detail per data set |

### Raw data, results and logs

In the GTML repository this folder is `togl_repro/`, and it is used as `repro/` inside a checkout of the
original TOGL code (setup: [README.md](README.md), "Using this folder from the GTML repository"). Paths below are
relative to that TOGL checkout. **Raw results and logs are not on the GTML `main` branch**; they are on the
branches `togl-repro` (reproduction) and `dev` (reproduction + probes).

| Path | Content |
|---|---|
| `repro/results/{fig1,table1,table2}/…/*.json`, `results/fig1_baselines.json` | One JSON per reproduction run: test metrics, best-val checkpoint |
| `repro/results/probe/<dataset>/<model>/<variant>/seed<i>.json` | One JSON per probe run (180) |
| `repro/logs/`, `repro/logs/probe/`, `repro/logs/probe_runner.out`, `repro/local_progress.log` | Training logs, one per run |
| `data/SYNTHETIC/<NAME>/{graphs.txt,labels.pt}` | Generated probe data (not in git; regenerate with `gen_data.py`) |
| `data/rook/{Rook,Shrikhande}.txt` | Rook 4×4 and Shrikhande graphs (analytic check only) |

### Git status (as of 2026-11-26)

- Remote `origin` is github.com/Rikoleurt/GTML.
- **`togl-repro`** (pushed 2026-11-18): the original TOGL repository plus the reproduction and
  graph-statistics work, including raw results and logs.
- **`dev`** (pushed 2026-11-26): `togl-repro` plus the probe experiments and these notes, again with raw
  results and logs.
- **`togl-repro-clean`** (prepared 2026-11-26): built from GTML `main`. It adds only this folder as
  `togl_repro/`: scripts, docs, summary tables and figures. It holds no copy of the original TOGL code and no
  raw results. This is the branch meant for merging into `main`.

---

## 3. Timeline

| When | What | Why |
|---|---|---|
| 2026-11-12 → 11-18 | Reproduction runs: local (7 in parallel, macOS) plus cluster (MNIST, CIFAR10, PATTERN, CLUSTER, MOLHIV) | Verify the paper's Figure 1, Table 1 and Table 2 |
| 11-16, 11-17 | Teammate's commits in GTML (initial commit, graph plots) | — |
| 11-18 17:27 | Request: structural analysis of the benchmark graphs; advice on what goes in the repo | Find *which data properties* make TOGL worthwhile |
| 11-18 17:31 | `graph_stats.py` written and run → `graph_stats.*`, `togl_gain.csv` | Compare structural statistics with TOGL's paired gain |
| 11-18 | Decision log written; README and README_v2 merged into one `README.md` | Record every deviation from the paper |
| 11-18 17:45 | Committed and pushed to `origin/togl-repro` (merged with GTML history) | Share with collaborators |
| 11-24 21:43 | Research question: *what kinds of data does TOGL help with, and when not?* Includes symmetric graphs and oversquashing | Target TOGL's use |
| 11-24 ~21:45 | Probe data sets designed and generated (`gen_data.py`, 12 data sets) | Each one isolates a single property ([§6.1](#61-the-data-sets)) |
| 11-24 ~21:47 | Bug fixed: BOTTLENECK generator added extra edges; seed made reproducible; parallel cache race fixed, results wiped, data regenerated ([§7](#7-corrections-and-mistakes-caught)) | Data correctness |
| 11-24 21:50 | `oversquash_stats.py` on the benchmarks → inconclusive | Does oversquashing explain the benchmark gains? |
| 11-24 21:53 → 22:59 | First 24 probe runs (REG3-COMP, CSL-SKIP; GCN models) | — |
| 11-24 ~23:00 | Runs **paused**: laptop on battery, CPU throttled (20–35 min per run) | Avoid draining the battery |
| 11-25 11:23 | Interim findings from REG3-COMP and CSL-SKIP; Rook vs Shrikhande checked analytically | — |
| 11-25 11:29 | `probe_examples.png`; **CSL girth claim corrected** | Show the data; drawing it exposed the error |
| 11-25 12:49 → 14:00 | Remaining 156 probe runs on mains power (≈2.5–7 min each, 0 failures) | — |
| 11-25 14:01 | `probe_results.*` aggregated; README §8 added. **BOTTLENECK confound recognised** | — |
| 11-25 18:49 | Request: does this add to the paper? Figures of where TOGL works and fails | Prepare to explain the results |
| 11-25 18:50 | `probe_where_it_works/fails.png` | — |
| 11-25 18:51 | Paper re-read in full; comparison corrected ([§6.5](#65-relation-to-the-paper)) | Check our claims against the text |
| 11-25 18:58 → 19:04 | `probe_datasets.png` and 12 per-data-set cards. Diameters measured → **"fits inside 4 hops" claim corrected** | Explain the data sets and their limits |
| 11-26 | This notes file | Hand-over to collaborators |

---

## 4. Part A — Reproduction (Figure 1, Tables 1–2)

### 4.1 What was run

- Figure 1: GCN with k = 1…8 layers, GCN-TOGL with k − 1 layers, WL and PH baselines on CYCLES and NECKLACES,
  5 seeds.
- Table 1 is structure only: random node features. Table 2 uses the benchmark features. Both compare GCN, GIN
  and GAT, each as a 4-layer GNN against GNN-3-TOGL-1 (TOGL replaces the 2nd layer).
- TOGL embedding: DeepSet and coordinate functions were both run; the one with the higher validation accuracy is
  reported in each cell.
- The full settings table is in [README §2](README.md).

### 4.2 Results

All numbers are in [output/tables.md](output/tables.md) and [output/figure1.csv](output/figure1.csv).
- **Figure 1 reproduces.** On CYCLES, a GCN needs ≥ 4 layers (98 %) while GCN-TOGL reaches 100 % from k = 1.
  On NECKLACES, GCN reaches at most 87 % and GCN-TOGL 98–99 %.
- **Table 1** (structure only): TOGL improves GCN on all 6 data sets and GAT on all 6, as in the paper. With GIN,
  TOGL roughly ties on DD and PROTEINS and loses on MOLHIV, also as in the paper.

### 4.3 Where we differ from the paper

From [README §6](README.md).

- Table 1 MNIST, GCN-3-TOGL-1: 78.0 vs. 84.8 (our GCN-4 is lower too: 72.1 vs. 76.2).
- Table 2 ENZYMES, GCN-4: 55.7 vs. 65.8. Fold variance is huge (sd up to 16 points).
- Table 2 GAT-4 on REDDIT-B and ENZYMES: much *higher* than the paper (74.6 vs. 44.2; 45.3 vs. 26.8), so the
  TOGL gain there is smaller than reported.
- Table 2 IMDB-B, GCN-4: 74.4 vs. 68.6. We use the *cleaned* IMDB-B (493 graphs, duplicates removed).
- Table 1 PATTERN, GAT: TOGL helps in our runs (69.8 vs. 63.0); the paper has the opposite.

### 4.4 Main deviations

Full list in [README §1–5](README.md).
- The environment is macOS under Rosetta with pinned old packages.
- W&B logging was removed; results go to JSON.
- Hidden size is 146 for every model; `num_workers = 0`.
- IMDB-B and REDDIT-B are the cleaned versions.
- NECKLACES was regenerated, so it is not the authors' exact file.
- The GatedGCN, WL and WL-OA rows of Table 2 were not re-run (the paper cites them).

---

## 5. Part B — What in the benchmark graphs predicts TOGL's gain? (2026-11-18)

**Why:** to find properties of a data set that tell you in advance whether TOGL is worth adding.

**What:** [graph_stats.py](graph_stats.py) computes, per data set:
- size, degree, cycle rank β₁ = m − n + c, girth, triangles, clustering, diameter;
- a "topology probe": does adding structural features to size features help a logistic regression?

These are compared with TOGL − GNN-4, paired fold by fold. Settings are in [README §7](README.md).

### 5.1 Findings

All exploratory, n = 6–8 data sets.
- **Headroom:** TOGL gains most where the base model is weak. Table 1 DD: GCN +7.5, GAT +12.3, but GIN +0.1 (GIN
  is already at 75 %). The same pattern holds for MNIST and PROTEINS. Much of "where TOGL helps" is "where the
  GNN is weak".
- Table 1: the gain is larger for bigger graphs (ρ = 0.83, p = 0.04) and smaller for forest-like graphs with long
  shortest cycles (girth ≥ 5: ρ = −0.85, p = 0.03). This is mostly MOLHIV, whose molecules are nearly trees.
- Table 2 (with features): no statistic predicts the gain (all p > 0.08). Node features already carry most of
  the signal, which the paper also notes (App. I).
- β₁ per node is almost a linear function of average degree, so the two are not independent evidence.

### 5.2 Limitations

- Too few data sets for real statistics.
- The data sets differ in many ways at once, which is why we moved to controlled synthetic data (Part C).

### 5.3 Oversquashing check on the benchmarks (2026-11-24)

[probe/oversquash_stats.py](probe/oversquash_stats.py) computes, per data set:
- the spectral gap of the normalised Laplacian (small gap = bottleneck);
- the minimum augmented Forman curvature, and the share of strongly negatively curved edges.

These were compared with the TOGL gain:
- Spectral gap vs. gain: ρ = −0.37 (Table 1), 0.00 (Table 2).
- Forman curvature: |ρ| ≈ 0.6, p = 0.11–0.21, confounded by degree.

**Inconclusive.**

---

## 6. Part C — Controlled probe experiments (2026-11-24/25)

**Why:** the paper claims TOGL helps "when connected components and cycles are relevant". To test what kinds of
data TOGL helps with, and when it doesn't, each synthetic data set changes *one* property and holds everything
else fixed: number of nodes, edges and degree.

### 6.1 The data sets

All generated by [probe/gen_data.py](probe/gen_data.py):
- 1000 graphs per data set, two balanced classes;
- 3-d random node features, as in the paper's synthetic data;
- random node order;
- every node has the same degree within a data set, so degree can't reveal the label.

| Data set | Class 0 | Class 1 | What differs | Question it asks |
|---|---|---|---|---|
| REG3-COMP | one random 3-regular graph (16–32 nodes) | two disjoint 3-regular graphs of half the size | β₀ = 1 vs 2 | Can TOGL count components on symmetric (regular) graphs? |
| CSL-SKIP | ring of 30–50 nodes + skip edges of length 3 | same with skip length 4 | only local cycles (2n four-cycles vs n four- and n five-cycles); same β₀, β₁ | Does TOGL help when the Betti numbers are identical? |
| TOPO-r (r = 4, 8, 16, 32) | one cycle of 2r nodes | two cycles of r nodes | β₀, β₁ = 1 vs 2, visible only beyond r hops | Does TOGL's advantage grow with distance? |
| METRIC-r (r = 8, 16, 32) | ring of 2r nodes, 2 marked nodes r hops apart | same, r/2 hops apart | only a distance; identical topology | Does TOGL help with long-range information that is *not* topological? |
| BOTTLENECK-c (c = 8, 16, 32) | two 3-regular clusters of c nodes, disconnected | same, joined by 2 bridge edges | β₀ = 2 vs 1 (see confound below) | Intended: oversquashing. Actually: connectivity |
| Rook 4×4 vs Shrikhande | — | — | only 4-cliques | Can TOGL see cliques? (analytic check, not trained) |

Pictures: [probe_examples.png](output/probe_examples.png); one card per data set in
[probe_datasets/](output/probe_datasets/).

### 6.2 Models and settings

Defined in [probe/experiments.py](probe/experiments.py).
- **Models:** GCN-4, GCN-3-TOGL-1, GCN-3-TOGL-1 *static*, GIN-4, GIN-3-TOGL-1.
  - The static variant has the same parameters as TOGL but no persistent homology (`fake=True`). It separates
    the effect of topology from the effect of extra parameters.
- **Settings:** the same as Table 1 (batch 32, LR 1e-3 → 1e-5, patience 10, hidden 146, 8 filtrations, dims 0
  and 1, TOGL at position 1), with three exceptions:
  - DeepSet embedding only;
  - 3 seeds;
  - at most 300 epochs, to bound run time.
- **Receptive field:** a 4-layer GNN sees 4 hops around each node. GNN-3-TOGL-1 has 3 message-passing layers, so
  it sees 3 hops, plus TOGL's global view of components and cycles.

### 6.3 Results

Test accuracy %, mean ± sd over 3 seeds, chance = 50. Source: [probe_results.md](output/probe_results.md).

| Data set | GCN-4 | GCN-3-TOGL-1 | static | GIN-4 | GIN-3-TOGL-1 | Δ GCN (TOGL−GNN) | Δ GCN (TOGL−static) | Δ GIN | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| REG3-COMP | 63.6±5.8 | 93.3±1.3 | 54.5±6.2 | 67.7±2.9 | 97.0±2.2 | +29.6 | +38.7 | +29.3 | ✓ helps |
| CSL-SKIP | 95.6±1.7 | 86.5±1.7 | 91.9±1.6 | 97.3±1.0 | 93.6±2.5 | −9.1 | −5.4 | −3.7 | ✗ hurts |
| TOPO-4 | 98.7±1.3 | 99.7±0.5 | 100.0±0.0 | 96.0±1.4 | 99.0±0.8 | +1.0 | −0.3 | +3.0 | ○ not needed |
| TOPO-8 | 51.9±1.3 | 97.3±2.4 | 56.6±2.2 | 54.2±6.6 | 98.0±1.6 | +45.5 | +40.7 | +43.8 | ✓ helps |
| TOPO-16 | 50.5±3.3 | 97.6±1.3 | 48.8±3.7 | 52.9±3.3 | 99.0±0.8 | +47.1 | +48.8 | +46.1 | ✓ helps |
| TOPO-32 | 52.9±2.1 | 99.0±0.8 | 56.2±4.5 | 57.9±2.1 | 99.0±0.8 | +46.1 | +42.8 | +41.1 | ✓ helps |
| METRIC-8 | 100.0±0.0 | 47.1±6.9 | 52.2±2.9 | 85.2±17.5 | 62.6±13.0 | −52.9 | −5.1 | −22.6 | ✗ hurts |
| METRIC-16 | 48.1±6.9 | 46.5±0.0 | 50.8±4.7 | 45.1±3.8 | 48.1±1.0 | −1.7 | −4.4 | +3.0 | ○ nobody |
| METRIC-32 | 48.5±6.6 | 46.1±7.0 | 46.8±2.1 | 54.2±3.1 | 54.2±4.5 | −2.4 | −0.7 | +0.0 | ○ nobody |
| BOTTLENECK-8 | 59.3±6.3 | 99.0±1.4 | 46.5±4.3 | 64.3±3.9 | 99.0±0.8 | +39.7 | +52.5 | +34.7 | ✓ helps* |
| BOTTLENECK-16 | 51.5±3.0 | 98.3±0.5 | 51.2±5.4 | 52.9±4.5 | 98.3±1.3 | +46.8 | +47.1 | +45.5 | ✓ helps* |
| BOTTLENECK-32 | 53.2±7.0 | 100.0±0.0 | 44.1±3.9 | 51.2±2.7 | 99.3±0.5 | +46.8 | +55.9 | +48.1 | ✓ helps* |

\* BOTTLENECK measures a component count, not oversquashing ([§7](#7-corrections-and-mistakes-caught)).

**Rook vs Shrikhande** (not trained): the dimension-0/1 persistence diagrams are identical under the degree
filtration. Under 2000 random filtrations, a Kolmogorov–Smirnov test finds no difference (p = 0.31 for dim 0,
0.94 for dim 1). The two graphs differ only in having 8 vs 0 four-cliques.

### 6.4 Findings and how to explain them

Figures: [probe_where_it_works.png](output/probe_where_it_works.png) and
[probe_where_it_fails.png](output/probe_where_it_fails.png).

1. **TOGL helps when the label is a component or cycle count, and the gain does not shrink with size.**
   - TOPO-8…32 and BOTTLENECK: TOGL 97–100 % with both backbones; GNNs 50–64 %.
   - The static model is at chance, so the gain comes from persistent homology, not from parameters.
   - *Explanation:* every node's neighbourhood looks the same in both classes. "One piece or two, one cycle or
     two" is a global property, and persistent homology counts it directly.
2. **GNNs fail to count components even when each component is small.**
   - BOTTLENECK-8: each cluster has diameter ≤ 3, yet GNN-4 reaches only 59–64 %. REG3-COMP gives 64–68 %.
   - So counting components is not just a matter of reach.
3. **TOGL is not needed when the structure is within reach.** TOPO-4: a 4-cycle closes within 4 hops, and all
   models reach 96–100 %.
4. **TOGL hurts when the label is a distance or local cycle structure, because it replaces a layer.**
   - METRIC-8: the marks are 4 vs 8 hops apart. GCN-4 (4 hops) gets 100 %; GCN-3-TOGL-1 (3 hops) gets 47 %.
     The static model is also at 52 %, so the cost is the lost layer, not topology.
   - CSL-SKIP: −9 (GCN), −4 (GIN). The Betti numbers are identical, so TOGL adds nothing and costs a layer.
5. **TOGL is not a general fix for long-range problems.** METRIC-16/32: every model is at chance. TOGL only
   extends reach for questions about components and cycles.
6. **TOGL is blind to cliques.** It stops at dimension 1, so it cannot separate Rook vs Shrikhande.

**Rule of thumb:** add TOGL if the label plausibly depends on *how many components or cycles* a graph has,
especially at scales larger than the GNN's reach. Skip it, or add it *alongside* a full GNN rather than in place
of a layer, when the signal is local or a distance.

### 6.5 Relation to the paper

Checked against the full text on 2026-11-25.

**Confirms:**
- Theorem 2 and the two-triangles-vs-hexagon example (Sec. 4.2): REG3-COMP and TOPO are scaled-up versions.
- Figure 1 on CYCLES: a GCN needs ≥ 4 layers; TOPO-4 matches.
- App. F: static ≪ TOGL on synthetic data.
- Sec. 4.2: higher expressivity "does not necessarily imply" better performance.

**Adds:**
1. The gain is flat in graph *size* at fixed depth. The paper varies depth at fixed size.
2. A mechanism for when TOGL hurts: replacing a layer costs one hop of reach. The paper's drops (GIN on PROTEINS,
   GAT on PATTERN, ENZYMES) are put down to the backbone or to overfitting. The paper never tests TOGL *added
   to* a full GNN.
3. CSL-SKIP: a case with the same Betti numbers where learned filtrations do *not* help. Compare NECKLACES, where
   they do.
4. An explicit boundary: METRIC shows TOGL does not help with non-topological long-range signals.
5. Rook vs Shrikhande: the paper's App. C uses *clique* (higher-dimensional) homology and never tests this pair.
   We show the dimension-0/1 version TOGL actually uses cannot separate it.

**Open:** oversquashing. The paper does not discuss it, and our test was confounded.

### 6.6 Limitations of the probes

- Synthetic and deliberately simple. TOPO and METRIC contain only two distinct graphs per data set; they differ
  only in node order and random features.
- In REG3-COMP, TOPO and BOTTLENECK, β₀ and β₁ always change together (β₁ = m − n + β₀). We cannot tell which
  dimension does the work. The paper's App. F has a "dim 0 only" ablation we could copy.
- METRIC depends on where TOGL sits (always position 1 here).
- 3 seeds, DeepSet embedding only, at most 300 epochs, TOGL always replaces layer 2.

---

## 7. Corrections and mistakes caught

| When | What was wrong | Effect | Fix |
|---|---|---|---|
| 2026-11-18 | The README said "1970 result files" | Count only | Corrected to 1086 runs |
| 11-24 (before any results) | BOTTLENECK generator: `nx.disjoint_union` renumbered nodes, so edits hit the wrong edges (degree-4 nodes, extra edges) | Would have leaked the label through degree | Explicit relabelling; checked strictly 3-regular with equal n and m |
| 11-24 | Data seed used Python's `hash()`, which changes between runs | Not reproducible | `zlib.crc32(name)` |
| 11-24 | 7 parallel jobs raced to build PyG's processed cache → "batch_size (32) vs (100)" errors | Corrupted runs | All probe results and caches deleted; caches now built serially by `gen_data.py` |
| 11-24/25 | Laptop on battery: CPU throttled (20–35 min per run) | Slow, not wrong | Paused at 24/180; resumed on mains power |
| 11-25 | Claimed the CSL-SKIP classes differ in girth (4 vs 5) | Wrong description; the conclusion stands | Both have girth 4; the difference is the number of 4- and 5-cycles (checked by enumeration) |
| 11-25 | BOTTLENECK framed as an oversquashing test | Over-claim | Class 0 is disconnected, so it is a β₀ task. Relabelled everywhere |
| 11-25 | Said Appendix C argues Rook/Shrikhande theoretically, and that the static ablation was new | Over-claim | Corrected after reading the paper (§6.5) |
| 11-25 | Said BOTTLENECK-8 and REG3-COMP "fit inside 4 hops" | Wrong | Measured diameters: component 3–8 (REG3-COMP); cluster ≤ 3, joined 5–6 (BOTTLENECK-8). Finding reworded (§6.4 point 2) |

---

## 8. Not tried yet / proposed next steps

| Idea | Why | Cost |
|---|---|---|
| **GNN-4 + TOGL** (TOGL added as an extra layer, not replacing one) | Tests whether the METRIC-8 and CSL-SKIP losses disappear (finding 4) | ~45 runs, ~1 h on mains power |
| **Connected bottleneck**: both classes joined through the same 2-edge cut, label = marks on opposite sides | A real oversquashing test (prediction: TOGL does not help) | ~45 runs, ~1 h |
| **dim-0-only TOGL** on TOPO / BOTTLENECK | Separates components from cycles | ~30 runs |
| Coordinate-function embedding, more seeds, other TOGL positions | Robustness of the probe results | larger |

---

## 9. Reproducing everything

First set up a TOGL checkout with this folder linked in as `repro/` ([README.md](README.md), "Using this
folder from the GTML repository"). Then, from the TOGL checkout:

```bash
PY=~/mamba/envs/togl/bin/python          # Python 3.8 x86_64 env; setup in README "Local environment"
# Part A
$PY repro/experiments.py run --where local --jobs 7 && $PY repro/fig1_baselines.py && $PY repro/aggregate.py
# Part B
$PY repro/graph_stats.py && $PY repro/probe/oversquash_stats.py
# Part C (plug in to mains power: on battery runs are 5-10x slower)
$PY repro/probe/gen_data.py
$PY repro/probe/experiments.py run --jobs 7      # resumable
$PY repro/probe/aggregate.py
$PY repro/probe/draw_examples.py && $PY repro/probe/draw_verdicts.py
$PY repro/probe/draw_datasets.py && $PY repro/probe/draw_dataset_cards.py
```

---

## 10. Glossary

- **β₀, β₁ (Betti numbers):** the number of connected components and of independent cycles; β₁ = m − n + β₀.
  These are what TOGL's dimension-0 and dimension-1 persistent homology track.
- **Filtration:** a way of building a graph up node by node in order of a score. TOGL learns 8 such scores and
  records when components and cycles appear and merge.
- **WL[1]:** the Weisfeiler–Lehman test. Standard message-passing GNNs are at most as powerful as WL[1]; TOGL is
  provably more powerful.
- **Receptive field / reach:** a GNN with k message-passing layers only sees k hops around each node.
- **Static variant:** TOGL with the same parameters but no persistent homology. If it does as well as TOGL, the
  gain was not topological.
- **Oversquashing:** information from many distant nodes squeezed through a narrow part of the graph, such as a
  bridge. It is not the same as under-reaching (simply too few layers).
- **GNN-3-TOGL-1:** a 4-layer GNN whose 2nd layer is replaced by TOGL.
