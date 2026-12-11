# How bottleneck width affects GCN and TOGL

**Research question.** When a bottleneck makes it harder for information from the source nodes to reach the target, does adding TOGL help the network predict the bit associated with the requested key more accurately?

All three models retrieve the requested bit less accurately when the number of edges across the cut drops from 16 to one, even though the source–target distance stays fixed. With one edge, accuracy is close to chance (50%) for all three models. This pattern is consistent with oversquashing. The TOGL variant tested here shows no accuracy advantage under the narrowest cut.

## Test results

On these synthetic graphs, a target node receives a query key and must retrieve the bit held by the matching source among 16 sources. Each graph family uses the same queries and bit values across all three cut widths. Every source is three hops from the target. The table reports mean test accuracy across three training seeds on a single data split with 32 test families. [Run configuration](config.json)

| Model | 16 cut edges | 4 cut edges | 1 cut edge | Mean CPU training time, including warm-up |
|---|---:|---:|---:|---:|
| GCN-3 | 58.9% | 57.3% | 51.0% | 5.1 s |
| GCN-4 | 62.0% | 57.8% | 50.0% | 6.1 s |
| GCN-3-TOGL-1 | 55.7% | 54.4% | 50.3% | 48.4 s |

## What does the bottleneck reveal?

Flipping every source bit while keeping the graph and query fixed reverses the correct answer. GCN-4 changes its prediction on **65.6%** of these test pairs with 16 cut edges and on just **5.2%** with one edge. Flipping only the requested bit on validation graphs gives a similar result. The median absolute change in GCN-4’s output logit falls from **0.046** to **0.0021**. The target prediction thus becomes less sensitive to a bit that remains within reach. This single-bit probe covers only three validation graphs per cut width. Narrowing the cut also changes node degrees, cycles, and GCN normalization, which limits how confidently we can attribute the decline to oversquashing alone. [Paired test predictions](predictions.csv) · [Sensitivity measurements](sensitivity.csv)

## What does TOGL contribute?

With one cut edge, TOGL changes its prediction on **19.3%** of the test pairs, compared with **5.2%** for each GCN. Its accuracy still sits at **50.3%**. The extra sensitivity to source values does not translate into better retrieval of the requested bit. TOGL’s smaller accuracy drop from 16 edges to one mainly reflects its lower accuracy at 16 edges. Training takes **9.5 times as long** as for GCN-3. [Accuracy and training times](summary.csv)

These findings apply to a local, residual **H₀** persistence block on a target-node prediction task. Their relevance to H₁ variants or to graph classification on IMDB-BINARY and REDDIT-BINARY remains open. The most informative next check with the existing checkpoints would be to compare the effect of flipping the requested bit with that of flipping a different source bit, using the same families at all three cut widths. This would test whether TOGL’s extra sensitivity is specific to the queried key.
