## Structural statistics (medians over graphs; is_forest/frac_girth_ge5 = fraction of graphs)

| dataset | graphs_used | nodes | avg_degree | cycle_rank | cycle_rank_per_node | is_forest | girth | frac_girth_ge5 | triangles_per_node | nontriangle_cycle_share | frac_in_2core | clustering | diameter_lcc | probe_size_acc | probe_topo_acc | probe_topo_gain | label_homophily |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DD | 1178 | 241 | 4.86 | 358 | 1.44 | 0 | 3 | 0 | 1.61 | 0 | 0.996 | 0.478 | 19 | 0.761 | 0.76 | -0.00171 | nan |
| ENZYMES | 600 | 32 | 3.87 | 29 | 0.973 | 0.005 | 3 | 0 | 0.927 | 0.0294 | 1 | 0.492 | 11 | 0.227 | 0.267 | 0.04 | nan |
| PROTEINS_full | 1113 | 26 | 3.68 | 23 | 0.909 | 0.000898 | 3 | 0.000898 | 0.938 | 0 | 1 | 0.578 | 10 | 0.731 | 0.756 | 0.0242 | nan |
| IMDB-BINARY | 493 | 21 | 7 | 55 | 2.54 | 0 | 3 | 0 | 6.09 | 0 | 1 | 0.934 | 2 | 0.688 | 0.663 | -0.0243 | nan |
| REDDIT-BINARY | 1998 | 305 | 2.29 | 45 | 0.155 | 0.0325 | 3 | 0.00901 | 0.0443 | 0.705 | 0.259 | 0.033 | 10 | 0.754 | 0.815 | 0.0611 | nan |
| MNIST | 3000 | 72 | 9.7 | 280 | 3.86 | 0 | 3 | 0 | 7.96 | 0 | 1 | 0.57 | 6 | 0.152 | 0.175 | 0.023 | nan |
| CIFAR10 | 3000 | 118 | 9.6 | 450 | 3.81 | 0 | 3 | 0 | 7.53 | 0 | 1 | 0.548 | 8 | 0.14 | 0.149 | 0.00867 | nan |
| MOLHIV | 3000 | 23 | 2.15 | 3 | 0.125 | 0.0393 | 5 | 0.915 | 0 | 1 | 0.714 | 0 | 11 | 0.964 | 0.964 | 0 | nan |
| Cycles | 1000 | 15 | 2 | 3 | 0.273 | 0 | 3 | 0.499 | 0.182 | 0.333 | 1 | 0.545 | 2 | 0.471 | 1 | 0.529 | nan |
| Necklaces | 1000 | 14 | 2.14 | 2 | 0.143 | 0 | 5 | 0.515 | 0 | 1 | 0.571 | 0 | 9 | 0.53 | 1 | 0.47 | nan |
| PATTERN | 3000 | 119 | 49.5 | 2.83e+03 | 23.8 | 0 | 3 | 0 | 174 | 0 | 1 | 0.428 | 2 | nan | nan | nan | 0.667 |
| CLUSTER | 3000 | 118 | 35.9 | 2e+03 | 17 | 0 | 3 | 0 | 67.7 | 0 | 1 | 0.315 | 2 | nan | nan | nan | 0.339 |

## TOGL − GNN-4, paired by fold/seed (pp; MOLHIV ROC-AUC)

| table | dataset | backbone | n_paired | base | togl | gain | gain_sd | effect_size | togl_wins |
|---|---|---|---|---|---|---|---|---|---|
| table1 | DD | GCN | 10 | 67.74 | 75.21 | 7.47 | 3.28 | 2.65 | 10 |
| table1 | DD | GIN | 10 | 75.38 | 75.46 | 0.08 | 1.52 | 0.03 | 6 |
| table1 | DD | GAT | 10 | 63.77 | 76.06 | 12.30 | 6.01 | 2.90 | 10 |
| table1 | ENZYMES | GCN | 10 | 24.17 | 28.17 | 4.00 | 4.02 | 0.88 | 7 |
| table1 | ENZYMES | GIN | 10 | 21.17 | 23.67 | 2.50 | 13.39 | 0.32 | 4 |
| table1 | ENZYMES | GAT | 10 | 18.67 | 23.33 | 4.67 | 6.32 | 0.96 | 7 |
| table1 | MNIST | GCN | 4 | 72.06 | 78.05 | 5.99 | 0.69 | 13.68 | 4 |
| table1 | MNIST | GIN | 4 | 83.04 | 85.51 | 2.48 | 1.11 | 4.23 | 4 |
| table1 | MNIST | GAT | 4 | 69.63 | 74.64 | 5.01 | 5.50 | 1.55 | 4 |
| table1 | MOLHIV | GCN | 4 | 63.90 | 67.99 | 4.08 | 0.94 | 3.14 | 4 |
| table1 | MOLHIV | GIN | 4 | 66.67 | 64.32 | -2.36 | 4.95 | -0.73 | 1 |
| table1 | MOLHIV | GAT | 4 | 58.04 | 64.15 | 6.11 | 7.98 | 0.91 | 3 |
| table1 | PATTERN | GCN | 4 | 85.60 | 86.64 | 1.03 | 0.05 | 27.03 | 4 |
| table1 | PATTERN | GIN | 4 | 84.79 | 86.72 | 1.92 | 0.02 | 112.35 | 4 |
| table1 | PATTERN | GAT | 4 | 63.04 | 69.84 | 6.80 | 11.10 | 1.19 | 3 |
| table1 | PROTEINS_full | GCN | 10 | 69.18 | 73.94 | 4.76 | 4.84 | 1.43 | 8 |
| table1 | PROTEINS_full | GIN | 10 | 72.86 | 72.95 | 0.09 | 3.90 | 0.02 | 7 |
| table1 | PROTEINS_full | GAT | 10 | 68.83 | 72.41 | 3.58 | 5.65 | 0.65 | 7 |
| table2 | CIFAR10 | GCN | 4 | 53.82 | 62.03 | 8.21 | 0.65 | 13.14 | 4 |
| table2 | CIFAR10 | GIN | 4 | 56.10 | 61.61 | 5.50 | 2.54 | 3.52 | 4 |
| table2 | CIFAR10 | GAT | 4 | 58.21 | 60.24 | 2.03 | 1.67 | 2.18 | 3 |
| table2 | CLUSTER | GCN | 4 | 59.98 | 60.86 | 0.88 | 1.96 | 0.65 | 3 |
| table2 | CLUSTER | GIN | 4 | 58.74 | 61.05 | 2.31 | 0.07 | 42.86 | 4 |
| table2 | CLUSTER | GAT | 4 | 58.22 | 60.85 | 2.63 | 0.10 | 36.75 | 4 |
| table2 | DD | GCN | 10 | 72.75 | 73.77 | 1.02 | 4.51 | 0.26 | 5 |
| table2 | DD | GIN | 10 | 72.66 | 74.02 | 1.36 | 7.66 | 0.29 | 5 |
| table2 | DD | GAT | 10 | 72.50 | 74.62 | 2.12 | 3.49 | 0.56 | 7 |
| table2 | ENZYMES | GCN | 10 | 55.67 | 51.00 | -4.67 | 16.16 | -0.42 | 4 |
| table2 | ENZYMES | GIN | 10 | 44.00 | 52.33 | 8.33 | 13.74 | 0.77 | 6 |
| table2 | ENZYMES | GAT | 10 | 45.33 | 47.83 | 2.50 | 7.75 | 0.25 | 6 |
| table2 | IMDB-BINARY | GCN | 5 | 74.44 | 74.25 | -0.19 | 3.24 | -0.04 | 2 |
| table2 | IMDB-BINARY | GIN | 5 | 73.03 | 71.60 | -1.42 | 6.73 | -0.37 | 2 |
| table2 | IMDB-BINARY | GAT | 5 | 71.19 | 70.98 | -0.21 | 2.63 | -0.04 | 2 |
| table2 | MNIST | GCN | 4 | 89.52 | 95.69 | 6.17 | 0.29 | 21.34 | 4 |
| table2 | MNIST | GIN | 4 | 96.15 | 96.47 | 0.32 | 0.35 | 1.61 | 3 |
| table2 | MNIST | GAT | 4 | 94.47 | 95.91 | 1.44 | 0.73 | 3.33 | 4 |
| table2 | PROTEINS_full | GCN | 10 | 75.46 | 76.54 | 1.08 | 1.46 | 0.32 | 7 |
| table2 | PROTEINS_full | GIN | 10 | 72.77 | 73.94 | 1.16 | 2.80 | 0.34 | 6 |
| table2 | PROTEINS_full | GAT | 10 | 75.92 | 74.83 | -1.09 | 3.05 | -0.33 | 3 |
| table2 | REDDIT-BINARY | GCN | 5 | 93.34 | 91.74 | -1.60 | 1.33 | -1.49 | 1 |
| table2 | REDDIT-BINARY | GIN | 5 | 90.29 | 92.04 | 1.75 | 1.02 | 1.13 | 4 |
| table2 | REDDIT-BINARY | GAT | 5 | 74.62 | 83.33 | 8.71 | 12.86 | 1.03 | 3 |

## Spearman ρ of mean gain (over backbones) vs. statistic — exploratory, n = 6 / 8 data sets

| table | statistic | n_datasets | spearman_gain | p | spearman_effect_size |
|---|---|---|---|---|---|
| table1 | frac_girth_ge5 | 6 | -0.845 | 0.034 | -0.541 |
| table1 | is_forest | 6 | -0.698 | 0.123 | -0.698 |
| table1 | girth | 6 | -0.655 | 0.158 | -0.131 |
| table1 | nontriangle_cycle_share | 6 | -0.507 | 0.305 | -0.372 |
| table1 | density | 6 | -0.314 | 0.544 | 0.200 |
| table1 | probe_topo_gain | 5 | -0.300 | 0.624 | -0.600 |
| table1 | degree_cv | 6 | -0.257 | 0.623 | -0.429 |
| table1 | frac_in_2core | 6 | 0.169 | 0.749 | 0.034 |
| table1 | diameter_lcc | 6 | 0.232 | 0.658 | -0.464 |
| table1 | clustering | 6 | 0.257 | 0.623 | -0.429 |
| table1 | triangles_per_node | 6 | 0.486 | 0.329 | 0.771 |
| table1 | avg_degree | 6 | 0.600 | 0.208 | 0.829 |
| table1 | cycle_rank_per_node | 6 | 0.600 | 0.208 | 0.829 |
| table1 | cycle_rank | 6 | 0.657 | 0.156 | 0.771 |
| table1 | nodes | 6 | 0.829 | 0.042 | 0.657 |
| table2 | density | 8 | -0.643 | 0.086 | -0.167 |
| table2 | clustering | 8 | -0.476 | 0.233 | -0.500 |
| table2 | degree_cv | 8 | -0.381 | 0.352 | -0.619 |
| table2 | frac_in_2core | 8 | -0.187 | 0.657 | 0.016 |
| table2 | triangles_per_node | 8 | 0.000 | 1.000 | 0.667 |
| table2 | avg_degree | 8 | 0.071 | 0.867 | 0.690 |
| table2 | cycle_rank_per_node | 8 | 0.071 | 0.867 | 0.690 |
| table2 | frac_girth_ge5 | 8 | 0.078 | 0.854 | -0.343 |
| table2 | diameter_lcc | 8 | 0.096 | 0.820 | -0.229 |
| table2 | is_forest | 8 | 0.191 | 0.651 | -0.436 |
| table2 | cycle_rank | 8 | 0.262 | 0.531 | 0.786 |
| table2 | nontriangle_cycle_share | 8 | 0.405 | 0.319 | -0.234 |
| table2 | probe_topo_gain | 7 | 0.429 | 0.337 | 0.036 |
| table2 | nodes | 8 | 0.599 | 0.117 | 0.575 |
| table2 | girth | 8 | nan | nan | nan |
