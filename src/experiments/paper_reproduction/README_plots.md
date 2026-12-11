# Plot the reproduction results

Run `make paper-figures` from the GTML root. Open `plots/index.html` in the results directory printed by the command to browse the figures locally.

## Files in `plots/`

| File | Contents |
|---|---|
| `index.html` | Offline figure gallery |
| `fig1_*_depth.png` | Scores against the configuration depth parameter `k`, with PH and WL baselines from `fig1_baselines.json` |
| `table*_comparison.png` | Test score, test loss, training time and epoch count by model. Points show individual runs alongside the mean and standard deviation. |
| `*_learning_loss.png` | Training and validation loss for configurations with a `metrics.csv` history. Each panel gives the number of available histories. |
| `runs.csv` | Per-run measurements, including final-epoch metrics |
| `summary.csv` | Means, standard deviations and counts by section, dataset, model and variant |
| `history_coverage.csv` | Availability and source of each run’s history |

## Select figures

From the directory containing `plot_results.py`, set `RAW` to the path of a run’s `raw/` directory. Use a separate output directory for each selection. Each invocation updates the gallery and CSVs for its selection and leaves earlier images on disk.

```bash
# Export one dataset in PNG and PDF.
python3 plot_results.py --root "$RAW" --section table1 --dataset MOLHIV --formats png pdf --output molhiv_plots

# Plot accuracy curves for two datasets.
python3 plot_results.py --root "$RAW" --section table2 --dataset MNIST CIFAR10 --curve-metric acc --output accuracy_plots

# Show final results only.
python3 plot_results.py --root "$RAW" --no-learning-curves --output plots_summary

# Select ROC-AUC where available.
python3 plot_results.py --root "$RAW" --section table1 --dataset DD --metric test_rocauc --output rocauc_plots
```

Run `python3 plot_results.py --help` for all options.

## Read the figures

The plots use the JSON `test` block for test scores. The `last_epoch_test` block is recorded separately. The default metric is ROC-AUC for MOLHIV and accuracy elsewhere. Figures display scores as percentages. CSV files retain scores on the 0–1 scale and durations in seconds.

Each seed or fold carries equal weight. Error bars show one sample standard deviation (`ddof=1`). A single run has no estimate of dispersion, so its CSV cell is empty and its point has no error bar. PH and WL baseline statistics are shown as supplied because their calculation convention is undocumented.

Tables 1 and 2 are summarized separately because their settings can differ. Checkpoints and W&B copies are excluded from the run count. Each run contributes at most one value per metric per epoch. Missing histories are left missing, and early stopping reduces the number of contributing runs at later epochs. When a run has multiple `version_*` directories, the script selects the highest version number and prints a warning.
