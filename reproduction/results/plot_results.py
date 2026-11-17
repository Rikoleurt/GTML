#!/usr/bin/env python3
"""Visualiser les résultats JSON et les historiques Lightning de ce dossier.

Exemples :
    python plot_results.py
    python plot_results.py --section table1 --dataset MOLHIV --formats png pdf
    python plot_results.py --section fig1 --curve-metric acc
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
import tempfile
from collections import defaultdict

# Fonctionne aussi sans écran et lorsque le dossier utilisateur est en lecture seule.
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "results-matplotlib"))
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
except ImportError:
    raise SystemExit("Matplotlib manque. Installez-le avec : python -m pip install -r requirements-plots.txt")

COLORS = {"base": "#64748b", "coord": "#007f99", "deepset": "#d96932"}
LABELS = {"base": "Base", "coord": "TOGL · coord", "deepset": "TOGL · deepset"}
SECTIONS = ("fig1", "table1", "table2")
WARNINGS = []


def warn(message):
    WARNINGS.append(message)
    print(f"Attention : {message}", file=sys.stderr)


def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (ValueError, TypeError):
        return None


def stats(values):
    """Moyenne et écart-type d'échantillon ; dispersion inconnue si n < 2."""
    values = [v for v in values if v is not None]
    if not values:
        return None, None, 0
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else None, len(values)


def model_order(key):
    model, variant = key
    family = model.split("-")[0]
    depth = re.search(r"-k(\d+)$", model)
    return family, int(depth[1]) if depth else 0, {"base": 0, "coord": 1, "deepset": 2}.get(variant, 3), model


def metric_for(dataset, requested):
    return ("test_rocauc" if dataset == "MOLHIV" else "test_acc") if requested == "auto" else requested


def load_results(root, sections, datasets):
    rows = []
    for section in sections:
        # Seulement les résultats canoniques : les copies W&B ne sont pas des runs supplémentaires.
        for path in sorted((root / section).glob("*/*/*/*.json")):
            if not re.fullmatch(r"(?:seed|fold)\d+", path.stem):
                continue
            _, dataset, model, variant, _ = path.relative_to(root).parts
            if datasets and dataset not in datasets:
                continue
            try:
                data = json.loads(path.read_text())
                row = dict(section=section, dataset=dataset, model=model, variant=variant,
                           run=path.stem, source=str(path.relative_to(root)))
                for key in ("n_params", "epochs", "seconds"):
                    row[key] = number(data.get(key))
                for block in ("test", "val", "last_epoch_test"):
                    for key, value in data.get(block, {}).items():
                        row[f"last_{key}" if block == "last_epoch_test" else key] = number(value)
                if not any(row.get(key) is not None for key in ("test_acc", "test_rocauc", "test_loss")):
                    raise ValueError("aucune métrique de test valide")
                rows.append(row)
            except (OSError, ValueError, TypeError, AttributeError) as exc:
                warn(f"{path}: {exc}")
    return rows


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_figure(fig, output, stem, formats, gallery, caption):
    paths = []
    for extension in formats:
        path = output / f"{stem}.{extension}"
        fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
        paths.append(path.name)
    plt.close(fig)
    gallery.append((caption, paths))


def comparison_plot(section, dataset, groups, metric, output, formats, gallery):
    keys = sorted(groups, key=model_order)
    fig, axes = plt.subplots(1, 4, figsize=(18, max(5, len(keys) * .48 + 1.8)), sharey=True)
    specs = [(metric, "ROC-AUC (%) ↑" if metric == "test_rocauc" else "Accuracy (%) ↑", 100),
             ("test_loss", "Loss de test ↓", 1), ("seconds", "Durée d’entraînement (min)", 1 / 60),
             ("epochs", "Époques", 1)]
    for ax, (field, title, scale) in zip(axes, specs):
        for y, key in enumerate(keys):
            values = [r.get(field) for r in groups[key] if r.get(field) is not None]
            mean, std, n = stats(values)
            if not n:
                ax.text(.5, y, "absent", transform=ax.get_yaxis_transform(), ha="center", color="gray")
                continue
            color = COLORS.get(key[1], "#64748b")
            jitter = [0] if n == 1 else [(.28 * i / (n - 1) - .14) for i in range(n)]
            ax.scatter([v * scale for v in values], [y + j for j in jitter], s=14, alpha=.35, color=color)
            ax.errorbar(mean * scale, y, xerr=std * scale if std is not None else None,
                        fmt="o", color=color, capsize=3, markersize=5)
        ax.set_title(title, fontsize=11)
        ax.grid(axis="x", alpha=.2)
        if field in ("test_acc", "test_rocauc"):
            ax.set_xlim(0, 103)
        else:
            ax.set_xlim(left=0)
    axes[0].set_yticks(range(len(keys)), [f"{m} / {v}  (n={len(groups[m, v])})" for m, v in keys])
    axes[0].invert_yaxis()
    fig.suptitle(f"{section} · {dataset}", fontsize=17)
    fig.text(.5, .015, "Points pâles : runs individuels · point central : moyenne · barres : ±1 écart-type (ddof=1)",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, .95))
    save_figure(fig, output, f"{section}_{dataset}_comparison", formats, gallery,
                f"{section} · {dataset} — comparaison des modèles")


def depth_plot(dataset, groups, metric, baselines, output, formats, gallery):
    fig, ax = plt.subplots(figsize=(10, 6))
    for variant in ("base", "coord", "deepset"):
        points = []
        for (model, current), rows in groups.items():
            match = re.search(r"-k(\d+)$", model)
            if current == variant and match:
                mean, std, n = stats([r.get(metric) for r in rows])
                if n:
                    points.append((int(match[1]), mean * 100, (std or 0) * 100))
        points.sort()
        if points:
            x, y, error = zip(*points)
            ax.errorbar(x, y, yerr=error, label=LABELS[variant], color=COLORS[variant], marker="o", capsize=3)
    # Les références fournies sont des accuracies, pas des ROC-AUC.
    if metric == "test_acc":
        wl = []
        for k in range(1, 9):
            entry = baselines.get(f"{dataset}/WL-h{k}", {})
            mean, std = number(entry.get("mean")), number(entry.get("std"))
            if mean is not None:
                wl.append((k, mean * 100, (std or 0) * 100))
        if wl:
            x, y, error = zip(*wl)
            ax.errorbar(x, y, yerr=error, label="WL (h = k)", color="#8659a6", linestyle="--", marker="s", capsize=3)
        ph = baselines.get(f"{dataset}/PH", {})
        if number(ph.get("mean")) is not None:
            mean, std = ph["mean"] * 100, (number(ph.get("std")) or 0) * 100
            ax.axhline(mean, label="PH", color="#41945b", linestyle=":")
            ax.axhspan(mean - std, mean + std, color="#41945b", alpha=.12)
    ax.set(xlabel="k (nom de la configuration) / h pour WL", ylabel="ROC-AUC (%)" if metric == "test_rocauc" else "Accuracy (%)",
           title=f"fig1 · {dataset}", ylim=(0, 103), xticks=range(1, 9))
    ax.grid(alpha=.2)
    ax.legend(loc="best")
    fig.text(.5, .015, "Moyenne ±1 écart-type des runs · PH/WL : statistiques fournies dans fig1_baselines.json", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, 1))
    save_figure(fig, output, f"fig1_{dataset}_depth", formats, gallery, f"fig1 · {dataset} — évolution selon k")


def read_history(path, metric):
    # Chaque métrique est journalisée sur des lignes distinctes : ne pas dropper les lignes incomplètes.
    series = {"train": {}, "val": {}}
    fields = {"train": f"train_{metric}_epoch", "val": f"val_{metric}"}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            epoch = number(row.get("epoch"))
            if epoch is None:
                continue
            for split, field in fields.items():
                value = number(row.get(field))
                if value is not None:
                    # Une seule observation par run/époque ; la dernière prévaut en cas de doublon.
                    series[split][int(epoch)] = value
    return series


def learning_plot(root, section, dataset, groups, metric, output, formats, gallery, coverage):
    keys = sorted(groups, key=model_order)
    histories = {}
    for key in keys:
        available = []
        for row in groups[key]:
            result = root / row["source"]
            paths = sorted((result.parent / f"{row['run']}_run").glob("version_*/metrics.csv"),
                           key=lambda p: int(p.parent.name.split("_")[-1]) if p.parent.name.split("_")[-1].isdigit() else -1)
            history = None
            if paths:
                if len(paths) > 1:
                    warn(f"{row['source']}: plusieurs versions CSV ; utilisation de {paths[-1].parent.name}")
                try:
                    history = read_history(paths[-1], metric)
                except (OSError, csv.Error) as exc:
                    warn(f"{paths[-1]}: {exc}")
            usable = bool(history and any(history.values()))
            coverage.append(dict(section=section, dataset=dataset, model=key[0], variant=key[1], run=row["run"],
                                 history_available=usable, history_source=str(paths[-1].relative_to(root)) if paths else ""))
            if usable:
                available.append(history)
        histories[key] = available
    if not any(histories.values()):
        return
    columns = 3
    rows_count = math.ceil(len(keys) / columns)
    fig, axes = plt.subplots(rows_count, columns, figsize=(15, 3.1 * rows_count + 1), squeeze=False)
    for ax, key in zip(axes.flat, keys):
        available = histories[key]
        for split, color in (("train", "#007f99"), ("val", "#d96932")):
            by_epoch = defaultdict(list)
            for history in available:
                for epoch, value in history[split].items():
                    by_epoch[epoch].append(value * (100 if metric == "acc" else 1))
            x = sorted(by_epoch)
            if not x:
                continue
            means = [statistics.mean(by_epoch[e]) for e in x]
            stds = [statistics.stdev(by_epoch[e]) if len(by_epoch[e]) > 1 else 0 for e in x]
            ax.plot(x, means, color=color, lw=1.4)
            ax.fill_between(x, [m - s for m, s in zip(means, stds)], [m + s for m, s in zip(means, stds)], color=color, alpha=.14)
        ax.set_title(f"{key[0]} / {key[1]}\nHistoriques : {len(available)}/{len(groups[key])}", fontsize=10)
        ax.set_xlabel("Époque (index du journal)", fontsize=9)
        ax.set_ylabel("Loss" if metric == "loss" else "Accuracy (%)", fontsize=9)
        ax.grid(alpha=.18)
        if metric == "acc":
            ax.set_ylim(0, 103)
        if not available:
            ax.text(.5, .5, "Historique CSV absent", transform=ax.transAxes, ha="center", color="gray")
    for ax in list(axes.flat)[len(keys):]:
        ax.set_visible(False)
    fig.suptitle(f"{section} · {dataset} — apprentissage", fontsize=16, y=.995)
    fig.legend(handles=[Line2D([0], [0], color="#007f99", label="Train"), Line2D([0], [0], color="#d96932", label="Validation")],
               loc="upper center", bbox_to_anchor=(.5, .965), ncol=2, frameon=False)
    fig.text(.5, .012, "Moyenne ±1 écart-type des runs présents à chaque époque ; effectif variable après arrêt anticipé. Aucune extrapolation.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .035, 1, .94))
    save_figure(fig, output, f"{section}_{dataset}_learning_{metric}", formats, gallery,
                f"{section} · {dataset} — courbes de {metric}")


def write_gallery(output, gallery, count):
    escape = html.escape
    blocks = []
    for caption, paths in gallery:
        preview = next((p for p in paths if p.endswith((".png", ".svg"))), None)
        links = " · ".join(f'<a href="{escape(p)}">{escape(Path(p).suffix[1:].upper())}</a>' for p in paths)
        picture = f'<a href="{escape(preview)}"><img loading="lazy" src="{escape(preview)}" alt="{escape(caption)}"></a>' if preview else ""
        blocks.append(f"<article><h2>{escape(caption)}</h2><p>{links}</p>{picture}</article>")
    warnings = "".join(f"<li>{escape(w)}</li>" for w in WARNINGS)
    output.joinpath("index.html").write_text(f"""<!doctype html>
<html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Visualisation des résultats</title><style>
body{{font:16px system-ui,sans-serif;max-width:1400px;margin:40px auto;padding:0 24px;background:#f4f6f8;color:#172b40}}
article{{background:white;padding:24px;margin:24px 0;border-radius:12px}}img{{width:100%;height:auto}}a{{color:#007f99}}h2{{font-size:21px}}
</style><h1>Visualisation des résultats</h1><p>{count} runs · {len(gallery)} figures</p>
<p>Moyennes et écarts-types entre seeds ou folds (ddof=1), sans mélange entre sections.
Les barres ne sont pas des intervalles de confiance. Les points pâles représentent les runs individuels.</p>
<p><a href="runs.csv">Données par run</a> · <a href="summary.csv">Statistiques agrégées</a></p>
{''.join(blocks)}<ul>{warnings}</ul></html>""", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent, help="Dossier contenant fig1, table1, table2")
    parser.add_argument("--output", type=Path, help="Dossier de sortie (par défaut : ROOT/plots)")
    parser.add_argument("--section", nargs="+", choices=SECTIONS, default=list(SECTIONS))
    parser.add_argument("--dataset", nargs="+", help="Noms exacts, ex. MNIST MOLHIV")
    parser.add_argument("--metric", choices=("auto", "test_acc", "test_rocauc"), default="auto",
                        help="auto : ROC-AUC pour MOLHIV, accuracy ailleurs")
    parser.add_argument("--formats", nargs="+", choices=("png", "pdf", "svg"), default=["png"])
    parser.add_argument("--no-learning-curves", action="store_true")
    parser.add_argument("--curve-metric", choices=("loss", "acc"), default="loss")
    args = parser.parse_args()
    root = args.root.resolve()
    output = (args.output or root / "plots").resolve()
    rows = load_results(root, args.section, args.dataset)
    if not rows:
        parser.error("Aucun résultat trouvé pour les sections/datasets demandés.")
    if args.dataset:
        missing = set(args.dataset) - {r["dataset"] for r in rows}
        if missing:
            parser.error(f"Datasets absents des sections sélectionnées : {', '.join(sorted(missing))}")
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    write_csv(output / "runs.csv", rows)
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[row["section"], row["dataset"]][row["model"], row["variant"]].append(row)
    summaries, gallery, coverage = [], [], []
    baseline_path = root / "fig1_baselines.json"
    baselines = {}
    if "fig1" in args.section:
        if baseline_path.exists():
            try:
                baselines = json.loads(baseline_path.read_text())
                if not isinstance(baselines, dict):
                    raise ValueError("objet JSON attendu")
            except (OSError, ValueError) as exc:
                warn(f"Références PH/WL ignorées : {exc}")
                baselines = {}
        else:
            warn("fig1_baselines.json absent : références PH/WL non tracées")
    for (section, dataset), groups in sorted(grouped.items()):
        metric = metric_for(dataset, args.metric)
        for (model, variant), runs in sorted(groups.items()):
            summary = dict(section=section, dataset=dataset, model=model, variant=variant, n_runs=len(runs), selected_metric=metric)
            fields = sorted({k for r in runs for k, v in r.items() if isinstance(v, (int, float))})
            for field in fields:
                mean, std, n = stats([r.get(field) for r in runs])
                summary.update({f"{field}_mean": mean, f"{field}_std": std, f"{field}_n": n})
            summaries.append(summary)
        missing_count = sum(r.get(metric) is None for runs in groups.values() for r in runs)
        if missing_count:
            warn(f"{section}/{dataset}: {metric} absent pour {missing_count} runs ; aucun remplacement par une autre métrique")
        if section == "fig1":
            depth_plot(dataset, groups, metric, baselines, output, args.formats, gallery)
        else:
            comparison_plot(section, dataset, groups, metric, output, args.formats, gallery)
        if not args.no_learning_curves:
            learning_plot(root, section, dataset, groups, args.curve_metric, output, args.formats, gallery, coverage)
        print(f"{section}/{dataset} : {sum(map(len, groups.values()))} runs traités", flush=True)
    write_csv(output / "summary.csv", summaries)
    write_csv(output / "history_coverage.csv", coverage)
    write_gallery(output, gallery, len(rows))
    print(f"\n{len(rows)} runs, {len(gallery)} figures. Ouvrir : {output / 'index.html'}")
    if coverage:
        print(f"Historiques CSV exploitables : {sum(r['history_available'] for r in coverage)}/{len(coverage)} runs.")


if __name__ == "__main__":
    main()
