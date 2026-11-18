# Visualiser les résultats

Depuis ce dossier, installer la dépendance puis lancer :

```bash
python3 -m pip install -r requirements-plots.txt
python3 plot_results.py
open plots/index.html
```

Le script fonctionne sans écran et ne modifie pas les données sources. Le dossier
par défaut est celui du script, même si on le lance depuis un autre emplacement.
Sur cette machine, un Python avec Matplotlib est également disponible :

```bash
/Users/condreajason/miniconda3/bin/python plot_results.py
```

## Fichiers produits dans `plots/`

- `index.html` : galerie locale des figures, sans serveur ni connexion.
- `fig1_*_depth.png` : résultats selon le paramètre `k` du nom des configurations,
  avec les références PH et WL du fichier `fig1_baselines.json`.
- `table*_comparison.png` : score de test, loss de test, durée et nombre d'époques
  par modèle. Chaque run est visible, avec la moyenne et l'écart-type.
- `*_learning_loss.png` : courbes de loss train/validation par configuration,
  lorsque les fichiers `metrics.csv` existent. Les panneaux indiquent la couverture.
- `runs.csv` : valeurs sources par run, y compris les métriques du dernier epoch.
- `summary.csv` : moyennes, écarts-types et effectifs par section/dataset/modèle/variante.
- `history_coverage.csv` : présence et provenance des historiques pour chaque run.

## Choisir les graphiques

```bash
# Un jeu de données, avec PNG et PDF
python3 plot_results.py --section table1 --dataset MOLHIV --formats png pdf

# Plusieurs jeux de données et courbes d'accuracy
python3 plot_results.py --section table2 --dataset MNIST CIFAR10 --curve-metric acc

# Résultats finaux seulement, dans un dossier distinct
python3 plot_results.py --no-learning-curves --output plots_summary

# Comparer explicitement la ROC-AUC, là où elle existe
python3 plot_results.py --section table1 --dataset DD --metric test_rocauc
```

Utiliser `--help` pour toutes les options. Chaque exécution met à jour la galerie
et les CSV pour la sélection courante ; les anciennes images restent sur disque.
Utiliser `--output` pour conserver plusieurs sélections distinctes.

## Interprétation

Les graphiques utilisent le bloc JSON `test`, et non `last_epoch_test`. Par défaut,
le score choisi est la ROC-AUC pour MOLHIV et l'accuracy pour les autres datasets.
Les scores sont affichés en pourcentage ; les CSV gardent les unités originales
(scores entre 0 et 1, durées en secondes).

Les moyennes donnent le même poids à chaque seed ou fold. Les écarts-types sont
calculés avec `ddof=1` et ne sont pas des intervalles de confiance. Pour un seul
run, la dispersion est inconnue (cellule CSV vide, aucune barre). Les statistiques
PH/WL sont reprises telles quelles, leur convention de calcul n'étant pas fournie.

`table1` et `table2` restent séparées, notamment parce que leurs paramètres peuvent
différer. Les fichiers W&B et les checkpoints ne sont pas comptés comme de nouveaux
runs. Les historiques manquants ne sont pas reconstitués. Pour les courbes, chaque
run contribue une seule valeur par métrique et par époque ; l'effectif peut diminuer
après les arrêts anticipés. La moyenne tardive décrit donc les runs encore présents.
Si plusieurs dossiers `version_*` existent pour un run, le plus grand numéro est
retenu et un avertissement est affiché.
