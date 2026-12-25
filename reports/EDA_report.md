# SafeSite — EDA et préparation reproductible

Date d’exécution : 2026-12-07
Source : `data/raw/SHWD/VOC2028`
Raw modifié : non

## Contrôles du dataset

| Contrôle | Résultat |
|---|---:|
| Images | 7 581 |
| XML | 7 581 |
| XML manquants | 0 |
| XML orphelins | 0 |
| Images illisibles | 0 |
| Erreurs XML | 0 |
| Groupes de doublons exacts SHA-256 | 37 |

Classes annotées : `person` 111 514, `hat` 9 044, `dog` 3.

## Sorties

- `results/eda/summary.json` : synthèse machine-readable.
- `results/eda/image_inventory.csv` : dimensions, octets, présence XML et nombre d’objets par image.
- `results/eda/box_inventory.csv` : inventaire des boîtes et classes.
- `results/eda/class_distribution.png` et `objects_per_image.png` : graphiques EDA.
- `data/splits/manifest.csv` : split déterministe, seed `20261207`.
- `data/splits/summary.json` : contrôle des groupes et proportions.

## Split groupé

Les groupes SHA-256 restent entièrement dans une seule partition : train 5 307 (70.0 %), validation 1 137 (15.0 %), test 1 137 (15.0 %). La vérification finale trouve zéro groupe de doublons réparti entre partitions.

## Limitation d’environnement

Le `.venv` du projet pointe vers un interpréteur WindowsApps inexistant. L’EDA et le split ont donc été exécutés avec `un interpréteur Anaconda local`, sans PyTorch. Les entraînements CNN/détection et la validation XPU restent à reprendre après réparation ou recréation de l’environnement `.venv`; aucun résultat de modèle n’est inventé.
