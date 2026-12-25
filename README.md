# SafeSite — extension expérimentale A à Z
## Installation dans le projet existant
Ce dépôt contient le code du prototype académique SafeSite.
Les données, environnements virtuels, poids et sorties détaillées ne sont pas versionnés. Les résultats agrégés et graphiques de la campagne finale sont consultables dans [reports/final/rapport.md](reports/final/rapport.md).
Après acquisition autorisée du dataset SHWD, placer JPEGImages/ et Annotations/ dans data/raw/SHWD/VOC2028/. Exécuter le nettoyage ci-dessous pour produire le manifeste et les copies nettoyées. Ne pas publier les images sans vérifier leur licence et la confidentialité.
Les poids et résultats détaillés sont générés localement sous results/safesite_v2. La démonstration avec prédictions nécessite ces poids.

## Première exécution
Dans PowerShell :
```powershell
 # Depuis la racine du dépôt
# Préparer Python 3.12 et .venv, puis installer torch/torchvision compatibles CPU, CUDA ou XPU.
.\.venv\Scripts\python.exe -m pip install -r requirements_safesite.txt
.\.venv\Scripts\python.exe -m src.deep_clean
.\.venv\Scripts\python.exe -m safesite_lab.preflight
.\run_safesite.ps1 -Mode quick -ClassifierDevice auto -DetectorDevice xpu
```
Si l'exécution des scripts PowerShell est interdite par la politique locale, lancer séparément les commandes Python indiquées ci-dessous, sans modifier la politique de sécurité.
Le mode quick utilise quelques centaines de crops et dizaines d'images pour contrôler le fonctionnement. En quick, les deux pools de contrôle proviennent de groupes de validation disjoints; le test final n'est jamais consulté. Ce mode n'est pas une expérience scientifique et ne doit pas servir à choisir les hyperparamètres finaux. La préparation elle-même traite toutes les images; prévoir du temps et plusieurs Go d'espace disque.
PyTorch XPU est utilisé pour la classification si disponible; les détecteurs sont configurés sur XPU avec des ponts CPU pour NMS et ROIAlign manquants. CUDA peut être sélectionné si disponible. Les poids ImageNet/COCO sont téléchargés par les bibliothèques depuis leurs sources configurées lors de la première exécution, ou doivent être déjà présents dans le cache local. En cas d'échec, le rapport identifie les modèles manquants, sans remplacer silencieusement le transfert par des poids aléatoires.
Si un paquet hors torch/torchvision manque : installer seulement le paquet manquant dans .venv, ne pas remplacer les roues XPU existantes. Vérifier les contraintes de versions avant installation.

## Exécution finale
```powershell
.\run_safesite.ps1 -Mode full -ClassifierDevice auto -DetectorDevice xpu
```
Ou individuellement :
```powershell
.\.venv\Scripts\python.exe -m safesite_lab.data
.\.venv\Scripts\python.exe -m safesite_lab.classify --mode full --device auto
.\.venv\Scripts\python.exe -m safesite_lab.detect --mode full --device xpu
.\.venv\Scripts\python.exe -m safesite_lab.report --mode full
.\.venv\Scripts\python.exe -m streamlit run app_safesite.py
```
Mode full : CNN jusqu'à 20 époques par configuration, YOLO/Faster RCNN jusqu'à 25. La durée dépend du matériel et peut être de nombreuses heures ou jours, surtout sur CPU. Les résultats sont enregistrés au fil de l'eau par modèle; relancer réentraîne. Ne pas interpréter les checkpoints quick comme des modèles finaux. Éviter de lancer plusieurs expérimentations simultanément sur le même GPU.
Pour voir les notebooks : ouvrir les 13 notebooks du dossier notebooks avec Jupyter/VS Code, sélectionner .venv. Tout peut être réalisé via les scripts sans Jupyter.

## Protocole
- Historique observé : 7 581 images brutes, 7 544 retenues par nettoyage initial, 9 000 annotations helmet et 111 281 no_helmet. 6 023 paires anciennement signalées traversaient les partitions. L'ancien comptage de distance comparait les caractères hexadécimaux, pas les bits.
- Nouveau groupement sur SHA256/pixels et similarité perceptuelle (distance de Hamming vraie pHash ET dHash <= 5). Le groupement transitif ne supprime aucune image; le plus grand groupe observé est de 1 015 images, ce qui mérite une revue visuelle car une chaîne de similarités peut regrouper des scènes distinctes; on régénère un split indépendant train/val/test approximativement 70/15/15 en équilibrant tailles et nombre d'objets. Contrôler la distribution effectivement obtenue.
- Régions annotées letterbox 160px; transformations train seules; même échantillon d'entraînement plafonné à 6 000 par classe pour tous les classifieurs full, pondération résiduelle pour le CNN. Validation et test full naturels; précision équilibrée et macro-F1 limitent le biais de la classe majoritaire.
- HOG-SVM linéaire à perte hinge (marges sigmoid non calibrées) et HOG-RandomForest CART/bootstrap, implémentés en NumPy pour éviter un composant scikit-learn bloqué par Windows Application Control; CNN, ResNet18, MobileNetV3-Small, EfficientNet-B0 (extracteurs pré-entraînés gelés, tête entraînée). L'ablation fait varier un facteur à la fois, puis combine les variations prometteuses et mesure cette combinaison. Ce n'est pas une recherche exhaustive de toutes les interactions.
- CNN sélectionné exclusivement sur macro-F1 validation. Modèles finalistes et meilleur modèle global déterminés avant test. Robustesse du modèle choisi : obscurcissement, flou, basse résolution.
- Les deux détecteurs reçoivent les mêmes images, même budget maximum d'époques et évaluation commune AP 101 points IoU 0.50:0.95; architectures et augmentations natives distinctes. Faster R-CNN MobileNetV3 FPN et YOLOv8n ; campagne finale XPU : YOLO 224 px, Faster R-CNN min 224/max 384 px, backbones gelés, limite 300 détections ; réglages CPU/CUDA par défaut distincts ; métriques maison, non certifiées COCO. Sélection sur mAP validation. Le score du classifieur sur crops annotés ne mesure pas les performances de détection.
- Pas de collecte additionnelle fictive : SHEL5K n'est pas intégré; il pourrait améliorer la diversité après vérification de licence, de mapping des classes et absence de contamination avec SHWD.
- Le mapping existant 'person' vers no_helmet doit être confirmé par inspection des annotations originales et exemples visuels avant conclusion. Vérifier les licences et les contraintes de confidentialité avant de publier les images.
- Prototype académique, pas un système de contrôle de sécurité certifié.

## Sorties
data/safesite_v2 : images/labels YOLO, crops, manifests, split summary.
results/safesite_v2/classification/{quick,full} : checkpoints, historiques, comparaison, robustesse.
results/safesite_v2/detection/{quick,full} : poids, prédictions, comparaison.
results/safesite_v2/report/{quick,full} : rapport Markdown, tableaux CSV et graphiques.
Les résultats et poids restent identifiables par mode. Les figures n'apparaissent qu'après calcul réel.

## Preference GPU (24/12/2026)
L'utilisateur a demande la formation des detecteurs sur Intel XPU. Les stages full utilisent XPU apres la classification, sans concurrence GPU. Les deux détecteurs ont terminé sur XPU le 25/12/2026. Les noyaux incompatibles, dont NMS, ROIAlign, certaines pertes et opérations de sélection des régions, utilisent le CPU ; couches neuronales et optimisation sur XPU. YOLOv8n : 25 époques ; Faster R-CNN : 10 époques (arrêt anticipé). Les baselines HOG/SVM/RandomForest restent des references NumPy CPU. Aucun basculement complet silencieux sur CPU n'est autorise. Voir results/safesite_v2/detection/full/device_plan.json et comparison.json.

## Vérification et publication
Les résultats finaux agrégés sont dans reports/final/. Le rapport EDA de décembre est un document historique. Le fichier requirements.txt est un gel de l’environnement local Intel XPU, pas un installateur générique. Pour une nouvelle installation, utiliser requirements_safesite.txt après installation des roues torch/torchvision adaptées. Sur CPU, passer -ClassifierDevice cpu -DetectorDevice cpu (les résultats et réglages peuvent différer). Le diagnostic XPU de la campagne finale a nécessité une relance séparée des détecteurs via safesite_lab.retry_detection après safesite_lab.batch ; ne pas relancer sur un dossier de résultats achevé sans sauvegarde. Le prototype local est à usage académique uniquement.

## 6. Analyse des erreurs

[Exemples d’échecs classés par cause, méthode et résultats](reports/final/error_analysis/README.md).

## Tableau de bord SafeSite
Lancer `python -m streamlit run app_safesite.py` depuis la racine. Les neuf pages présentent les résultats finaux, la préparation des données, le benchmark, le CNN, la robustesse, les erreurs et le rapport. Les résultats agrégés sont inclus dans `reports/final/dashboard_data.json` ; la démonstration et les photos annotées nécessitent les fichiers et checkpoints locaux (exclus de Git). La démonstration utilise le CPU pour la compatibilité.

La page **Démo intelligente** propose six scènes industrielles du jeu de test SHWD (si les données sont présentes), ainsi que l’import d’une image personnelle. Elle compare YOLOv8n et Faster R-CNN au même seuil de confiance, affiche les boîtes et scores, exporte les images annotées et, lorsque les labels sont disponibles, calcule les appariements par classe à IoU ≥ 0,50, les faux positifs et les objets manqués. Ces résultats par image ne remplacent pas les métriques globales du rapport.
