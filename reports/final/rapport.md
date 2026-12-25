# SafeSite — étude expérimentale

Mode : **full**. Les résultats quick servent exclusivement au test technique, pas aux conclusions scientifiques.

## Préparation
- 7544 images, 120281 objets, 5653 groupes; plus grand groupe : 1015.
- 26774 paires de proximité (pHash et dHash, seuil 5). Aucun groupe ne traverse les partitions.

| Partition | Images | Casque | Sans casque |
|---|---:|---:|---:|
| train | 5281 | 6296 | 77911 |
| val | 1133 | 1346 | 16673 |
| test | 1130 | 1358 | 16697 |

## Classification des régions annotées
Modèle sélectionné sur validation, avant test : **cnn_depth_4**.

| Modèle | macro_f1 | balanced_accuracy | recall_no_helmet | pr_auc | Temps (s) |
|---|---:|---:|---:|---:|---:|
| cnn_depth_4 | 0.8983 | 0.9509 | 0.9711 | 0.9987 | 1605.9 |
| hog_svm | 0.5737 | 0.7332 | 0.7522 | 0.9775 | 3.5 |
| hog_rf | 0.4991 | 0.6760 | 0.6363 | 0.9726 | 56.7 |
| resnet18 | 0.8203 | 0.9209 | 0.9375 | 0.9977 | 1314.2 |
| mobilenet_v3_small | 0.8007 | 0.8870 | 0.9368 | 0.9963 | 2207.0 |
| efficientnet_b0 | 0.8368 | 0.9268 | 0.9457 | 0.9983 | 1707.8 |
![Comparaison](classification.png)

## Détection d'objets
Modèle sélectionné sur validation, avant test : **yolov8n**.

| Modèle | map50 | map50_95 | ap50_no_helmet | Temps (s) |
|---|---:|---:|---:|---:|
| yolov8n | 0.5461 | 0.3197 | 0.4250 | 7488.3 |
| faster_rcnn | 0.3294 | 0.1626 | 0.1377 | 9722.4 |
![Comparaison](detection.png)

Configuration : résolution YOLO 224 px, maximum 300 détections, backbone gelé : True.
- Couches neuronales sur GPU XPU ; pertes, sélection des régions et opérateurs incompatibles sur CPU. Les temps incluent ces transferts.
- La résolution réduite et le gel du backbone peuvent limiter la précision ; il ne s’agit pas d’un benchmark exclusivement GPU.

## Ablation CNN (validation uniquement)

| Expérience | Macro-F1 | Accuracy équilibrée |
|---|---:|---:|
| cnn_baseline | 0.8145 | 0.8979 |
| cnn_optimizer_SGD | 0.6800 | 0.7494 |
| cnn_optimizer_AdamW | 0.7856 | 0.8944 |
| cnn_lr_0.01 | 0.7272 | 0.8304 |
| cnn_lr_0.0001 | 0.6968 | 0.8571 |
| cnn_batch_8 | 0.8159 | 0.8718 |
| cnn_batch_32 | 0.7227 | 0.7962 |
| cnn_dropout_0.0 | 0.8254 | 0.8878 |
| cnn_dropout_0.5 | 0.7985 | 0.8935 |
| cnn_depth_2 | 0.7311 | 0.8053 |
| cnn_depth_4 | 0.8880 | 0.9391 |
| cnn_kernel_5 | 0.8010 | 0.8930 |
| cnn_activation_leaky_relu | 0.7922 | 0.8640 |
| cnn_augmentation_False | 0.8230 | 0.8894 |
| cnn_bn_False | 0.7201 | 0.8854 |
| cnn_weight_decay_0.0 | 0.7782 | 0.8902 |
| cnn_weight_decay_0.001 | 0.7511 | 0.8662 |
| cnn_joint | 0.8490 | 0.9168 |
![Ablation](cnn_ablation.png)

## Robustesse du classifieur sélectionné
| Perturbation | Macro-F1 | Rappel sans casque |
|---|---:|---:|
| dark | 0.5998 | 0.9995 |
| blur | 0.8745 | 0.9745 |
| lowres | 0.8577 | 0.9611 |

## Limites
- Les classes helmet/no_helmet proviennent du mapping des annotations SHWD déjà appliqué; vérifier visuellement leur signification avant utilisation.
- Les duplications perceptuelles ne couvrent pas toutes les scènes dupliquées; splitter par chantier/séquence si métadonnées disponibles.
- La classification utilise des régions déjà localisées (oracle), pas une image complète. Ne pas comparer directement son F1 au mAP des détecteurs.
- Le plafonnement de l'entraînement par classe sacrifie une partie des exemples majoritaires; validation/test full gardent leur distribution naturelle.
- Comparaison exploratoire mono-graine; des répétitions et intervalles de confiance renforceraient la conclusion.
- Aucun usage de surveillance autonome ou décision de sécurité; validation terrain indispensable.

## 6. Analyse des erreurs

[Exemples d’échecs classés par cause, méthode et résultats](error_analysis/README.md).
