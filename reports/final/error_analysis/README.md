# 6. Analyse des erreurs — SafeSite

Analyse post-hoc du test final, sans re-entrainement ni choix de seuil sur le test. Les deux detecteurs sont compares sur les memes 1 130 images.

## Classification : CNN optimise

| Verite / Prediction | helmet | no_helmet |
|---|---:|---:|
| helmet | 1264 | 94 |
| no_helmet | 483 | 16214 |

- 94 regions avec casque predites sans casque : fausses alertes.
- 483 regions sans casque predites avec casque : erreurs critiques de non-detection du risque.
- [Exemples réels d’erreurs du CNN](cnn_examples.md) (échantillon déterministe).
- Hypotheses a verifier visuellement : petite taille, occultation, motifs similaires au casque, eclairage. La matrice seule ne prouve pas ces causes.

## Detection : protocole et resultats

Seuil de confiance fixe 0.25 (valeur par defaut de la demo), IoU >= 0.50, appariement un-a-un de meme classe par score decroissant.
Les FP et FN sont comptes separement ; une meme erreur peut engendrer un FP et un FN. Cette analyse a seuil fixe ne remplace pas le mAP.

| Indicateur | YOLOv8n | Faster R-CNN |
|---|---:|---:|
| annotations | 18055 | 18055 |
| tp | 5410 | 4860 |
| fp | 734 | 20517 |
| fn | 12645 | 13195 |
| precision | 88.05% | 19.15% |
| recall | 29.96% | 26.92% |

### Causes operationnelles

| Type | Cause | YOLOv8n | Faster R-CNN |
|---|---|---:|---:|
| FP | Confusion de classe | 100 | 212 |
| FP | Localisation imprécise | 472 | 15223 |
| FP | Classe et localisation incorrectes | 4 | 217 |
| FP | Prédiction redondante | 7 | 997 |
| FP | Prédiction sans recouvrement significatif | 151 | 3868 |
| FN | Confiance insuffisante | 5035 | 1226 |
| FN | Recouvrement sans détection correcte | 845 | 5916 |
| FN | Objet manqué | 6765 | 6053 |

FP : doublon = bon recouvrement et classe, mais annotation deja appariee ; confusion = mauvaise classe et IoU >= .50 ; localisation = meme classe et .10 <= IoU < .50 ; classe et localisation = classe differente et .10 <= IoU < .50 ; fond = aucun recouvrement >= .10.
FN : confiance insuffisante = prediction meme classe a IoU >= .50 sous le seuil ; recouvrement sans TP = prediction active a IoU >= .10 ; objet manque = aucun de ces cas.

## Exemples reels par cause

Les figures representent les boites des vraies annotations (vert) et predictions (rouge), zoomees autour des zones concernees, sans reproduire les pixels du dataset. Chaque exemple est traceable via le nom original de l'image et les coordonnees dans examples.csv.
Les photos annotees sont generees uniquement sous results/safesite_v2/error_analysis/ (exclu de Git).

### yolov8n
![Exemples yolov8n](yolov8n_examples.png)

| ID | Cause | Image | Classe vraie | Prediction | Score | IoU |
|---|---|---|---|---|---:|---:|
| yolov8n-01 | Confusion de classe | 001315.jpg | helmet | no_helmet | 0.924 | 0.885 |
| yolov8n-02 | Localisation imprécise | 001289.jpg | no_helmet | no_helmet | 0.717 | 0.391 |
| yolov8n-03 | Classe et localisation incorrectes | PartB_01597.jpg | no_helmet | helmet | 0.497 | 0.496 |
| yolov8n-04 | Prédiction redondante | PartB_00261.jpg | no_helmet | no_helmet | 0.362 | 0.635 |
| yolov8n-05 | Prédiction sans recouvrement significatif | PartB_01494.jpg | — | no_helmet | 0.690 | 0.000 |
| yolov8n-06 | Confiance insuffisante | PartB_00887.jpg | no_helmet | no_helmet | 0.244 | 0.984 |
| yolov8n-07 | Recouvrement sans détection correcte | part2_000909.jpg | no_helmet | helmet | 0.716 | 0.916 |
| yolov8n-08 | Objet manqué | 000015.jpg | no_helmet | — | — | 0.000 |
### faster_rcnn
![Exemples faster_rcnn](faster_rcnn_examples.png)

| ID | Cause | Image | Classe vraie | Prediction | Score | IoU |
|---|---|---|---|---|---:|---:|
| faster_rcnn-01 | Confusion de classe | 001315.jpg | helmet | no_helmet | 0.937 | 0.798 |
| faster_rcnn-02 | Localisation imprécise | PartB_00854.jpg | no_helmet | no_helmet | 0.997 | 0.458 |
| faster_rcnn-03 | Classe et localisation incorrectes | 000361.jpg | helmet | no_helmet | 0.872 | 0.484 |
| faster_rcnn-04 | Prédiction redondante | PartB_02055.jpg | no_helmet | no_helmet | 0.975 | 0.529 |
| faster_rcnn-05 | Prédiction sans recouvrement significatif | PartB_01551.jpg | — | no_helmet | 0.978 | 0.000 |
| faster_rcnn-06 | Confiance insuffisante | PartB_01088.jpg | no_helmet | no_helmet | 0.127 | 0.934 |
| faster_rcnn-07 | Recouvrement sans détection correcte | 000679.jpg | no_helmet | helmet | 0.365 | 0.717 |
| faster_rcnn-08 | Objet manqué | 000015.jpg | no_helmet | — | — | 0.000 |

## Pistes d'amelioration

- Confusion : verifier le mapping des annotations, assurer une meilleure diversite des casques et des tetes sans casque.
- Localisation et objets manques : tester une resolution plus elevee, un backbone degele et des augmentations adaptees aux petits objets.
- Doublons et confiance : etudier NMS et calibration du seuil sur validation seulement.
- Fausses alertes : ajouter des negatives difficiles ; examiner les cas de fond (une annotation manquante reste possible).
- Les causes sont des categories d'appariement mesurables, pas des causes physiques prouvees. Les exemples sont choisis pour illustrer les categories, non pour estimer la frequence de chaque condition visuelle.
- Prototype academique : les non-detections du risque exigent une vigilance humaine.
