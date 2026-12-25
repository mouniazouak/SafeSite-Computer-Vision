# Exemples d'erreurs de classification

Modèle : cnn_depth_4. Échantillon déterministe de 800 régions du jeu de test (400 par classe), sans réentraînement. Les exemples sont les trois erreurs les plus confiantes trouvées par classe dans cet échantillon ; ce n'est pas un estimateur de fréquence.

| ID | Région annotée | Classe vraie | Classe prédite | Confiance | Type d'échec |
|---|---|---|---|---:|---|
| cnn-0-1 | SHWD_000260_0.jpg | helmet | no_helmet | 99.60% | fausse_alerte |
| cnn-0-2 | SHWD_001179_0.jpg | helmet | no_helmet | 99.05% | fausse_alerte |
| cnn-0-3 | SHWD_part2_000341_2.jpg | helmet | no_helmet | 98.82% | fausse_alerte |
| cnn-1-1 | SHWD_PartB_02310_4.jpg | no_helmet | helmet | 98.77% | risque_non_detecte |
| cnn-1-2 | SHWD_PartB_02350_0.jpg | no_helmet | helmet | 97.87% | risque_non_detecte |
| cnn-1-3 | SHWD_000595_1.jpg | no_helmet | helmet | 93.94% | risque_non_detecte |

Les scores softmax ne sont pas des probabilités calibrées. Les fichiers images correspondants sont conservés localement (results/safesite_v2/error_analysis/) ; aucune image brute n'est publiée sur GitHub. Les conditions physiques sont des hypothèses à vérifier, pas des causes prouvées par le score.
