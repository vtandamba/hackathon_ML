# Résultats : améliorations du modèle de sinistres

Protocole

Validation croisée stratifiée en 3 plis sur tout le train (446 409 lignes, 3,64 % de sinistres), avec prédictions hors pli (`cross_val_predict`) : chaque ligne est prédite par un modèle qui ne l'a jamais vue. Les -1 sont remplacés par NaN, les 20 ps_calc sont retirées (sans effet dans le notebook) : il reste 37 variables. Tout ce qui apprend des données (imputation, standardisation, one-hot, target encoding) se trouve dans une Pipeline, donc il est réappris dans chaque pli et il n'y a pas de fuite.

## Résultats (Gini moyen sur les 3 plis)

| Modèle                                                           | Gini moyen       | Écart-type | Temps CV      |
| ----------------------------------------------------------------- | ---------------- | ----------- | ------------- |
| HistGB par défaut (référence, même protocole)                 | 0,2652           | 0,0086      | (hors script) |
| Régression logistique (C=0,1, one-hot, indicateurs de manquants) | 0,2552           | 0,0088      | 6 s           |
| HistGB réglé (_cat en nombres)                                  | 0,2673           | 0,0057      | 19 s          |
| HistGB réglé + target encoding de ps_car_11_cat                 | 0,2690           | 0,0082      | 11 s          |
| XGBoost                                                           | 0,2745           | 0,0056      | 18 s          |
| **Mélange pondéré (retenu)**                             | **0,2777** | 0,0069      | 47 s          |

Poids du mélange : 0,5 × XGBoost + 0,2 × HistGB avec target encoding + 0,1 × HistGB réglé + 0,2 × logistique.

## Ce qui a été testé

**Plus de données.** Avec le même HistGB par défaut, on passe de 0,2495 (200 000 lignes, notebook) à 0,2652 (tout le train). La plus grosse partie du gain vient donc simplement d'utiliser toutes les lignes, autant pour la validation croisée que pour le modèle final.

**HistGB réglé** (learning_rate 0,05, 31 feuilles, au moins 200 lignes par feuille, pénalité L2 = 1, early stopping). Le réglage vise à limiter le sur-apprentissage repéré dans le notebook. Le gain sur la version par défaut (+0,002) reste plus petit que l'écart-type entre plis : ce n'est pas une amélioration démontrée.

**Target encoding de ps_car_11_cat.** On remplace chacune des 104 modalités par le taux de sinistre de cette modalité. Le TargetEncoder de scikit-learn calcule ce taux en validation croisée interne, à l'intérieur de la Pipeline. Le gain seul est faible (+0,002), mais ce modèle reçoit un poids de 0,2 dans le mélange.

**Régression logistique.** C'est le moins bon modèle seul (0,255), mais il fait des erreurs différentes de celles des arbres, et c'est pour ça qu'il garde un poids de 0,2 dans le mélange.

**XGBoost** (600 arbres, profondeur 5, learning_rate 0,03, sous-échantillonnage des lignes à 80 % et des colonnes à 70 %). C'est le meilleur modèle seul (+0,009 par rapport au HistGB par défaut). Les arbres construits sur des sous-échantillons aléatoires sont plus diversifiés, ce qui régularise le modèle. LightGBM n'est pas installé, il n'a donc pas été testé.

## Modèle retenu et pourquoi

On garde le **mélange pondéré**, avec un Gini en validation croisée de 0,2777 contre 0,2652 pour la référence et 0,25 pour la baseline du prof. On compare le mélange au meilleur modèle seul (XGBoost) pli par pli, puisque les plis sont les mêmes : il gagne sur les 3 plis (+0,001, +0,004, +0,004), alors on le retient. Les poids sont testés par pas de 0,1 sur les prédictions hors pli, c'est-à-dire sur les mêmes données que celles du score : ce Gini est donc un peu optimiste, mais il n'y a que quelques poids à choisir.

## Limites

Les hyperparamètres de XGBoost n'ont pas été recherchés : ce sont des valeurs classiques fixées à la main, et une recherche pourrait encore gagner un peu. Le score sur le test du prof peut aussi être un peu différent du Gini en validation croisée.

*« Nos données sont un grand tableau de 446 000 lignes, avec des manquants et des types de variables mélangés. On a commencé par une régression logistique comme référence simple et interprétable. On a ensuite choisi le Gradient Boosting, rapide sur de gros volumes, capable de gérer les manquants et de trouver des combinaisons de variables. Les SVM et KNN étaient trop lents à cette échelle. Enfin, on a mélangé les deux familles parce qu’elles font des erreurs différentes, et le score l’a confirmé. »*

### 4.6 Mélange des soumissions de l'équipe (`melange_rapide.py`)

Moyenne des rangs des fichiers de soumission (le Gini ne dépend que de l'ordre).

|       | 5_4   | 5_611 | 5_8   |
| ----- | ----- | ----- | ----- |
| 5_4   | 1,000 | 0,999 | 0,835 |
| 5_611 | 0,999 | 1,000 | 0,838 |
| 5_8   | 0,835 | 0,838 | 1,000 |

5_4 et 5_611 sont quasi identiques (0,999) : les garder tous les deux revient à doubler leur poids.
5_8 est nettement différent (0,835) : il peut apporter de l'information au mélange s'il est aussi bon.

| Soumission | Gini leaderboard  |
| ---------- | ----------------- |
| 5_4        | _à compléter_ |
| 5_611      | _à compléter_ |
| 5_8        | _à compléter_ |
| mélange   | _à compléter_ |
