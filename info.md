
|                                 | **XGBoost**(classique,`exact`)              | **XGBoost hist**                                                                        | **CatBoost**                                                                           |
| ------------------------------- | --------------------------------------------------- | --------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| Créé par                      | Tianqi Chen (2014)                                  | même bibliothèque, autre mode                                                               | Yandex (2017)                                                                                |
| Comment il cherche les coupures | teste**toutes**les valeurs de chaque variable | regroupe les valeurs en**paquets**(histogramme, ~256), puis teste seulement les paquets | paquets aussi, avec des arbres**symétriques**(la même question à chaque étage)     |
| Vitesse sur 446 000 lignes      | lent                                                | **rapide**                                                                              | rapide, mais souvent un peu plus lent que hist                                               |
| Catégories                     | à encoder soi-même                                | à encoder soi-même (support natif récent, expérimental)                                   | **gérées seules** , avec un target encoding**sans fuite de données**intégré |
| Sur-apprentissage               | à régler soi-même                                | à régler soi-même                                                                          | limité par construction ( *ordered boosting* )                                            |

🧒 **L’image :**

* **XGBoost exact** mesure chaque élève au millimètre près pour faire des groupes : précis, mais long.
* **XGBoost hist** range les élèves par tranches de 5 cm : presque aussi précis, beaucoup plus rapide. C’est le mode par défaut dans les versions récentes.
* **CatBoost** fait pareil, mais il sait aussi **lire les catégories** (« voiture n° 57 ») sans qu’on les transforme. Il calcule lui-même un taux par catégorie, en ne regardant que les clients « d’avant », pour ne pas tricher.



1 sans ps_calc (reference)               37 variables  Gini = 0.2755 +/- 0.0079  (75 s)
2 toutes les variables (avec ps_calc)    57 variables  Gini = 0.2727 +/- 0.0065  (66 s)
3 sans ps_calc ni ps_ind_10 a 13         33 variables  Gini = 0.2758 +/- 0.0076  (68 s)

Ecart avec la reference, pli par pli :
  2 toutes les variables (avec ps_calc)    [-0.0006 -0.0045 -0.0031]  -> moins bon dans les 3 plis
  3 sans ps_calc ni ps_ind_10 a 13         [ 0.0007  0.001  -0.0007]  -> resultat mitige : pas de vraie difference
