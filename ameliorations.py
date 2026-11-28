"""Hackathon sinistres auto : comparaison de modèles en validation croisée et soumission.

Usage :
    python ameliorations.py            # version complète (tout le train, écrit la soumission)
    python ameliorations.py --rapide   # échantillon de 100 000 lignes, n'écrit pas de soumission
"""
import os
import re
import sys
import time
import itertools
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, TargetEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, roc_curve

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------- configuration
GROUP_ID = "X"
DOSSIER = Path(__file__).resolve().parent
TRAIN_PATH = DOSSIER / "data" / "train_propre.csv"
TEST_PATH = DOSSIER / "data" / "test.csv"
FIGURES = DOSSIER / "figures"
ID_COL, TARGET = "id", "target"
MISSING_CODE = -1
NB_LIGNES_TEST = 148_803
RANDOM_STATE = 42
N_PLIS = 3
N_JOBS = 3                     # un pli par cœur
AVEC_TARGET_ENCODING = True
RAPIDE = "--rapide" in sys.argv
N_RAPIDE = 100_000

try:
    from xgboost import XGBClassifier
    AVEC_XGB = True
except ImportError:
    AVEC_XGB = False
try:
    from lightgbm import LGBMClassifier
    AVEC_LGBM = True
except ImportError:
    AVEC_LGBM = False

T_DEBUT = time.time()


def gini(y_true, proba):
    return 2 * roc_auc_score(y_true, proba) - 1


def etape(message, t0):
    print(f"[{time.time() - t0:6.1f} s | total {time.time() - T_DEBUT:6.1f} s] {message}")


# ---------------------------------------------------------------- données
t0 = time.time()
train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)

features = [c for c in train.columns if c not in (ID_COL, TARGET)]
assert len(features) == 57, f"{len(features)} variables au lieu de 57"
assert list(test.columns) == [ID_COL] + features, "colonnes du test différentes du train"

# Les ps_calc n'apportent rien (testé dans le notebook) : on les retire pour simplifier
features = [c for c in features if not c.startswith("ps_calc_")]
cat_cols = [c for c in features if c.endswith("_cat")]
num_cols = [c for c in features if c not in cat_cols]   # numériques + binaires

# -1 = valeur manquante : NaN pour que l'imputation / le boosting les reconnaissent
train[features] = train[features].replace(MISSING_CODE, np.nan)
test[features] = test[features].replace(MISSING_CODE, np.nan)

if RAPIDE:
    train = train.groupby(TARGET, group_keys=False).sample(frac=N_RAPIDE / len(train),
                                                           random_state=RANDOM_STATE)
X, y = train[features], train[TARGET].values
X_test = test[features]
etape(f"chargement : train {X.shape}, test {X_test.shape}, {len(cat_cols)} _cat, "
      f"{len(num_cols)} num/bin, taux de sinistres {y.mean():.2%}", t0)


# ---------------------------------------------------------------- modèles
def prep_lin_variante(cat_fill, indicateur, cols):
    # Repris du notebook : imputation médiane (+ indicateurs de manquants) et standardisation
    # pour les numériques ; one-hot pour les _cat, avec -1 comme catégorie à part
    nb = [c for c in cols if c not in cat_cols]
    ct = [c for c in cols if c in cat_cols]
    if cat_fill == "categorie":
        cat_imp = SimpleImputer(strategy="constant", fill_value=-1)
    else:
        cat_imp = SimpleImputer(strategy="most_frequent")
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=indicateur)),
                          ("sc", StandardScaler())]), nb),
        ("cat", Pipeline([("imp", cat_imp),
                          ("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=50))]), ct),
    ])


def hgb_regle():
    # _cat traitées comme des nombres (meilleur que la gestion native, qui sur-apprend
    # sur ps_car_11_cat). Apprentissage lent + feuilles d'au moins 200 lignes + pénalité L2
    # pour limiter le sur-apprentissage ; l'early stopping choisit le nombre d'arbres
    # sur 10 % du pli d'entraînement.
    return HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=1000, max_leaf_nodes=31, min_samples_leaf=200,
        l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
        n_iter_no_change=50, random_state=RANDOM_STATE)


modeles = {
    "HistGB réglé": hgb_regle(),
    "Régression logistique": Pipeline([
        ("prep", prep_lin_variante("categorie", True, features)),
        ("model", LogisticRegression(C=0.1, max_iter=1000)),
    ]),
}

if AVEC_TARGET_ENCODING:
    # ps_car_11_cat (104 modalités) remplacée par le taux de sinistre de sa modalité.
    # TargetEncoder fait ce calcul en validation croisée interne au fit, et il est dans
    # la Pipeline : il n'apprend que sur le pli d'entraînement, donc pas de fuite.
    modeles["HistGB + target encoding"] = Pipeline([
        ("prep", ColumnTransformer(
            [("te", TargetEncoder(target_type="binary", random_state=RANDOM_STATE), ["ps_car_11_cat"])],
            remainder="passthrough")),
        ("model", hgb_regle()),
    ])

if AVEC_XGB:
    # Mêmes idées que le HistGB ; gère les NaN nativement. Pas d'early stopping ici
    # (cross_val_predict ne passe pas de jeu de validation) : nombre d'arbres fixé.
    modeles["XGBoost"] = XGBClassifier(
        n_estimators=600, learning_rate=0.03, max_depth=5, min_child_weight=10,
        subsample=0.8, colsample_bytree=0.7, reg_lambda=1.0, tree_method="hist",
        n_jobs=8, random_state=RANDOM_STATE)

if AVEC_LGBM:
    modeles["LightGBM"] = LGBMClassifier(
        n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=200,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
        n_jobs=8, random_state=RANDOM_STATE, verbose=-1)

print("Modèles évalués :", ", ".join(modeles))
print("XGBoost :", "oui" if AVEC_XGB else "non installé", "| LightGBM :", "oui" if AVEC_LGBM else "non installé")


# ---------------------------------------------------------------- validation croisée
cv = StratifiedKFold(N_PLIS, shuffle=True, random_state=RANDOM_STATE)
plis = [test_idx for _, test_idx in cv.split(X, y)]


def gini_par_pli(proba):
    return np.array([gini(y[idx], proba[idx]) for idx in plis])


probas_oof = {}
resultats = []
for nom, modele in modeles.items():
    t0 = time.time()
    # Chaque ligne est prédite par un modèle qui ne l'a pas vue (prédiction hors pli)
    probas_oof[nom] = cross_val_predict(modele, X, y, cv=cv, method="predict_proba",
                                        n_jobs=N_JOBS)[:, 1]
    g = gini_par_pli(probas_oof[nom])
    resultats.append({"modèle": nom, "gini_moyen": g.mean(), "écart_type": g.std(),
                      "gini_hors_pli": gini(y, probas_oof[nom]), "temps_s": time.time() - t0})
    etape(f"{nom:28s} Gini = {g.mean():.4f} ± {g.std():.4f}", t0)


# ---------------------------------------------------------------- mélange pondéré
# Moyenne pondérée des probabilités hors pli de tous les modèles, poids testés par pas
# de 0,1 (somme = 1). Un modèle moins bon seul (la logistique) peut aider s'il se trompe
# sur d'autres lignes. Les poids sont choisis sur les mêmes prédictions hors pli qu'on
# évalue : léger optimisme, limité car il y a très peu de paramètres.
t0 = time.time()
classement = sorted(resultats, key=lambda r: r["gini_moyen"], reverse=True)
a_melanger = [r["modèle"] for r in classement]
grille = [w for w in itertools.product(np.arange(0, 1.01, 0.1), repeat=len(a_melanger))
          if abs(sum(w) - 1) < 1e-9]
meilleur_gini, poids = -1, None
for w in grille:
    p = sum(wi * probas_oof[m] for wi, m in zip(w, a_melanger))
    g = gini(y, p)
    if g > meilleur_gini:
        meilleur_gini, poids = g, np.round(w, 1)

nom_melange = "Mélange " + " + ".join(f"{w:.1f}×{m}" for w, m in zip(poids, a_melanger) if w > 0)
probas_oof[nom_melange] = sum(w * probas_oof[m] for w, m in zip(poids, a_melanger))
g = gini_par_pli(probas_oof[nom_melange])
resultats.append({"modèle": nom_melange, "gini_moyen": g.mean(), "écart_type": g.std(),
                  "gini_hors_pli": gini(y, probas_oof[nom_melange]), "temps_s": time.time() - t0})
etape(f"mélange ({len(grille)} combinaisons) : {nom_melange}  Gini = {g.mean():.4f} ± {g.std():.4f}", t0)


# ---------------------------------------------------------------- récapitulatif
tableau = pd.DataFrame(resultats).sort_values("gini_moyen", ascending=False).round(4)
print("\nRécapitulatif (validation croisée stratifiée %d plis, %d lignes)" % (N_PLIS, len(X)))
print(tableau.to_string(index=False))

# Le mélange n'est retenu que s'il bat le meilleur modèle seul sur chacun des plis
# (comparaison appariée : plus fiable que l'écart-type, car les plis sont les mêmes)
meilleur_seul = classement[0]["modèle"]
gain_par_pli = gini_par_pli(probas_oof[nom_melange]) - gini_par_pli(probas_oof[meilleur_seul])
melange_retenu = (poids > 0).sum() > 1 and (gain_par_pli > 0).all()
print(f"\nGain du mélange sur {meilleur_seul}, par pli : {np.round(gain_par_pli, 4)}")
print("Configuration retenue :", nom_melange if melange_retenu else meilleur_seul)


# ---------------------------------------------------------------- courbes ROC
FIGURES.mkdir(exist_ok=True)
plt.figure(figsize=(7, 6.5))
for nom, p in probas_oof.items():
    fpr, tpr, _ = roc_curve(y, p)
    etiquette = "Mélange pondéré" if nom == nom_melange else nom
    plt.plot(fpr, tpr, lw=1.5, label=f"{etiquette} (Gini {gini(y, p):.3f})")
plt.plot([0, 1], [0, 1], "k--", lw=1, label="hasard (Gini 0)")
plt.xlabel("Taux de faux positifs")
plt.ylabel("Taux de vrais positifs (sinistres détectés)")
plt.title(f"Courbes ROC hors pli ({N_PLIS} plis, {len(X)} lignes)")
plt.legend(fontsize=7, loc="lower right")
plt.tight_layout()
fichier_roc = FIGURES / ("roc_hors_pli_rapide.png" if RAPIDE else "roc_hors_pli.png")
plt.savefig(fichier_roc, dpi=150)
print("Figure :", fichier_roc.relative_to(DOSSIER))


# ---------------------------------------------------------------- soumission
def prochain_nom():
    # Numéro = 1 + le plus grand numéro déjà utilisé (X_1_103932.csv, X_2.csv, ...)
    motif = re.compile(rf"^{re.escape(GROUP_ID)}_(\d+)(_\d+)?\.csv$")
    numeros = [int(m.group(1)) for f in os.listdir(DOSSIER) if (m := motif.match(f))]
    return DOSSIER / f"{GROUP_ID}_{max(numeros, default=0) + 1}.csv"


def soumettre(proba, commentaire, ecrire=True):
    sub = pd.DataFrame({ID_COL: test[ID_COL].values, "prediction": np.asarray(proba, dtype=float)})
    sub = sub.sort_values(ID_COL).reset_index(drop=True)
    nom = prochain_nom()

    assert not nom.exists(), f"{nom.name} existe déjà"
    assert len(sub) == NB_LIGNES_TEST, f"{len(sub)} lignes au lieu de {NB_LIGNES_TEST}"
    assert list(sub.columns) == [ID_COL, "prediction"], "il faut exactement 2 colonnes : id, prediction"
    assert not sub.isna().any().any(), "NaN dans la soumission"
    assert sub["prediction"].between(0, 1).all(), "probabilités hors de [0, 1]"
    assert sub[ID_COL].is_unique and sub[ID_COL].is_monotonic_increasing, "id non uniques ou non croissants"
    assert set(sub[ID_COL]) == set(test[ID_COL]), "id différents de ceux du test"
    if not ecrire:
        print(f"Soumission vérifiée mais non écrite (mode rapide) : {commentaire}")
        return None

    sub.to_csv(nom, header=False, index=False)
    # Relecture : pas de header, 2 colonnes, bon nombre de lignes
    relu = pd.read_csv(nom, header=None)
    assert relu.shape == (NB_LIGNES_TEST, 2) and np.issubdtype(relu[0].dtype, np.integer)
    print(f"{nom.name} écrit ({len(sub)} lignes) : {commentaire}")
    print("1re ligne :", open(nom).readline().strip())
    return nom


t0 = time.time()
composants = [(w, m) for w, m in zip(poids, a_melanger) if w > 0] if melange_retenu else [(1.0, meilleur_seul)]
proba_test = np.zeros(len(X_test))
for w, nom in composants:
    t1 = time.time()
    modele = modeles[nom].fit(X, y)
    proba_test += w * modele.predict_proba(X_test)[:, 1]
    etape(f"entraînement final sur tout le train : {nom}", t1)

config = nom_melange if melange_retenu else meilleur_seul
gini_retenu = tableau.loc[tableau["modèle"] == config, "gini_moyen"].iloc[0]
soumettre(proba_test, f"{config}, Gini CV {gini_retenu:.4f}", ecrire=not RAPIDE)
etape("modèle final et soumission", t0)
etape("fin", T_DEBUT)
