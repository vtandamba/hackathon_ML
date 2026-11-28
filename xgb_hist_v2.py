"""
XGBoost (tree_method="hist") - prediction de sinistre, metrique Gini = 2*AUC - 1.

Lancement :  python xgb_hist.py            (version complete)
             python xgb_hist.py --rapide   (verification rapide sur 60 000 lignes)

Sorties :
  resultats_xgb.csv              tableau de toutes les experiences
  figures/xgb_*.png              graphiques pour la presentation
  preds/oof_xgb.csv              predictions hors pli sur le train (pour le melange en equipe)
  preds/test_xgb.csv             predictions sur le test (id, proba)
  [GROUP_ID]_[NUM_SOUMISSION].csv  fichier de soumission (numero entier, exige par le prof)
"""
import os, sys, time, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
warnings.filterwarnings("ignore", category=FutureWarning)
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import TargetEncoder

# ----------------------------------------------------------------- configuration
TRAIN_PATH = "data/train.csv"
TEST_PATH = "data/test.csv"
ID_COL, TARGET = "id", "target"
GROUP_ID = "5"                 # identifiant du groupe
NUM_SOUMISSION = 30            # numero de soumission : entier, jamais utilise par l'equipe
# Colonnes ignorees : ps_calc (bruit : moins bon dans les 3 plis, cf. comparer_variables.py)
# + toute colonne absente du test (ex. variables ajoutees seulement dans le train)
IGNORER_CALC = True
COLS_A_IGNORER = []           # ex. ["nb_manquants"] pour retirer d'autres colonnes
SEED = 42
N_FOLDS_FINAL = 5              # validation croisee du modele final
N_FOLDS_TESTS = 3              # validation croisee des experiences (plus rapide)
TESTS_N = 200_000              # nb de lignes pour les experiences
N_ESSAIS = 15                  # nb de configurations tirees dans la recherche aleatoire
NB_LIGNES_TEST = 148_803
RAPIDE = "--rapide" in sys.argv
if RAPIDE:
    TESTS_N, N_ESSAIS, N_FOLDS_FINAL = 60_000, 3, 3

os.makedirs("figures", exist_ok=True)
os.makedirs("preds", exist_ok=True)
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.0f} s] {msg}", flush=True)


def gini(y, p):
    return 2 * roc_auc_score(y, p) - 1


# ----------------------------------------------------------------- donnees
train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH).sort_values(ID_COL).reset_index(drop=True)
features = [c for c in train.columns if c not in (ID_COL, TARGET) and c in test.columns and c not in COLS_A_IGNORER]
ignorees = [c for c in train.columns if c not in features + [ID_COL, TARGET]]
for df in (train, test):
    df[features] = df[features].replace(-1, np.nan)   # -1 = valeur manquante

calc_cols = [c for c in features if c.startswith("ps_calc")]
sans_calc = [c for c in features if c not in calc_cols]
if IGNORER_CALC:
    ignorees += calc_cols
HAUTE_CARD = [c for c in ["ps_car_11_cat"] if c in features]   # 104 modalites -> target encoding
log(f"train {train.shape}, test {test.shape}, sinistres {train[TARGET].mean():.2%}")
log(f"Colonnes ignorees ({len(ignorees)}) : {ignorees}")

rng = np.random.default_rng(SEED)
idx_tests = rng.choice(len(train), size=min(TESTS_N, len(train)), replace=False)
tr_tests = train.iloc[idx_tests].reset_index(drop=True)


# ----------------------------------------------------------------- validation croisee
PARAMS_BASE = dict(
    tree_method="hist", objective="binary:logistic", eval_metric="auc",
    learning_rate=0.1, max_depth=5, min_child_weight=10, subsample=0.8,
    colsample_bytree=0.8, gamma=1.0, reg_lambda=1.0, reg_alpha=0.0,
    n_estimators=3000, early_stopping_rounds=100, random_state=SEED, n_jobs=-1,
)


def encoder(X_tr, y_tr, X_va, cols_te):
    """Target encoding des colonnes a forte cardinalite, appris sur le pli d'entrainement seulement.
    fit_transform utilise un decoupage interne : un client n'est jamais encode avec sa propre reponse."""
    if not cols_te:
        return X_tr, X_va
    te = TargetEncoder(target_type="binary", random_state=SEED)
    X_tr, X_va = X_tr.copy(), X_va.copy()
    tr_vals = X_tr[cols_te].fillna(-1)
    X_tr[cols_te] = te.fit_transform(tr_vals, y_tr)
    X_va[cols_te] = te.transform(X_va[cols_te].fillna(-1))
    return X_tr, X_va


def cv_xgb(data, cols, params=None, target_enc=False, n_folds=N_FOLDS_TESTS, X_pred=None):
    """Retourne gini moyen, ecart-type, predictions hors pli, nb d'arbres, temps, et
    (si X_pred est donne) la moyenne des predictions des modeles de chaque pli sur X_pred."""
    p = {**PARAMS_BASE, **(params or {})}
    X, y = data[cols], data[TARGET].values
    cols_te = [c for c in HAUTE_CARD if c in cols] if target_enc else []
    oof = np.zeros(len(X))
    pred = np.zeros(len(X_pred)) if X_pred is not None else None
    scores, arbres = [], []
    t = time.time()
    for k, (i_tr, i_va) in enumerate(StratifiedKFold(n_folds, shuffle=True, random_state=SEED).split(X, y)):
        X_tr, X_va = encoder(X.iloc[i_tr], y[i_tr], X.iloc[i_va], cols_te)
        m = xgb.XGBClassifier(**p)
        m.fit(X_tr, y[i_tr], eval_set=[(X_va, y[i_va])], verbose=False)
        oof[i_va] = m.predict_proba(X_va)[:, 1]
        scores.append(gini(y[i_va], oof[i_va]))
        arbres.append(m.best_iteration + 1)
        if X_pred is not None:
            _, X_p = encoder(X.iloc[i_tr], y[i_tr], X_pred[cols], cols_te)
            pred += m.predict_proba(X_p)[:, 1] / n_folds
    return np.mean(scores), np.std(scores), oof, int(np.mean(arbres)), time.time() - t, pred


resultats = []


def experience(nom, hypothese, cols, params=None, target_enc=False):
    g, sd, _, n_arbres, t, _ = cv_xgb(tr_tests, cols, params, target_enc)
    resultats.append(dict(experience=nom, hypothese=hypothese, nb_variables=len(cols),
                          target_encoding=target_enc, gini=round(g, 4), ecart_type=round(sd, 4),
                          nb_arbres=n_arbres, temps_s=round(t, 1), **(params or {})))
    log(f"{nom:42s} Gini = {g:.4f} +/- {sd:.4f}  ({n_arbres} arbres, {t:.0f} s)")
    return g


# ----------------------------------------------------------------- experiences
log(f"Experiences sur {len(tr_tests)} lignes, {N_FOLDS_TESTS} plis")
if not IGNORER_CALC:
    experience("E1 reference (toutes variables)", "point de depart", features)
experience("E2 sans ps_calc", "les ps_calc sont du bruit", sans_calc)
experience("E3 sans ps_calc + target encoding", "ps_car_11_cat (104 modalites) fait sur-apprendre", sans_calc, target_enc=True)

# E4 : selection par variable aleatoire (methode proposee par le prof)
# On ajoute 3 colonnes de bruit ; toute variable moins importante que le bruit est retiree.
bruit = [f"bruit_{i}" for i in range(3)]
tmp = tr_tests.copy()
for b in bruit:
    tmp[b] = rng.random(len(tmp))
X_tr_b, _ = encoder(tmp[sans_calc + bruit], tmp[TARGET].values, tmp[sans_calc + bruit].iloc[:5], HAUTE_CARD)
m_b = xgb.XGBClassifier(**{**PARAMS_BASE, "n_estimators": 300, "early_stopping_rounds": None})
m_b.fit(X_tr_b, tmp[TARGET])
gain = pd.Series(m_b.get_booster().get_score(importance_type="gain")).reindex(sans_calc + bruit).fillna(0)
seuil = gain[bruit].max()
cols_sel = [c for c in sans_calc if gain[c] > seuil]
retirees = [c for c in sans_calc if c not in cols_sel]
log(f"Selection par le bruit : seuil = {seuil:.2f}, variables retirees : {retirees}")

g_imp = gain.sort_values()
plt.figure(figsize=(8, 0.22 * len(g_imp) + 1))
plt.barh(g_imp.index, g_imp.values, color=["tab:red" if c in bruit else "tab:blue" for c in g_imp.index])
plt.axvline(seuil, color="tab:red", ls="--", label="importance du bruit")
plt.xlabel("importance (gain)"); plt.title("Importance des variables comparee a du bruit aleatoire")
plt.legend(); plt.tight_layout(); plt.savefig("figures/xgb_importance_bruit.png", dpi=120); plt.close()
experience("E4 selection par variable aleatoire", "les variables moins utiles que le bruit sont inutiles",
           cols_sel, target_enc=True)

# Meilleur jeu de variables pour la suite
df_res = pd.DataFrame(resultats)
choix = {"E2 sans ps_calc": (sans_calc, False), "E3 sans ps_calc + target encoding": (sans_calc, True),
         "E4 selection par variable aleatoire": (cols_sel, True), "E1 reference (toutes variables)": (features, False)}
meilleure = df_res.loc[df_res["gini"].idxmax(), "experience"]
COLS, TE = choix[meilleure]
log(f"Jeu de variables retenu : {meilleure} ({len(COLS)} variables, target encoding = {TE})")

# E5 : recherche aleatoire d'hyperparametres (learning_rate eleve pour aller vite, early stopping)
espace = dict(max_depth=[3, 4, 5, 6, 7], min_child_weight=[1, 5, 10, 20, 50, 100],
              subsample=[0.6, 0.7, 0.8, 0.9, 1.0], colsample_bytree=[0.4, 0.5, 0.6, 0.7, 0.8, 1.0],
              gamma=[0, 0.5, 1, 2, 5], reg_lambda=[0.1, 1, 5, 10, 20], reg_alpha=[0, 0.1, 1, 5])
for i in range(N_ESSAIS):
    essai = {k: v[rng.integers(len(v))] for k, v in espace.items()}
    essai = {k: (float(v) if isinstance(v, (np.floating, float)) else int(v)) for k, v in essai.items()}
    experience(f"E5 recherche aleatoire #{i + 1}", "reglage des hyperparametres", COLS, essai, TE)

df_res = pd.DataFrame(resultats)
df_res.to_csv("resultats_xgb.csv", index=False)
recherche = df_res[df_res["experience"].str.startswith("E5")]
best = recherche.loc[recherche["gini"].idxmax()]
BEST = {k: (int(best[k]) if k in ("max_depth", "min_child_weight") else float(best[k])) for k in espace}
log(f"Meilleurs hyperparametres : {BEST} (Gini {best['gini']:.4f} +/- {best['ecart_type']:.4f})")

# Tendance de chaque hyperparametre
fig, axes = plt.subplots(1, len(espace), figsize=(3.2 * len(espace), 3), sharey=True)
for ax, k in zip(axes, espace):
    ax.scatter(recherche[k], recherche["gini"]); ax.set_xlabel(k)
axes[0].set_ylabel("Gini CV")
plt.suptitle("Gini selon chaque hyperparametre (recherche aleatoire)"); plt.tight_layout()
plt.savefig("figures/xgb_hyperparametres.png", dpi=120); plt.close()

# Pareto : Gini vs temps
r = df_res.sort_values("temps_s")
front = r[r["gini"] > r["gini"].cummax().shift(fill_value=-1)]
plt.scatter(r["temps_s"], r["gini"], alpha=0.6, label="experiences")
plt.step(front["temps_s"], front["gini"], where="post", color="red", label="front de Pareto")
plt.xlabel("temps de la validation croisee (s)"); plt.ylabel("Gini CV"); plt.legend()
plt.title("Performance vs temps de calcul"); plt.tight_layout(); plt.savefig("figures/xgb_pareto.png", dpi=120); plt.close()

# ----------------------------------------------------------------- modele final
# Learning rate plus petit + plus d'arbres : en general un peu meilleur, plus lent.
LR_FINAL = 0.1 if RAPIDE else 0.03
log(f"Modele final : {N_FOLDS_FINAL} plis sur tout le train, learning_rate = {LR_FINAL}")
g, sd, oof, n_arbres, t, pred_test = cv_xgb(train, COLS, {**BEST, "learning_rate": LR_FINAL}, TE,
                                            n_folds=N_FOLDS_FINAL, X_pred=test)
log(f"FINAL Gini = {g:.4f} +/- {sd:.4f} | hors pli global = {gini(train[TARGET], oof):.4f} | {n_arbres} arbres")
resultats.append(dict(experience="FINAL", hypothese="meilleure config, lr bas, train complet",
                      nb_variables=len(COLS), target_encoding=TE, gini=round(g, 4), ecart_type=round(sd, 4),
                      nb_arbres=n_arbres, temps_s=round(t, 1), **{**BEST, "learning_rate": LR_FINAL}))
pd.DataFrame(resultats).to_csv("resultats_xgb.csv", index=False)

# Predictions sauvegardees pour le melange en equipe (meme ordre : train tel quel, test trie par id)
pd.DataFrame({ID_COL: train[ID_COL], "oof_xgb": oof}).to_csv("preds/oof_xgb.csv", index=False)
pd.DataFrame({ID_COL: test[ID_COL], "test_xgb": pred_test}).to_csv("preds/test_xgb.csv", index=False)

# ----------------------------------------------------------------- soumission
sub = pd.DataFrame({ID_COL: test[ID_COL], "prediction": pred_test}).sort_values(ID_COL)
assert len(sub) == NB_LIGNES_TEST or RAPIDE, f"{len(sub)} lignes au lieu de {NB_LIGNES_TEST}"
assert sub["prediction"].between(0, 1).all() and not sub["prediction"].isna().any()
assert sub[ID_COL].is_unique and sub[ID_COL].is_monotonic_increasing
nom = f"{5}_{100}.csv"
assert not os.path.exists(nom), f"{nom} existe deja : changer NUM_SOUMISSION"
sub.to_csv(nom, header=False, index=False)
log(f"Soumission ecrite : {nom} ({len(sub)} lignes)")
print("\nRecapitulatif :")
print(pd.DataFrame(resultats)[["experience", "nb_variables", "target_encoding", "gini", "ecart_type", "nb_arbres", "temps_s"]]
      .sort_values("gini", ascending=False).to_string(index=False))