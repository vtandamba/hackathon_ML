# 🚗 Hackathon — Prédire si un assuré déclare un sinistre

**Le problème :** classification binaire (`target` = 1 : sinistre, 0 : pas de sinistre), mais on rend une **probabilité**.
**Le score :** Gini = 2 × AUC − 1 (0 = hasard, 1 = parfait).
**La note :** Baseline /3 · Compétition /4 · **Présentation /13** → l'analyse compte plus que le score.

**Mode d'emploi :** modifie la cellule ⚙️ CONFIG, puis lance les cellules **dans l'ordre**. Les sections marquées ⏱️ sont plus longues.

Légende : 🧒 explication simple · 🎓 phrase pour la présentation · ✏️ à noter dans le tableau d'expériences.

| Étape | Quand |
|---|---|
| 1-3 : charger, explorer | avant 10h30 |
| 4 : **première soumission** (baseline) | **avant 11h** |
| 5-8 : expériences, ROC, recherche d'hyperparamètres | 11h → 15h |
| 9 : soumission finale | **avant 15h30** |

## 1. ⚙️ CONFIG


```python
TRAIN_PATH = "train.csv"     # chemin du fichier d'entraînement
TEST_PATH  = "test.csv"      # chemin du fichier de test (sans target)
ID_COL     = "id"            # nom de la colonne identifiant
TARGET     = "target"        # nom de la colonne à prédire
GROUP_ID   = "X"             # ← votre identifiant de groupe (pour le nom du fichier)
MISSING_CODE = -1            # code des valeurs manquantes (hypothèse à vérifier en 3.2)
SAMPLE_N   = 100_000         # nb de lignes pour les expériences (rapide). Le modèle final utilise tout.
RANDOM_STATE = 42
```

## 2. Chargement


```python
import os, time, warnings
import numpy as np, pandas as pd, matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import roc_auc_score, roc_curve
from scipy.stats import loguniform, randint

def gini(y_true, proba):
    # 🧒 Le score du prof : 0 = hasard, 1 = parfait, négatif = pire que le hasard
    return 2 * roc_auc_score(y_true, proba) - 1

t0 = time.time()
train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)
print(f"Chargé en {time.time()-t0:.0f} s | train {train.shape} | test {test.shape}")
train.head()
```

## 3. Exploration (la partie « Analyse approfondie » /4)

### 3.1 La cible : les sinistres sont-ils rares ?


```python
taux = train[TARGET].mean()
print(f"Part de sinistres : {taux:.2%}  ({train[TARGET].sum():,} sur {len(train):,})")
print(f"⚠️ Un modèle qui dit toujours 0 aurait {1-taux:.1%} d'accuracy... et un Gini de 0.")
train[TARGET].value_counts().plot(kind="bar", title="Répartition de la cible"); plt.show()
```

🧒 Si 96 enfants sur 100 n'ont **pas** d'accident, dire « personne n'aura d'accident » donne 96 % de bonnes réponses, mais ça ne sert à rien. C'est pour ça que le prof utilise l'**AUC / Gini** : il mesure si le modèle **classe** bien les assurés, en mettant les plus risqués en haut de la liste.

🧒 **AUC** = si je prends au hasard un assuré **avec** sinistre et un **sans**, quelle est la chance que le modèle donne une probabilité plus haute au premier ? 0,5 = pile ou face, 1 = toujours.

> 🎓 *« Les sinistres ne représentent que X % des assurés : l'accuracy n'a donc pas de sens ici. On optimise l'AUC, directement liée au Gini (Gini = 2 × AUC − 1). »*

### 3.2 Les familles de variables (déduites des noms) et les manquants


```python
features = [c for c in train.columns if c not in (ID_COL, TARGET)]
bin_cols = [c for c in features if c.endswith("_bin")]
cat_cols = [c for c in features if c.endswith("_cat")]
num_cols = [c for c in features if c not in bin_cols + cat_cols]
print(f"{len(features)} variables : {len(bin_cols)} binaires (_bin), {len(cat_cols)} catégorielles (_cat), {len(num_cols)} numériques")

# Familles = le 2e morceau du nom (ex. ps_ind_01 → ind)
famille = {c: c.split("_")[1] if c.count("_") >= 2 else "autre" for c in features}
print("\nNb de variables par famille :", pd.Series(famille).value_counts().to_dict())

# Hypothèse : MISSING_CODE (-1) = valeur manquante
nb_code = (train[features] == MISSING_CODE).sum()
nb_nan = train[features].isna().sum()
manq = pd.DataFrame({"nb_-1": nb_code, "pct_-1": (nb_code / len(train) * 100).round(2), "nb_NaN": nb_nan})
manq = manq[(manq["nb_-1"] > 0) | (manq["nb_NaN"] > 0)].sort_values("pct_-1", ascending=False)
manq
```

🧒 Les noms de colonnes sont nos seules métadonnées (le prof l'a dit). Le suffixe nous dit **comment traiter** chaque colonne :
- `_bin` → déjà 0/1, rien à faire
- `_cat` → des **codes** de catégorie : le chiffre 3 n'est pas « plus grand » que 2 → à encoder
- le reste → des nombres

✏️ Si `-1` n'apparaît que dans certaines colonnes et jamais comme valeur « normale », l'hypothèse « -1 = manquant » est crédible.

> 🎓 *« Sans métadonnées, on a déduit le type des variables de leur suffixe, et on a vérifié que -1 se comporte comme un code de valeur manquante : il n'apparaît que dans N colonnes. »*


```python
# Les manquants sont-ils "informatifs" ? (taux de sinistre quand la valeur manque vs quand elle est présente)
lignes = []
for c in manq.index[:12]:
    m = train[c] == MISSING_CODE
    if m.sum() > 100:
        lignes.append({"variable": c, "pct_manquant": round(m.mean()*100, 1),
                       "taux_sinistre_si_manquant": round(train.loc[m, TARGET].mean()*100, 2),
                       "taux_sinistre_si_present": round(train.loc[~m, TARGET].mean()*100, 2)})
pd.DataFrame(lignes)
```

🧒 Si les gens dont la case est **vide** ont beaucoup plus (ou moins) de sinistres, alors **le fait que ce soit vide est un indice** en soi. Dans ce cas on peut ajouter une colonne « est manquant » (`add_indicator=True` dans l'imputeur).

✏️ Note les variables où le manquant change le taux de sinistre.

**Remplacer -1 par une vraie case vide (NaN)** pour que les outils le comprennent :


```python
for df_ in (train, test):
    df_[features] = df_[features].replace(MISSING_CODE, np.nan)
print("Après remplacement, % de NaN max :", round(train[features].isna().mean().max()*100, 1), "%")

# Colonnes presque vides (> 60 % manquants) : candidates à la suppression
trop_vides = [c for c in features if train[c].isna().mean() > 0.60]
print("Colonnes > 60 % manquantes :", trop_vides)
```

### 3.3 Quelles variables sont utiles ? (Gini de chaque variable toute seule)

🧒 On note chaque variable **toute seule**, comme si c'était un mini-modèle : si elle vaut un Gini proche de 0, elle ne distingue pas les assurés à risque. C'est une analyse simple, rapide et **très visuelle** pour la présentation.


```python
res_var = []
y_all = train[TARGET]
for c in features:
    x = train[c].fillna(train[c].median())
    g = gini(y_all, x)
    res_var.append({"variable": c, "famille": famille[c], "gini_seul": abs(g)})
res_var = pd.DataFrame(res_var).sort_values("gini_seul", ascending=False)

plt.figure(figsize=(10, 0.22 * len(res_var) + 1))
couleurs = res_var["famille"].astype("category").cat.codes
plt.barh(res_var["variable"], res_var["gini_seul"], color=plt.cm.tab10(couleurs))
plt.gca().invert_yaxis(); plt.xlabel("|Gini| de la variable seule"); plt.title("Pouvoir prédictif de chaque variable seule (couleur = famille)")
plt.show()
print(res_var.groupby("famille")["gini_seul"].agg(["mean", "max", "count"]).round(4).sort_values("mean", ascending=False))
```

✏️ **À regarder :** une famille entière a-t-elle un Gini presque nul ? Si oui, c'est une **hypothèse de sélection de variables** à tester en 5 (entraîner avec et sans cette famille).

⚠️ Une variable seule faible peut quand même aider **combinée** à d'autres : c'est pour ça qu'on **teste** la suppression au lieu de la décider.

> 🎓 *« La famille X a un Gini univarié quasi nul. Hypothèse : ces variables sont du bruit. Test : on entraîne avec et sans. Résultat : … »*


```python
# Taux de sinistre par catégorie pour les variables catégorielles les plus prédictives
top_cat = [v for v in res_var["variable"] if v in cat_cols][:4]
fig, axes = plt.subplots(1, len(top_cat), figsize=(4.5*len(top_cat), 3.5), squeeze=False)
for ax, c in zip(axes[0], top_cat):
    t = train.groupby(train[c].fillna(-1))[TARGET].agg(["mean", "count"])
    t = t[t["count"] > 200]
    ax.bar(t.index.astype(str), t["mean"] * 100); ax.axhline(taux * 100, color="red", ls="--", label="moyenne")
    ax.set_title(c); ax.set_ylabel("% sinistres"); ax.tick_params(axis="x", rotation=90)
axes[0][0].legend(); plt.tight_layout(); plt.show()
```

### 3.4 Corrélations (redondances)


```python
corr = train[num_cols + bin_cols].corr()
plt.figure(figsize=(10, 8)); plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1); plt.colorbar()
plt.xticks(range(len(corr)), corr.columns, rotation=90, fontsize=6); plt.yticks(range(len(corr)), corr.columns, fontsize=6)
plt.title("Corrélations entre variables"); plt.show()
paires = corr.where(np.triu(np.ones(corr.shape, bool), 1)).stack().sort_values(key=abs, ascending=False)
print("Paires les plus corrélées :\n", paires.head(8).round(2))
```

## 4. 🚀 Première soumission (baseline) — AVANT 11h

🧒 On fait **vite** un modèle correct pour sécuriser les 3 points de baseline et vérifier que le format du fichier est accepté. On améliorera ensuite.

**La fonction `soumettre`** vérifie toutes les règles du prof avant d'écrire le fichier : 148 803 lignes, 2 colonnes, id croissants, **pas de header**, probabilités entre 0 et 1, nom unique.


```python
NB_LIGNES_ATTENDU = 148_803
num_soumission = 0

def soumettre(proba, commentaire=""):
    global num_soumission
    num_soumission += 1
    sub = pd.DataFrame({ID_COL: test[ID_COL].values, "prediction": np.asarray(proba, dtype=float)})
    sub = sub.sort_values(ID_COL)                                         # id en ordre croissant
    assert len(sub) == NB_LIGNES_ATTENDU, f"❌ {len(sub)} lignes au lieu de {NB_LIGNES_ATTENDU}"
    assert sub["prediction"].between(0, 1).all(), "❌ des probabilités hors de [0, 1]"
    assert not sub["prediction"].isna().any(), "❌ des NaN dans les prédictions"
    assert sub[ID_COL].is_unique, "❌ des id en double"
    nom = f"{GROUP_ID}_{num_soumission}_{time.strftime('%H%M%S')}.csv"   # nom unique à chaque fois
    while os.path.exists(nom):
        num_soumission += 1; nom = f"{GROUP_ID}_{num_soumission}_{time.strftime('%H%M%S')}.csv"
    sub.to_csv(nom, header=False, index=False)                            # PAS de header
    print(f"✅ {nom} écrit ({len(sub)} lignes) — {commentaire}")
    print(open(nom).readline().strip(), "← 1re ligne : doit être 'id,probabilité'")
    return nom

# Données : X = indices, y = réponse
X_full, y_full = train[features], train[TARGET]
X_test = test[features]

# Échantillon pour les expériences (même proportion de sinistres grâce à stratify)
X_s, _, y_s, _ = train_test_split(X_full, y_full, train_size=min(SAMPLE_N, len(train) - 1),
                                  stratify=y_full, random_state=RANDOM_STATE)
# Un jeu de validation interne pour tracer les ROC (le vrai test est chez le prof)
X_tr, X_val, y_tr, y_val = train_test_split(X_s, y_s, test_size=0.25, stratify=y_s, random_state=RANDOM_STATE)
print("Échantillon d'expérience :", X_s.shape, "| train", X_tr.shape, "| validation", X_val.shape)

# Baseline rapide : Gradient Boosting par défaut (gère tout seul les NaN)
t0 = time.time()
base = HistGradientBoostingClassifier(random_state=RANDOM_STATE).fit(X_tr, y_tr)
print(f"Gini validation baseline : {gini(y_val, base.predict_proba(X_val)[:, 1]):.4f}  ({time.time()-t0:.0f} s)")
```


```python
# ⬇️ Écrit le fichier de la 1re soumission (à déposer sur UTbox)
fichier_1 = soumettre(base.predict_proba(X_test)[:, 1], "baseline HistGradientBoosting par défaut, échantillon")
```

⚠️ **Vérifie sur le leaderboard que ce fichier a été accepté** avant de continuer. S'il est refusé, c'est un problème de format : mieux vaut le découvrir à 10h qu'à 15h55.

🧒 **Pourquoi `predict_proba(...)[:, 1]` ?** `predict` répond 0 ou 1 ; `predict_proba` donne la **probabilité** de chaque classe. `[:, 1]` garde la colonne de la classe **positive** (sinistre), comme le demande le prof.

## 5. Le tableau d'expériences ✏️ (ta meilleure arme pour la présentation)

🧒 Chaque essai = une ligne : **ce qu'on pensait**, **ce qu'on a changé**, **le résultat**, **ce qu'on en conclut**. Même un essai raté est une information.


```python
journal = []
def noter(nom, hypothese, modif, g, temps_s, conclusion=""):
    journal.append({"expérience": nom, "hypothèse": hypothese, "modification": modif,
                    "gini_val": round(g, 4), "temps_s": round(temps_s, 1), "conclusion": conclusion})
    return pd.DataFrame(journal)

def evaluer(modele, cols=None):
    cols = cols or features
    t0 = time.time()
    modele.fit(X_tr[cols], y_tr)
    p = modele.predict_proba(X_val[cols])[:, 1]
    return gini(y_val, p), time.time() - t0, p

probas_val = {}   # on garde les probabilités pour tracer les ROC
```

### 5.1 Comparer des familles de modèles

| Modèle | 🧒 L'idée | Prétraitement nécessaire |
|---|---|---|
| Dummy | répond toujours la même chose | aucun (Gini = 0 : le niveau du hasard) |
| Régression logistique | une formule simple : chaque variable pousse le risque vers le haut ou le bas | remplir les trous, mettre à l'échelle, **one-hot** pour les `_cat` |
| Random Forest | plein d'arbres qui votent | remplir les trous |
| HistGradientBoosting | des petits arbres en file, chacun corrige les erreurs du précédent | **aucun** : gère seul les NaN et les catégories |

🧒 **One-hot** : la catégorie « couleur = 3 » devient une colonne « couleur_3 = 1 ». Sinon la régression croirait que la catégorie 3 vaut « 3 fois » la catégorie 1.


```python
# Prétraitement pour la régression logistique
prep_lin = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler())]), num_cols + bin_cols),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                      ("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=50))]), cat_cols),
])
cat_mask = [c in cat_cols for c in features]   # dit au Gradient Boosting quelles colonnes sont des catégories

modeles = {
    "Dummy": DummyClassifier(strategy="prior"),
    "Régression logistique": Pipeline([("prep", prep_lin), ("model", LogisticRegression(max_iter=1000, C=0.1))]),
    "Random Forest": Pipeline([("imp", SimpleImputer(strategy="median")),
                               ("model", RandomForestClassifier(n_estimators=200, min_samples_leaf=50, n_jobs=-1, random_state=RANDOM_STATE))]),
    "HistGB (catégories natives)": HistGradientBoostingClassifier(categorical_features=cat_mask, random_state=RANDOM_STATE),
}
for nom, m in modeles.items():
    g, t, p = evaluer(m)
    probas_val[nom] = p
    print(f"{nom:30s} Gini = {g:.4f}   ({t:.1f} s)")
    noter(nom, "comparer les familles de modèles", nom, g, t)
pd.DataFrame(journal)
```

⚠️ Sur un échantillon de validation, les Gini bougent un peu selon le tirage. **Un écart de moins de ~0,005 n'est pas une vraie différence** : vérifie avec la validation croisée en 5.3 avant de conclure.

> 🎓 *« Le Gradient Boosting est en tête. La régression logistique, beaucoup plus simple et interprétable, est à X points : … »*

### 5.2 Tester des hypothèses de prétraitement / sélection de variables
Change ou ajoute des lignes selon **tes** observations de la partie 3.


```python
hgb = lambda cols: HistGradientBoostingClassifier(categorical_features=[c in cat_cols for c in cols], random_state=RANDOM_STATE)

# Hypothèse A : la famille au Gini univarié le plus faible est du bruit → on l'enlève
famille_faible = res_var.groupby("famille")["gini_seul"].mean().idxmin()
sans_famille = [c for c in features if famille[c] != famille_faible]
g, t, p = evaluer(hgb(sans_famille), sans_famille); probas_val[f"HistGB sans '{famille_faible}'"] = p
noter(f"HistGB sans famille '{famille_faible}'", f"la famille '{famille_faible}' (Gini seul ≈ 0) est du bruit",
      f"suppression de {len(features)-len(sans_famille)} variables", g, t)

# Hypothèse B : les colonnes très vides n'apportent rien
if trop_vides:
    sans_vides = [c for c in features if c not in trop_vides]
    g, t, _ = evaluer(hgb(sans_vides), sans_vides)
    noter("HistGB sans colonnes > 60 % vides", "trop de manquants = peu d'information", f"suppression de {trop_vides}", g, t)

# Hypothèse C : traiter les _cat comme des nombres (au lieu de catégories) change-t-il quelque chose ?
g, t, _ = evaluer(HistGradientBoostingClassifier(random_state=RANDOM_STATE))
noter("HistGB _cat traitées comme nombres", "l'encodage des catégories compte", "pas de categorical_features", g, t)

pd.DataFrame(journal)
```

✏️ Écris une conclusion pour chaque ligne, par ex. : *« Enlever la famille calc ne fait pas baisser le Gini (+0,001) : ces 20 variables n'apportent rien. On les retire : modèle plus simple et plus rapide. »*

🧒 **Moins de variables pour le même score = mieux** : plus rapide, moins de risque d'apprendre du bruit, plus facile à expliquer.

### 5.3 Courbes ROC (le prof les a citées explicitement)

🧒 La **courbe ROC** montre, pour chaque seuil possible : en bas à gauche on ne déclare personne « à risque », en haut à droite tout le monde. Plus la courbe **monte vite vers le coin en haut à gauche**, mieux le modèle trie. La diagonale = le hasard. **AUC = l'aire sous la courbe.**


```python
plt.figure(figsize=(6.5, 6))
for nom, p in probas_val.items():
    fpr, tpr, _ = roc_curve(y_val, p)
    plt.plot(fpr, tpr, label=f"{nom} (Gini {gini(y_val, p):.3f})")
plt.plot([0, 1], [0, 1], "k--", label="hasard (Gini 0)")
plt.xlabel("Taux de faux positifs (bons conducteurs signalés à tort)")
plt.ylabel("Taux de vrais positifs (sinistres détectés)")
plt.title("Courbes ROC (validation interne)"); plt.legend(fontsize=8); plt.show()
```

✏️ **Comment commenter :**
- Les courbes sont-elles **proches** ? → les modèles se valent, choisis le plus simple/rapide.
- Une courbe **domine-t-elle partout** ? → modèle meilleur quel que soit le seuil.
- Courbe pas très loin de la diagonale → le problème est **difficile** (c'est normal pour l'assurance : beaucoup de hasard dans les accidents).

> 🎓 *« Avec 20 % de faux positifs, notre modèle détecte X % des sinistres, contre 20 % pour un tirage au hasard. »* (lis ce point sur la courbe)

## 6. ⏱️ Recherche d'hyperparamètres (RandomizedSearchCV)

🧒 On laisse l'ordinateur essayer des réglages tirés au hasard, chacun noté par **validation croisée à 3 plis** (3 contrôles au lieu d'un). Sur l'échantillon, pour que ça reste rapide.

| Réglage | 🧒 Ce qu'il change |
|---|---|
| `learning_rate` | la taille des corrections à chaque petit arbre (petit = prudent mais il en faut plus) |
| `max_iter` | le nombre de petits arbres |
| `max_leaf_nodes` / `max_depth` | la complexité de chaque arbre |
| `min_samples_leaf` | nb minimum d'assurés par feuille (gros = moins de par-cœur) |
| `l2_regularization` | freine les arbres trop sûrs d'eux |


```python
COLS_RETENUES = features   # ✏️ remplace par sans_famille si l'hypothèse A est validée

N_ITER = 20   # baisse à 10 si c'est trop long
param_dist = {
    "learning_rate": loguniform(0.02, 0.2),
    "max_iter": randint(100, 600),
    "max_leaf_nodes": randint(15, 64),
    "min_samples_leaf": randint(20, 400),
    "l2_regularization": loguniform(1e-3, 10),
}
search = RandomizedSearchCV(
    hgb(COLS_RETENUES), param_dist, n_iter=N_ITER, scoring="roc_auc",
    cv=StratifiedKFold(3, shuffle=True, random_state=RANDOM_STATE),
    n_jobs=-1, random_state=RANDOM_STATE, verbose=1, return_train_score=True,
)
t0 = time.time(); search.fit(X_s[COLS_RETENUES], y_s)
print(f"⏱️ {time.time()-t0:.0f} s | meilleur Gini CV : {2*search.best_score_-1:.4f}")
print("Meilleurs réglages :", search.best_params_)

res = pd.DataFrame(search.cv_results_)
res["gini_cv"] = 2 * res["mean_test_score"] - 1
res["gini_std"] = 2 * res["std_test_score"]
res["gini_train"] = 2 * res["mean_train_score"] - 1
cols_aff = ["rank_test_score", "gini_cv", "gini_std", "gini_train", "mean_fit_time"] + [c for c in res if c.startswith("param_")]
res.sort_values("rank_test_score")[cols_aff].head(10)
```

✏️ **Analyse façon prof :**
1. Le 1er et le 2e sont-ils séparés par **plus** que `gini_std` ? Sinon : égalité.
2. Qu'ont en commun les meilleurs (petit `learning_rate` ? beaucoup d'arbres ?) → **c'est ça qui compte**.
3. `gini_train` beaucoup plus haut que `gini_cv` → **sur-apprentissage** (le modèle apprend par cœur).


```python
# Tendance de chaque hyperparamètre
hp = [c for c in res if c.startswith("param_")]
fig, axes = plt.subplots(1, len(hp), figsize=(4 * len(hp), 3.3), squeeze=False)
for ax, c in zip(axes[0], hp):
    ax.scatter(res[c].astype(float), res["gini_cv"]); ax.set_xlabel(c.replace("param_", "")); ax.set_ylabel("Gini CV")
    if c in ("param_learning_rate", "param_l2_regularization"): ax.set_xscale("log")
plt.tight_layout(); plt.show()

# Front de Pareto : Gini vs temps
r = res.sort_values("mean_fit_time")
r["pareto"] = r["gini_cv"] > r["gini_cv"].cummax().shift(fill_value=-np.inf)
plt.scatter(r["mean_fit_time"], r["gini_cv"], alpha=0.5, label="essais")
f = r[r["pareto"]]; plt.step(f["mean_fit_time"], f["gini_cv"], where="post", color="red", label="front de Pareto")
plt.xlabel("temps d'entraînement (s)"); plt.ylabel("Gini CV"); plt.title("Performance vs coût"); plt.legend(); plt.show()
```

🧒 Plateau = augmenter ce réglage ne sert plus à rien. Meilleur point collé au bord = élargir la plage et relancer. Nuage plat = ce réglage ne compte pas.

> 🎓 *« Le front de Pareto montre qu'on atteint X de Gini en Y s ; les configurations plus lentes n'apportent que +0,00Z. »*

## 7. Importance des variables du modèle retenu


```python
from sklearn.inspection import permutation_importance
best = search.best_estimator_
perm = permutation_importance(best, X_val[COLS_RETENUES], y_val, scoring="roc_auc", n_repeats=3,
                              random_state=RANDOM_STATE, n_jobs=-1)
imp = pd.Series(perm.importances_mean, index=COLS_RETENUES).sort_values(ascending=False).head(20)[::-1]
imp.plot(kind="barh", figsize=(7, 6), title="Top 20 des variables (baisse d'AUC si on les mélange)"); plt.show()
```

🧒 On **mélange** une colonne et on regarde de combien l'AUC baisse : grosse baisse = variable importante.

✏️ Compare avec le Gini univarié de la partie 3.3 : les mêmes variables ressortent-elles ?

## 8. ⏱️ Modèle final sur toutes les données → soumission finale (avant 15h30)

🧒 On reprend **les meilleurs réglages** et on entraîne sur **les 446 000 lignes** : plus d'exemples = un modèle un peu meilleur.


```python
t0 = time.time()
final = hgb(COLS_RETENUES).set_params(**search.best_params_)
final.fit(X_full[COLS_RETENUES], y_full)
print(f"Modèle final entraîné en {time.time()-t0:.0f} s")
fichier_final = soumettre(final.predict_proba(X_test[COLS_RETENUES])[:, 1],
                          f"HistGB réglé, {len(COLS_RETENUES)} variables, toutes les lignes")
```

⚠️ Le leaderboard est calculé sur le **vrai test** : ton Gini là-bas peut être un peu différent de ta validation. C'est normal. Ne fais **pas** 30 soumissions au hasard pour gratter des millièmes : le prof valorise la démarche, pas le *leaderboard chasing*.

## 9. Le tableau d'expériences final + plan de la présentation


```python
noter("HistGB réglé (RandomizedSearchCV)", "de meilleurs hyperparamètres améliorent le Gini",
      str(search.best_params_), 2 * search.best_score_ - 1, res["mean_fit_time"].min(), "Gini en CV 3 plis")
pd.DataFrame(journal)
```

### Plan de la présentation (≈ 10-15 min, pas de code qui défile)

1. **Le problème** (1 min) : prédire un sinistre, cible rare (X %), d'où l'AUC/Gini et pas l'accuracy.
2. **Les données sans métadonnées** (2 min) : déduction des types par suffixe, -1 = manquant (preuve), graphique du Gini par variable/famille.
3. **Nos hypothèses** (1 min) : bruit dans une famille, manquants informatifs, encodage des catégories.
4. **Prétraitement** (1 min) : un schéma de la pipeline (imputation → encodage → modèle), et pourquoi le Gradient Boosting n'en a presque pas besoin.
5. **Modèles comparés** (2 min) : courbes ROC + tableau Gini/temps.
6. **Hyperparamètres** (2 min) : ce qu'on a testé, pourquoi ces plages, tendances, Pareto.
7. **Tableau d'expériences** (2 min) : ce qui a marché, ce qui n'a rien changé et ce qu'on en a appris.
8. **Choix final et limites** (1 min) : modèle retenu, score leaderboard, ce qu'on ferait avec plus de temps.
9. **Travail d'équipe** (30 s) : qui a fait quoi (Notion).
