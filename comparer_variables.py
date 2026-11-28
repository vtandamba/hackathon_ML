"""Compare plusieurs jeux de variables avec les meilleurs reglages XGBoost (train complet, 3 plis).
Lancement : python comparer_variables.py        (~6-8 min)"""
import time, warnings
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import TargetEncoder
warnings.filterwarnings("ignore")

TRAIN_PATH = "data/train.csv"
df = pd.read_csv(TRAIN_PATH)
feats = [c for c in df.columns if c not in ("id", "target")]
df[feats] = df[feats].replace(-1, np.nan)
y = df["target"].values

# Meilleurs reglages trouves par xgb_hist.py (learning_rate 0.1 pour aller vite)
P = dict(tree_method="hist", eval_metric="auc", learning_rate=0.1, max_depth=3, min_child_weight=100,
         subsample=0.7, colsample_bytree=0.5, gamma=0.5, reg_lambda=0.1, reg_alpha=1.0,
         n_estimators=3000, early_stopping_rounds=100, random_state=42, n_jobs=-1)

def cv(cols):
    X, scores, t = df[cols], [], time.time()
    te_cols = [c for c in ["ps_car_11_cat"] if c in cols]
    for tr, va in StratifiedKFold(3, shuffle=True, random_state=42).split(X, y):
        Xtr, Xva = X.iloc[tr].copy(), X.iloc[va].copy()
        if te_cols:
            enc = TargetEncoder(target_type="binary", random_state=42)
            Xtr[te_cols] = enc.fit_transform(Xtr[te_cols].fillna(-1), y[tr])
            Xva[te_cols] = enc.transform(Xva[te_cols].fillna(-1))
        m = xgb.XGBClassifier(**P).fit(Xtr, y[tr], eval_set=[(Xva, y[va])], verbose=False)
        scores.append(2 * roc_auc_score(y[va], m.predict_proba(Xva)[:, 1]) - 1)
    return np.array(scores), time.time() - t

calc = [c for c in feats if c.startswith("ps_calc")]
ind_10_13 = [c for c in ["ps_ind_10_bin", "ps_ind_11_bin", "ps_ind_12_bin", "ps_ind_13_bin"] if c in feats]
sans_calc = [c for c in feats if c not in calc]
jeux = {
    "1 sans ps_calc (reference)": sans_calc,
    "2 toutes les variables (avec ps_calc)": feats,
    "3 sans ps_calc ni ps_ind_10 a 13": [c for c in sans_calc if c not in ind_10_13],
}
res = {}
for nom, cols in jeux.items():
    s, t = cv(cols)
    res[nom] = s
    print(f"{nom:40s} {len(cols):2d} variables  Gini = {s.mean():.4f} +/- {s.std():.4f}  ({t:.0f} s)", flush=True)

# Comparaison pli par pli : memes decoupages pour tous, donc on peut comparer pli a pli
ref = res["1 sans ps_calc (reference)"]
print("\nEcart avec la reference, pli par pli :")
for nom, s in res.items():
    if nom != "1 sans ps_calc (reference)":
        d = s - ref
        print(f"  {nom:40s} {np.round(d, 4)}  -> {'meilleur dans les 3 plis' if (d > 0).all() else 'moins bon dans les 3 plis' if (d < 0).all() else 'resultat mitige : pas de vraie difference'}")
