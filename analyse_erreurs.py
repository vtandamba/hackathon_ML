"""Analyse des erreurs du modele : sur quels assures se trompe-t-il ?
Utilise les predictions hors pli de xgb_hist.py (preds/oof_xgb.csv).
Lancement : python analyse_erreurs.py   (~1 min)
"""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

TRAIN_PATH = "data/train_propre.csv"
OOF_PATH = "preds/oof_xgb.csv"
os.makedirs("figures", exist_ok=True)

def gini(y, p):
    return 2 * roc_auc_score(y, p) - 1 if 0 < y.mean() < 1 else np.nan

df = pd.read_csv(TRAIN_PATH).merge(pd.read_csv(OOF_PATH), on="id")
y, p = df["target"], df["oof_xgb"]
print(f"Gini global hors pli : {gini(y, p):.4f}\n")

# 1. Le modele classe-t-il bien ? Taux reel de sinistres par decile de risque predit
df["decile"] = pd.qcut(p.rank(method="first"), 10, labels=range(1, 11))
dec = df.groupby("decile", observed=True).agg(taux_reel=("target", "mean"), proba_moy=("oof_xgb", "mean"), n=("target", "size"))
print("Taux reel de sinistres par decile de risque predit (1 = les moins risques) :")
print((dec[["taux_reel", "proba_moy"]] * 100).round(2).to_string())
print(f"-> les 10 % les plus risques ont {dec['taux_reel'].iloc[-1] / dec['taux_reel'].iloc[0]:.1f} fois plus de sinistres que les 10 % les moins risques\n")
plt.figure(figsize=(7, 4))
plt.bar(dec.index.astype(str), dec["taux_reel"] * 100, label="taux reel")
plt.plot(dec.index.astype(str), dec["proba_moy"] * 100, "ro-", label="probabilite moyenne predite")
plt.axhline(y.mean() * 100, color="k", ls="--", label="moyenne generale")
plt.xlabel("decile de risque predit (1 = moins risques)"); plt.ylabel("% de sinistres")
plt.title("Le modele separe-t-il les assures a risque ?"); plt.legend(); plt.tight_layout()
plt.savefig("figures/erreurs_deciles.png", dpi=120); plt.close()

# 2. Le modele est-il moins bon quand des valeurs manquent ?
lignes = []
for c in [c for c in df.columns if c not in ("id", "target", "oof_xgb", "decile")]:
    m = df[c] == -1
    if m.sum() >= 1000:
        lignes.append(dict(variable=c, pct_manquant=round(m.mean() * 100, 1),
                           gini_si_manquant=round(gini(y[m], p[m]), 4), gini_si_present=round(gini(y[~m], p[~m]), 4),
                           taux_sinistre_si_manquant=round(y[m].mean() * 100, 2)))
manq = pd.DataFrame(lignes).sort_values("pct_manquant", ascending=False)
print("Performance selon que la valeur est manquante ou non :")
print(manq.to_string(index=False))

df["nb_manquants"] = (df.drop(columns=["id", "target", "oof_xgb", "decile"]) == -1).sum(axis=1)
grp = df.groupby(df["nb_manquants"].clip(upper=4), observed=True).apply(
    lambda g: pd.Series({"n": len(g), "taux_sinistre": round(g["target"].mean() * 100, 2), "gini": round(gini(g["target"], g["oof_xgb"]), 4)}))
grp.index = [f"{i}" if i < 4 else "4 ou +" for i in grp.index]
print("\nPerformance selon le nombre de valeurs manquantes de l'assure :")
print(grp.to_string())

# 3. Categories rares de ps_car_11_cat : le modele s'y trompe-t-il plus ?
if "ps_car_11_cat" in df:
    freq = df["ps_car_11_cat"].map(df["ps_car_11_cat"].value_counts())
    df["freq_cat11"] = pd.qcut(freq.rank(method="first"), 4, labels=["rares", "peu frequentes", "frequentes", "tres frequentes"])
    print("\nPerformance selon la frequence de la categorie ps_car_11_cat :")
    print(df.groupby("freq_cat11", observed=True).apply(
        lambda g: pd.Series({"n": len(g), "taux_sinistre": round(g["target"].mean() * 100, 2), "gini": round(gini(g["target"], g["oof_xgb"]), 4)})).to_string())

# 4. Les sinistres "rates" : sinistres a qui le modele donne un risque plus bas que la mediane
rates = df[(df["target"] == 1) & (p < p.median())]
vus = df[(df["target"] == 1) & (p >= p.median())]
print(f"\n{len(rates)} sinistres sur {int(y.sum())} ({len(rates) / y.sum():.0%}) recoivent un risque inferieur a la mediane.")
cols = [c for c in df.columns if c.startswith(("ps_ind", "ps_reg", "ps_car")) and not c.startswith("ps_calc")]
diff = pd.DataFrame({"sinistres_rates": rates[cols].replace(-1, np.nan).mean(), "sinistres_detectes": vus[cols].replace(-1, np.nan).mean()})
diff["ecart_relatif"] = ((diff["sinistres_rates"] - diff["sinistres_detectes"]) / diff["sinistres_detectes"].abs().replace(0, np.nan)).round(2)
print("Variables qui differencient le plus les sinistres rates des sinistres detectes :")
print(diff.reindex(diff["ecart_relatif"].abs().sort_values(ascending=False).index).head(8).round(3).to_string())
print("\nFigure : figures/erreurs_deciles.png")
