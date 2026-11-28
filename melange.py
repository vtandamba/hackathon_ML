"""Melange rapide des fichiers de soumission de l'equipe.
Mettre les meilleurs fichiers de soumission (sans header) dans le dossier subs/.
Lancement : python melange_rapide.py
"""
import glob
import pandas as pd

GROUP_ID = "5"            # identifiant du groupe
NUM_SOUMISSION = 20       # numero entier, jamais utilise par l'equipe
NB_LIGNES_TEST = 148_803

fichiers = sorted(glob.glob("subs/*.csv"))
assert len(fichiers) >= 2, f"il faut au moins 2 fichiers dans subs/ (trouves : {fichiers})"
preds = [pd.read_csv(f, header=None, names=["id", f]).set_index("id") for f in fichiers]
tous = pd.concat(preds, axis=1)          # une colonne par modele, alignees par id

print("Correlation entre les modeles :")
print(tous.corr().round(3))

tous = tous.rank(pct=True)               # on melange les rangs : le Gini ne depend que de l'ordre
moyenne = tous.mean(axis=1).sort_index()

assert len(moyenne) == NB_LIGNES_TEST, f"{len(moyenne)} lignes au lieu de {NB_LIGNES_TEST}"
assert not moyenne.isna().any(), "un fichier n'a pas les memes id que les autres"
assert moyenne.between(0, 1).all()

nom = f"{GROUP_ID}_{NUM_SOUMISSION}.csv"
moyenne.to_csv(nom, header=False)
print(f"Fichier ecrit : {nom} ({len(moyenne)} lignes) a partir de {fichiers}")