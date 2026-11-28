
# xPoint avec le prof (check-up)

### 1. Sélection de variables : l'astuce de la variable aléatoire

Le prof propose d'**ajouter une variable de bruit** (des nombres tirés au hasard) au jeu de données, puis de regarder son **importance** pour le modèle. Toutes les variables **moins importantes que ce bruit** peuvent être supprimées : elles n'apportent pas plus d'information que le hasard.
→ C'est une façon **objective** de valider le retrait des ps_calc.

### 2. Réseaux de neurones : ne pas les écarter trop vite

- Un membre d'une équipe a entraîné un réseau sur 200 époques : bon en entraînement, **0,06 en validation**, donc un gros **sur-apprentissage**. Le prof lui a conseillé de **régulariser le modèle**.
- La littérature dit que les arbres boostés sont souvent meilleurs sur les données en tableau, mais **« à prendre avec des pincettes »**. L'an dernier, les meilleurs résultats venaient d'un réseau de neurones.
- Pour le prof, c'est **une piste qui peut donner un avantage**.

### 3. Ce que les autres équipes ont trouvé

- **Le même problème que vous** : sur-apprentissage avec XGBoost/HistGB à cause des catégories à plus de 100 modalités, réglé par le **target encoding**. Votre démarche est donc la bonne.
- Une équipe obtient **0,27 à presque 0,28** avec LightGBM et XGBoost.
- Une équipe a des scores de **0,6** : c'est sûrement du sur-apprentissage ou une fuite de données.

### 4. Ses conseils de méthode

- **Des modèles plus frugaux** : limiter la taille et le nombre d'arbres. Ça réduit le sur-apprentissage **et** accélère les calculs.
- **RandomizedSearchCV avec environ 100 essais** : avec des modèles rapides, ça reste raisonnable.
- **Analyser les hyperparamètres** : quelles valeurs marchent, et **pourquoi** vous pensez que ce sont les bonnes.
- **Comparer validation et test** : les deux scores devraient être proches. Un grand écart signale une **fuite de données**.

### 5. Les soumissions

- **Soumissions illimitées** : seul **le meilleur score** compte.
- Soumettez **régulièrement**, pour vérifier que votre validation est fiable.
- **Mettez-vous d'accord dans l'équipe sur les noms de fichiers**, pour ne pas avoir deux fois le même nom.

### 6. ⚠️ Le rendu final

- **Pas de document écrit** : une présentation orale (PowerPoint ou notebook) suffit.
- **Il faut donner un code que le prof peut exécuter**, pour vérifier qu'il retrouve **les mêmes résultats** que vos soumissions.
- Le jeu de données est public. Tricher en récupérant les vraies réponses **se verra**, justement grâce à cette vérification du code.

### 7. Le niveau à viser

- Le meilleur score possible est **autour de 0,3, un peu en dessous**. Votre **0,274** est donc très bon.
- Les scores sont **très sensibles** : on compare au 4e chiffre après la virgule.

---

## ✅ Ce que ça change pour vous

1. **Priorité : un code reproductible.** Vérifiez que `ameliorations.py` tourne de A à Z sur un autre PC et redonne **le même fichier** que votre meilleure soumission : chemins relatifs, `random_state` fixé, liste des bibliothèques. Sans ça, votre score ne pourra pas être vérifié.
2. **Le test de la variable aléatoire** : rapide, et très bon pour la partie « analyse ». Je peux vous écrire le code.
3. **Un réseau de neurones régularisé** : en option, seulement si quelqu'un a du temps avant 15h30.
4. **Les noms de fichiers** : fixez `GROUP_ID` et une règle de nommage commune.
