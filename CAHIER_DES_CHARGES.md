# Cahier des Charges — Projet Datheon #2 : Prédiction du Churn Client (Télécom)

**Rôle :** Data Scientist / ML Engineer (sous supervision Manager)  
**Projet :** Modélisation prédictive de l'attrition client (*Customer Churn*) par apprentissage d'ensemble  
**Objectif de performance :** **ROC-AUC > 80 % (0.80)** sur le jeu de test  
**Point de départ existant :** [source.ipynb](source.ipynb)

---

## 1. Contexte & Objectifs Business

Dans le secteur des télécommunications, acquérir un nouveau client coûte nettement plus cher que de retenir un client existant. L'entreprise souhaite anticiper les résiliations (*Churn = Yes*) afin de cibler proactivement les abonnés à risque avec des offres de rétention.

### Objectifs du projet
1. **Prédire** la probabilité qu'un client résilie son abonnement à partir de son profil, de ses services souscrits et de sa facturation.
2. **Comparer** deux algorithmes d'ensemble de référence : **Random Forest** et **XGBoost**, en gérant rigoureusement le déséquilibre de classes.
3. **Expliquer** les facteurs clés du churn (Top 10 des variables les plus influentes) pour formuler des recommandations métier actionnables.

---

## 2. Données d'Entrée & État Initial

- **Source :** [Telco-Customer-Churn.csv](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv)
- **Volumétrie constatée dans [source.ipynb](source.ipynb) :** `7 043` lignes × `21` colonnes.

| Catégorie | Colonnes | Type brut observé | Traitement attendu |
| :--- | :--- | :--- | :--- |
| **Identifiant** | `customerID` | `str` | **Supprimer** avant modélisation (aucun pouvoir prédictif) |
| **Démographie** | `gender`, `Partner`, `Dependents` | `str` | Encodage `OneHotEncoder` |
| **Démographie (num.)** | `SeniorCitizen` | `int64` (0/1) | Conserver en numérique / binaire |
| **Ancienneté & Facturation** | `tenure` (`int64`), `MonthlyCharges` (`float64`) | Numérique | Conserver en numérique (mise à l'échelle optionnelle) |
| **Anomalie de typage** | `TotalCharges` | `str` | **Convertir en numérique** (`errors='coerce'`) + traiter les `NaN` |
| **Services & Contrat** | `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod` | `str` | Encodage `OneHotEncoder` (`handle_unknown='ignore'`) |
| **Cible (Target)** | `Churn` | `str` (`"Yes"` / `"No"`) | Mapper en binaire : `"Yes" -> 1`, `"No" -> 0` |

> [!WARNING]
> **Piège classique sur `TotalCharges` :** La colonne est lue comme `str` (`7043 non-null str` dans `data.info()`) car certaines lignes contiennent des espaces (`" "`). Lors de la conversion avec `pd.to_numeric(..., errors='coerce')`, ces valeurs deviennent `NaN`. Vous devez inspecter ces lignes (notamment leur `tenure == 0`), décider de la stratégie (imputation par `0` si `tenure == 0`, médiane, ou suppression justifiée) et documenter ce choix.

---

## 3. Architecture Technique & Pipeline ML

Le workflow doit respecter une séparation stricte entre l'entraînement et le test afin d'éliminer toute fuite de données (*data leakage*).

```mermaid
flowchart TD
    A["Chargement CSV (7043 x 21)"] --> B["Nettoyage : drop customerID, TotalCharges en float, gestion NaN, Churn en 0/1"]
    B --> C["EDA : distribution cible, corrélations, taux de churn par contrat/services"]
    C --> D["Split Train / Test stratifié (ex. 80% / 20%, random_state=42)"]
    D --> E["ColumnTransformer : OneHotEncoder sur catégorielles + passthrough/scaler sur numériques"]
    E --> F1["Branche 1 : Pipeline + SMOTE + RandomForestClassifier"]
    E --> F2["Branche 2 : Pipeline + class_weight / scale_pos_weight + XGBClassifier"]
    F1 --> G["Validation Croisée Stratifiée (StratifiedKFold, 5 folds) + Tuning (roc_auc)"]
    F2 --> G
    G --> H["Évaluation Test Set : Courbes ROC-AUC (> 0.80), PR-AUC, F1, Recall, Matrice de confusion"]
    H --> I["Extraction Top 10 Feature Importances (get_feature_names_out)"]
    I --> J["Synthèse & Recommandations Business"]
```

---

## 4. Spécifications Détaillées par Phase

### Phase 1 — Préparation & Analyse Exploratoire (EDA)
- **Nettoyage :**
  - Supprimer `customerID` et vérifier l'absence de doublons.
  - Convertir `TotalCharges` en `float64` et vérifier le nombre exact de valeurs nulles générées.
  - Encoder `Churn` en `0` / `1`.
- **EDA visuelle et chiffrée :**
  - Quantifier le déséquilibre de la variable cible `Churn` (pourcentages exacts de `0` et `1`).
  - Analyser la distribution des variables numériques (`tenure`, `MonthlyCharges`, `TotalCharges`) selon `Churn`.
  - Analyser le taux de churn sur les variables clés (`Contract`, `InternetService`, `PaymentMethod`, `OnlineSecurity`, `TechSupport`).
  - Formuler 3 à 5 hypothèses métier issues de l'EDA.

### Phase 2 — Feature Engineering & Prétraitement
- **Split obligatoire avant transformation :** `train_test_split(..., test_size=0.2, stratify=y, random_state=42)`.
- **Encodage :** Utiliser `sklearn.preprocessing.OneHotEncoder(handle_unknown="ignore", drop=None)` (ou `drop="if_binary"` pour simplifier les colonnes binaires tout en gardant la lisibilité des noms de features) dans un `ColumnTransformer`.
- **Optionnel (valorisé pour la note) :** Créer 1 ou 2 variables métier pertinentes si justifiées (ex. ratio `MonthlyCharges / (tenure + 1)` ou nombre total de services additionnels souscrits), puis vérifier si cela améliore le ROC-AUC en validation croisée.

### Phase 3 — Gestion du Déséquilibre de Classes
Tester et comparer **les deux approches demandées** dans les consignes :
1. **Sur-échantillonnage (`SMOTE`) :**
   - Utiliser `imblearn.over_sampling.SMOTE(random_state=42)` à l'intérieur d'un `imblearn.pipeline.Pipeline`.
   - **Règle absolue :** `SMOTE` s'applique **exclusivement sur les plis d'entraînement**, jamais sur l'ensemble du dataset avant le split, ni sur les plis de validation ou le jeu de test.
2. **Pondération de classes (*Cost-Sensitive Learning*) :**
   - Pour `RandomForestClassifier` : `class_weight="balanced"`.
   - Pour `XGBClassifier` : `scale_pos_weight = nb_negatifs_train / nb_positifs_train`.

### Phase 4 — Entraînement, Validation Croisée & Tuning
- Utiliser `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` avec `scoring="roc_auc"`.
- Entraîner a minima **4 configurations comparables** (ou a minima Random Forest et XGBoost optimisés) :
  - `RandomForestClassifier` (avec SMOTE et/ou `class_weight="balanced"`).
  - `XGBClassifier` (avec SMOTE et/ou `scale_pos_weight`).
- Optimiser les hyperparamètres clés via `GridSearchCV` ou `RandomizedSearchCV` :
  - **Random Forest :** `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features`.
  - **XGBoost :** `n_estimators`, `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`, `min_child_weight`, `reg_lambda`.
- Afficher les scores moyens et écarts-types de validation croisée (`CV ROC-AUC mean ± std`) pour vérifier l'absence de surapprentissage (*overfitting*) par rapport au score sur le train.

### Phase 5 — Évaluation & Comparaison des Modèles
- Tracer sur **un même graphique** les courbes ROC de tous les modèles évalués sur le jeu de test (avec la diagonale aléatoire `AUC = 0.50` et les scores AUC exacts dans la légende).
- **Critère impératif de validation :** Atteindre **ROC-AUC > 0.80** sur le jeu de test.
- Compléter la ROC-AUC par :
  - Un tableau récapitulatif comparatif : `ROC-AUC`, `PR-AUC` (*Average Precision*), `Recall` (classe Churn=1), `Precision`, `F1-Score`, `Accuracy`.
  - Les **matrices de confusion** du meilleur modèle (et analyse des faux négatifs vs faux positifs du point de vue coût métier).

### Phase 6 — Interprétabilité & Recommandations Métier
- Extraire les noms complets des variables après `OneHotEncoder` via `preprocessor.get_feature_names_out()`.
- Tracer un graphique en barres horizontales du **Top 10 des features les plus influentes** pour le meilleur modèle (et comparer brièvement RF vs XGBoost).
- Rédiger une section **Recommandations Business** claire : quelles actions concrètes recommander à l'équipe marketing/rétention au vu du Top 10 ?

---

## 5. Exigences Non-Fonctionnelles & Bonnes Pratiques

> [!IMPORTANT]
> Ces points font la différence entre un projet moyen (12-14/20) et un projet excellent (17-20/20) :
> - **Zéro Data Leakage :** Tout `fit` (`OneHotEncoder`, `Scaler`, `SMOTE`) se fait via un `Pipeline` sur le train uniquement.
> - **Reproductibilité :** Fixer `RANDOM_STATE = 42` partout (`train_test_split`, `StratifiedKFold`, `SMOTE`, `RandomForestClassifier`, `XGBClassifier`).
> - **Propreté du code :** Utiliser des fonctions ou boucles réutilisables pour l'évaluation des modèles au lieu de dupliquer les blocs de code.
> - **Notebook narratif :** Chaque section doit contenir un titre Markdown clair, l'objectif de la cellule et une **interprétation écrite** sous chaque graphique ou tableau.

---

## 6. Grille d'Évaluation & Critères d'Acceptation

| Critère | Poids indicatif | Exigence pour valider | Exigence pour viser l'excellence |
| :--- | :---: | :--- | :--- |
| **Nettoyage & EDA** | 15 % | `TotalCharges` converti, NaN traités, cible encodée | Analyse univariée/bivariée claire + hypothèses métier |
| **Pipeline & Anti-Leakage** | 20 % | `OneHotEncoder` + split train/test | `ColumnTransformer` + `imblearn.Pipeline` + CV stratifiée |
| **Gestion du déséquilibre** | 15 % | `SMOTE` ou pondération appliquée | Comparaison argumentée `SMOTE` vs `class_weight` / `scale_pos_weight` |
| **Modélisation & Performance** | 25 % | RF + XGBoost entraînés, **ROC-AUC > 0.80** | Tuning hyperparamètres + tableau comparatif complet + contrôle overfitting |
| **Interprétabilité & Restitution** | 25 % | Courbes ROC tracées + Top 10 features | Graphiques soignés + analyse erreurs + recommandations business concrètes |

---

## 7. Planning Hebdomadaire Conseillé

```mermaid
flowchart LR
    J1["Jours 1-2 : EDA, nettoyage TotalCharges & feature analysis"] --> J2["Jours 3-4 : Pipelines OneHotEncoder, SMOTE vs class weights & CV"]
    J2 --> J3["Jour 5 : Tuning RF & XGBoost + vérification ROC-AUC > 0.80"]
    J3 --> J4["Jour 6 : Graphiques ROC, Top 10 importances & insights métier"]
    J4 --> J5["Jour 7 : Relecture, Run All, README & finalisation Git"]
```

---

## 8. Livrables Finaux Attendus

Dans ce dossier :
1. **`source.ipynb`** (ou notebook principal renommé clairement si autorisé par Datheon) : exécuté de haut en bas sans erreur (`Restart Kernel and Run All Cells`), avec sorties et graphiques visibles.
2. **`requirements.txt`** : listant les dépendances exactes (`pandas`, `numpy`, `scikit-learn`, `imbalanced-learn`, `xgboost`, `matplotlib`, `seaborn`).
3. **`README.md`** : présentant le problème, la méthodologie, les résultats clés (tableau des scores obtenus) et comment reproduire le projet.
