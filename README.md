# Prédiction du risque de défaut de crédit avec PySpark

Lucas Cortada et Massy Arbadji, Université Paris 8

## Problématique
Comment repérer les clients à risque à partir de leur historique sans refuser trop de bons clients ?

- Classification binaire : 0 = rembourse, 1 = défaut
- Indicateurs : AUC ROC et courbe ROC, puis AUC PR et recall (classes déséquilibrées)

## Données
[Home Credit Default Risk (Kaggle)](https://www.kaggle.com/c/home-credit-default-risk/data).
Placer dans `data/raw/` : `application_train.csv`, `bureau.csv`, `previous_application.csv`.
Les données ne sont pas versionnées (règles de la compétition).

## Exécution
Python 3.10+ et Java 17+. Sous Windows : `winutils.exe` et `hadoop.dll` dans `C:\hadoop\bin`.

    pip install -r requirements.txt
    python -m credit_default.dataset
    python -m credit_default.modeling.train --folds 2
    python -m credit_default.plots

Sur un PC avec 8 Go de RAM, ajouter `--sample 0.05` à la première commande (essai rapide).
Les résultats complets ont été obtenus avec `--memory 20g`.

## Méthode
1. Nettoyage, agrégation de l'historique par client, jointures, stockage Parquet.
2. Découpage stratifié 60 / 20 / 20 (entraînement, choix du seuil, test).
3. Baseline, régression logistique, Random Forest, GBT : Pipeline Spark ML et validation croisée.
4. Seuil choisi pour refuser environ 15 % des bons clients au maximum.

Tout le traitement est en PySpark, sans scikit-learn. `CODE_GENDER` est exclu.

## Résultats (ensemble des données)
307 511 demandes (entraînement 184 740, validation 61 490, test 61 281), validation croisée à 2 plis,
exécution sur Kaggle.

| Modèle | AUC ROC | AUC PR | Recall | Bons refusés |
|---|---|---|---|---|
| Régression logistique | 0,744 | 0,231 | 0,460 | 14,9 % |
| Random Forest | 0,734 | 0,225 | 0,449 | 15,2 % |
| Gradient Boosted Trees | **0,746** | **0,233** | **0,470** | 15,2 % |

![Courbes ROC](reports/figures/courbes_roc.png)

GBT obtient les meilleurs scores, avec un écart très faible sur la régression logistique,
qui reste plus simple à expliquer.

## Organisation
Structure [Cookiecutter Data Science](https://cookiecutter-data-science.drivendata.org/) :
`credit_default/` (code), `data/`, `models/`, `notebooks/` (exploration), `reports/`, `references/`.
