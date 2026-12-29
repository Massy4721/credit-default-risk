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
    python -m credit_default.dataset --sample 0.05
    python -m credit_default.modeling.train
    python -m credit_default.plots

Retirer `--sample 0.05` pour utiliser toutes les données.

## Méthode
1. Nettoyage, agrégation de l'historique par client, jointures, stockage Parquet.
2. Découpage stratifié 60 / 20 / 20 (entraînement, choix du seuil, test).
3. Baseline, régression logistique, Random Forest, GBT : Pipeline Spark ML et validation croisée.
4. Seuil choisi pour refuser environ 15 % des bons clients au maximum.

Tout le traitement est en PySpark, sans scikit-learn. `CODE_GENDER` est exclu.

## Résultats préliminaires (essai sur 5 % des données)
| Modèle | AUC ROC | AUC PR | Recall | Bons refusés |
|---|---|---|---|---|
| Régression logistique | 0,728 | 0,214 | 0,442 | 15,1 % |
| Random Forest | 0,712 | 0,207 | 0,415 | 15,5 % |
| Gradient Boosted Trees | 0,724 | 0,208 | 0,481 | 16,2 % |

## Organisation
Structure [Cookiecutter Data Science](https://cookiecutter-data-science.drivendata.org/) :
`credit_default/` (code), `data/`, `models/`, `notebooks/` (exploration), `reports/`, `references/`.
