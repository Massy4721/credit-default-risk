"""Entraîne et compare les modèles (validation croisée).

    python -m credit_default.modeling.train --folds 3
"""
import argparse
import csv
import time

from pyspark.ml import Pipeline
from pyspark.ml.classification import (GBTClassifier, LogisticRegression,
                                       RandomForestClassifier)
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql import functions as F

from credit_default.config import DATASET, MODELS, REPORTS, SEED, get_spark
from credit_default.features import preprocessing
from credit_default.modeling.predict import choose_threshold, evaluate, roc_points, scores

COLUMNS = ["modele", "auc_roc", "auc_pr", "recall", "precision", "bons_refuses",
           "seuil", "temps_fit_s", "temps_cv_s", "tp", "fp", "fn", "tn", "params"]


def split_stratified(data):
    """60 % train, 20 % validation (choix du seuil), 20 % test, stratifié."""
    train = data.sampleBy("label", {0: 0.6, 1: 0.6}, seed=SEED)
    rest = data.join(train.select("SK_ID_CURR"), "SK_ID_CURR", "left_anti").cache()
    valid = rest.sampleBy("label", {0: 0.5, 1: 0.5}, seed=SEED)
    test = rest.join(valid.select("SK_ID_CURR"), "SK_ID_CURR", "left_anti")
    return train.cache(), valid.cache(), test.cache()


def candidates():
    lr = LogisticRegression(maxIter=50)
    rf = RandomForestClassifier(seed=SEED, subsamplingRate=0.8)
    gbt = GBTClassifier(seed=SEED, stepSize=0.1, subsamplingRate=0.8)
    return [
        ("Regression logistique", lr,
         ParamGridBuilder().addGrid(lr.regParam, [0.001, 0.01, 0.1]).build()),
        ("Random Forest", rf,
         ParamGridBuilder().addGrid(rf.numTrees, [50, 100])
         .addGrid(rf.maxDepth, [6, 10]).build()),
        ("Gradient Boosted Trees", gbt,
         ParamGridBuilder().addGrid(gbt.maxIter, [30, 60])
         .addGrid(gbt.maxDepth, [3, 5]).build()),
    ]


def save_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--max-refus", type=float, default=0.15,
                    help="part maximale de bons clients refusés")
    ap.add_argument("--memory", default="4g")
    ap.add_argument("--only", choices=["lr", "rf", "gbt"],
                    help="réentraîner un seul modèle et garder les autres résultats")
    args = ap.parse_args()

    spark = get_spark(args.memory)
    data = spark.read.parquet(str(DATASET))
    train, valid, test = split_stratified(data)
    for nom, df in [("train", train), ("validation", valid), ("test", test)]:
        n, taux = df.agg(F.count("*"), F.avg("label")).first()
        print(f"{nom:<11} {n:>8} lignes, {taux:.2%} de défauts")

    prevalence = test.agg(F.avg("label")).first()[0]
    results = [{"modele": "Classe majoritaire", "auc_roc": 0.5, "auc_pr": prevalence,
                "recall": 0, "precision": 0, "bons_refuses": 0,
                "temps_fit_s": 0, "temps_cv_s": 0}]
    evaluator = BinaryClassificationEvaluator(metricName="areaUnderROC")

    models = candidates()
    if args.only:
        models = [models[["lr", "rf", "gbt"].index(args.only)]]
        path = REPORTS / "resultats.csv"
        if path.exists():
            with open(path, encoding="utf-8") as f:
                results += [r for r in list(csv.DictReader(f))[1:]
                            if r["modele"] != models[0][0]]

    for name, clf, grid in models:
        print(f"\n=== {name} ===")
        slug = name.lower().replace(" ", "_")
        pipeline = Pipeline(stages=preprocessing(data.columns) + [clf])
        cv = CrossValidator(estimator=pipeline, estimatorParamMaps=grid,
                            evaluator=evaluator, numFolds=args.folds,
                            seed=SEED, parallelism=2)
        t0 = time.time()
        cv_model = cv.fit(train)
        t_cv = time.time() - t0

        best_i = max(range(len(grid)), key=lambda i: cv_model.avgMetrics[i])
        best = {p.name: v for p, v in grid[best_i].items()}
        t0 = time.time()
        pipeline.fit(train, grid[best_i])  # un seul entraînement, pour comparer les temps
        t_fit = time.time() - t0

        model = cv_model.bestModel
        threshold = choose_threshold(scores(model, valid), args.max_refus)
        pred = scores(model, test).cache()
        res = evaluate(pred, threshold)
        res.update(modele=name, seuil=threshold, params=str(best),
                   temps_cv_s=round(t_cv, 1), temps_fit_s=round(t_fit, 1))
        results.append(res)
        print(f"{best}\nAUC ROC {res['auc_roc']:.4f} | AUC PR {res['auc_pr']:.4f} | "
              f"recall {res['recall']:.3f} | bons refusés {res['bons_refuses']:.3f}")

        # résultats d'abord : ils restent même si l'enregistrement du modèle échoue
        save_csv(REPORTS / f"roc_{slug}.csv", ["fpr", "tpr"], roc_points(pred))
        save_csv(REPORTS / "resultats.csv", COLUMNS,
                 [[r.get(c, "") for c in COLUMNS] for r in results])
        pred.unpersist()
        try:
            model.write().overwrite().save(str(MODELS / slug))
        except Exception as e:
            print(f"Modèle {name} non enregistré (résultats conservés) : {type(e).__name__}")
    spark.stop()


if __name__ == "__main__":
    main()
