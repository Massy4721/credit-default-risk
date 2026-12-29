"""Probabilités, choix du seuil, métriques et points de la courbe ROC."""
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F


def scores(model, df):
    return model.transform(df).select(
        "label", "probability", "rawPrediction",
        vector_to_array("probability")[1].alias("p"))


def choose_threshold(pred_valid, max_refus):
    """Plus petit seuil qui refuse au maximum `max_refus` des bons clients."""
    q = pred_valid.filter("label = 0").approxQuantile("p", [1 - max_refus], 0.001)
    return q[0]


def evaluate(pred, threshold):
    auc = BinaryClassificationEvaluator(metricName="areaUnderROC").evaluate(pred)
    aupr = BinaryClassificationEvaluator(metricName="areaUnderPR").evaluate(pred)
    counts = {(r["label"], r["y"]): r["count"] for r in
              pred.withColumn("y", (F.col("p") > threshold).cast("int"))
                  .groupBy("label", "y").count().collect()}
    tp, fn = counts.get((1, 1), 0), counts.get((1, 0), 0)
    fp, tn = counts.get((0, 1), 0), counts.get((0, 0), 0)
    return {
        "auc_roc": auc, "auc_pr": aupr,
        "recall": tp / max(tp + fn, 1),
        "precision": tp / max(tp + fp, 1),
        "bons_refuses": fp / max(fp + tn, 1),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def roc_points(pred, bins=1000):
    """Points (FPR, TPR) calculés avec Spark, en regroupant les probabilités."""
    rows = (pred.groupBy(F.floor(F.col("p") * bins).alias("b"))
            .agg(F.sum("label").alias("pos"), F.count("*").alias("n"))
            .orderBy(F.desc("b")).collect())
    total_pos = sum(r["pos"] for r in rows)
    total_neg = sum(r["n"] for r in rows) - total_pos
    points, tp, fp = [(0.0, 0.0)], 0, 0
    for r in rows:
        tp += r["pos"]
        fp += r["n"] - r["pos"]
        points.append((fp / total_neg, tp / total_pos))
    return points
