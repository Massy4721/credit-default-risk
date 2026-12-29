"""Lecture des 3 tables, nettoyage, agrégation, jointures, écriture Parquet.

    python -m credit_default.dataset --sample 0.05
"""
import argparse

from pyspark.sql import functions as F

from credit_default.config import DATASET, RAW, SEED, get_spark
from credit_default.features import CAT_APP, NUM_APP


def read_csv(spark, folder, name):
    return spark.read.csv(str(folder / name), header=True,
                          inferSchema=True, escape='"')


def build_dataset(spark, folder, sample):
    app = read_csv(spark, folder, "application_train.csv").select(
        "SK_ID_CURR", F.col("TARGET").alias("label"), *NUM_APP, *CAT_APP)
    if sample < 1:
        app = app.sample(fraction=sample, seed=SEED)

    # 365243 est un code "non renseigné / sans emploi", pas une durée réelle
    app = (app
           .withColumn("FLAG_NO_EMPLOYMENT",
                       F.coalesce((F.col("DAYS_EMPLOYED") == 365243).cast("int"), F.lit(0)))
           .withColumn("DAYS_EMPLOYED",
                       F.when(F.col("DAYS_EMPLOYED") != 365243, F.col("DAYS_EMPLOYED")))
           .withColumn("CREDIT_INCOME_RATIO", F.col("AMT_CREDIT") / F.col("AMT_INCOME_TOTAL"))
           .withColumn("ANNUITY_INCOME_RATIO", F.col("AMT_ANNUITY") / F.col("AMT_INCOME_TOTAL"))
           .fillna("Inconnu", subset=CAT_APP))

    bureau = read_csv(spark, folder, "bureau.csv").groupBy("SK_ID_CURR").agg(
        F.count("*").alias("BUR_NB_CREDITS"),
        F.sum((F.col("CREDIT_ACTIVE") == "Active").cast("int")).alias("BUR_NB_ACTIFS"),
        F.sum("AMT_CREDIT_SUM").alias("BUR_MONTANT_TOTAL"),
        F.sum("AMT_CREDIT_SUM_DEBT").alias("BUR_DETTE_TOTALE"),
        F.sum("AMT_CREDIT_SUM_OVERDUE").alias("BUR_IMPAYES"),
        F.max("CREDIT_DAY_OVERDUE").alias("BUR_RETARD_MAX"))

    prev = read_csv(spark, folder, "previous_application.csv").groupBy("SK_ID_CURR").agg(
        F.count("*").alias("PREV_NB_DEMANDES"),
        F.sum((F.col("NAME_CONTRACT_STATUS") == "Refused").cast("int")).alias("PREV_NB_REFUS"),
        F.sum((F.col("NAME_CONTRACT_STATUS") == "Approved").cast("int")).alias("PREV_NB_ACCORDS"),
        F.avg("AMT_APPLICATION").alias("PREV_MONTANT_MOYEN")
    ).withColumn("PREV_TAUX_REFUS", F.col("PREV_NB_REFUS") / F.col("PREV_NB_DEMANDES"))

    data = app.join(bureau, "SK_ID_CURR", "left").join(prev, "SK_ID_CURR", "left")
    # Pas d'historique = 0 crédit / 0 demande (les montants restent imputés)
    return data.fillna(0, subset=["BUR_NB_CREDITS", "BUR_NB_ACTIFS",
                                  "PREV_NB_DEMANDES", "PREV_NB_REFUS", "PREV_NB_ACCORDS"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=float, default=1.0, help="part des demandes à garder")
    ap.add_argument("--memory", default="8g")
    args = ap.parse_args()

    spark = get_spark(args.memory)
    build_dataset(spark, RAW, args.sample).write.mode("overwrite").parquet(str(DATASET))
    print(f"{spark.read.parquet(str(DATASET)).count()} lignes écrites dans {DATASET}")
    spark.stop()


if __name__ == "__main__":
    main()
