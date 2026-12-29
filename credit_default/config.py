"""Chemins, constantes et session Spark."""
import os
from pathlib import Path

from pyspark.sql import SparkSession

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
DATASET = PROCESSED / "dataset.parquet"
SEED = 42


def get_spark(memory="8g"):
    # Windows : Spark a besoin de winutils.exe et hadoop.dll dans C:\hadoop\bin
    if os.name == "nt":
        home = os.environ.setdefault("HADOOP_HOME", r"C:\hadoop")
        os.environ["PATH"] = os.path.join(home, "bin") + os.pathsep + os.environ["PATH"]
    spark = (SparkSession.builder.appName("credit-default")
             .config("spark.driver.memory", memory)
             .config("spark.sql.shuffle.partitions", "64")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark
