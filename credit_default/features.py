"""Variables utilisées et étapes de préparation du Pipeline Spark ML."""
from pyspark.ml.feature import (Imputer, OneHotEncoder, StandardScaler,
                                StringIndexer, VectorAssembler)

# CODE_GENDER est volontairement exclu (risque de discrimination).
NUM_APP = [
    "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE",
    "DAYS_BIRTH", "DAYS_EMPLOYED", "DAYS_REGISTRATION", "DAYS_ID_PUBLISH",
    "CNT_CHILDREN", "CNT_FAM_MEMBERS", "REGION_POPULATION_RELATIVE",
    "REGION_RATING_CLIENT", "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
]
CAT_APP = [
    "NAME_CONTRACT_TYPE", "FLAG_OWN_CAR", "FLAG_OWN_REALTY", "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE",
    "OCCUPATION_TYPE", "ORGANIZATION_TYPE",
]


def preprocessing(columns):
    num = [c for c in columns if c not in CAT_APP + ["SK_ID_CURR", "label"]]
    return [
        Imputer(inputCols=num, outputCols=[c + "_imp" for c in num], strategy="median"),
        StringIndexer(inputCols=CAT_APP, outputCols=[c + "_idx" for c in CAT_APP],
                      handleInvalid="keep"),
        OneHotEncoder(inputCols=[c + "_idx" for c in CAT_APP],
                      outputCols=[c + "_ohe" for c in CAT_APP]),
        VectorAssembler(inputCols=[c + "_imp" for c in num] + [c + "_ohe" for c in CAT_APP],
                        outputCol="raw_features"),
        StandardScaler(inputCol="raw_features", outputCol="features"),
    ]
