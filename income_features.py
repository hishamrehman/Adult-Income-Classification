"""income_features.py - data loading, cleaning and feature engineering for the Adult Income project.

This module is shared by the notebook (training), the FastAPI service (serving) and the
saved model itself: the scikit-learn pipeline stores a reference to `add_derived_features`,
so this file must be importable wherever the model is loaded (`joblib.load`).

Main pieces
-----------
RAW_INPUT_COLUMNS   the 12 fields a user/API must supply for one person
load_adult_split    read the UCI files adult.data / adult.test into clean DataFrames
add_derived_features  feature engineering (used inside the model pipeline)
build_preprocessor  ColumnTransformer: impute + one-hot encode categoricals, scale numerics
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# Column names of the UCI files (they have no header row). Hyphens replaced by underscores.
UCI_COLUMNS = ["age", "workclass", "fnlwgt", "education", "education_num", "marital_status",
               "occupation", "relationship", "race", "sex", "capital_gain", "capital_loss",
               "hours_per_week", "native_country", "income"]
TARGET = "income"

# What a user has to provide for a prediction. `fnlwgt` (a census sampling weight, not a
# property of the person) and `education_num` (an exact numeric copy of `education`) are not
# asked for: education_num is re-created from `education` below.
CATEGORICAL_INPUTS = ["workclass", "education", "marital_status", "occupation",
                      "relationship", "race", "sex", "native_country"]
NUMERIC_INPUTS = ["age", "capital_gain", "capital_loss", "hours_per_week"]
RAW_INPUT_COLUMNS = NUMERIC_INPUTS + CATEGORICAL_INPUTS

# Ordered education levels -> years-like number (identical to the dataset's education-num).
EDUCATION_ORDER = {
    "Preschool": 1, "1st-4th": 2, "5th-6th": 3, "7th-8th": 4, "9th": 5, "10th": 6, "11th": 7,
    "12th": 8, "HS-grad": 9, "Some-college": 10, "Assoc-voc": 11, "Assoc-acdm": 12,
    "Bachelors": 13, "Masters": 14, "Prof-school": 15, "Doctorate": 16,
}
MARRIED = {"Married-civ-spouse", "Married-AF-spouse"}


def load_adult_split(path, is_test=False):
    """Read one UCI Adult file and return a clean DataFrame.

    Cleaning steps:
    * values are separated by ", " -> `skipinitialspace=True` removes the leading spaces;
    * missing values are written as "?" -> converted to NaN;
    * adult.test starts with a junk line ("|1x3 Cross validator") -> skipped;
    * labels in adult.test end with a dot (">50K.") -> dot removed so both files agree;
    * target converted to 1 (>50K) / 0 (<=50K).
    """
    df = pd.read_csv(path, names=UCI_COLUMNS, skipinitialspace=True, na_values="?",
                     skiprows=1 if is_test else 0)
    df = df.dropna(subset=[TARGET])                                # guard against blank lines
    df[TARGET] = (df[TARGET].str.rstrip(".") == ">50K").astype(int)
    return df.reset_index(drop=True)


def normalise_columns(df):
    """Make column names from other copies of the dataset (e.g. Kaggle CSVs with
    'education.num' or 'marital-status') match ours, and map '?' to NaN."""
    df = df.rename(columns=lambda c: c.strip().lower().replace("-", "_").replace(".", "_"))
    df = df.replace("?", np.nan)
    for c in df.select_dtypes("object"):
        df[c] = df[c].str.strip()
    if TARGET in df and df[TARGET].dtype == object:
        df[TARGET] = (df[TARGET].str.rstrip(".") == ">50K").astype(int)
    return df


def add_derived_features(df):
    """Feature engineering applied to raw input rows (works for 1 row or 30,000 rows).

    New columns:
    * education_num    - ordered number for the education level (more years -> higher)
    * capital_net      - capital_gain - capital_loss (overall investment result)
    * has_capital_gain - 1 if any capital gain (only ~8 % of people have one, but they are
                         mostly high earners)
    * log_capital_gain - log(1 + gain): the raw values are extremely skewed (0 ... 99,999)
    * is_married       - 1 for the two "married, spouse present" categories
    * is_us            - 1 if native_country is United-States (89 % of rows; the other
                         40 countries are each very rare)
    * works_overtime   - 1 if hours_per_week > 40
    """
    out = pd.DataFrame(df).copy()
    out["education_num"] = out["education"].map(EDUCATION_ORDER).astype(float)  # unknown -> NaN -> imputed
    out["capital_net"] = out["capital_gain"] - out["capital_loss"]
    out["has_capital_gain"] = (out["capital_gain"] > 0).astype(int)
    out["log_capital_gain"] = np.log1p(out["capital_gain"].clip(lower=0))
    out["is_married"] = out["marital_status"].isin(MARRIED).astype(int)
    out["is_us"] = (out["native_country"] == "United-States").astype(int)
    out["works_overtime"] = (out["hours_per_week"] > 40).astype(int)
    return out


ENGINEERED_NUMERIC = NUMERIC_INPUTS + ["education_num", "capital_net", "log_capital_gain"]
ENGINEERED_BINARY = ["has_capital_gain", "is_married", "is_us", "works_overtime"]
MODEL_CATEGORICAL = [c for c in CATEGORICAL_INPUTS if c != "education"]   # education -> education_num


def build_preprocessor():
    """Raw rows -> numeric matrix. Steps happen inside the model, so the API can send raw values.

    1. add_derived_features (above)
    2. categorical columns: missing -> "Unknown", then one-hot encoding (one 0/1 column per
       category; categories seen < 20 times in training are grouped as "infrequent";
       categories never seen in training are ignored instead of crashing)
    3. numeric columns: missing -> median, then standardisation (mean 0, std 1)
    4. binary engineered flags: passed through unchanged
    """
    columns = ColumnTransformer([
        ("cat", make_pipeline(SimpleImputer(strategy="constant", fill_value="Unknown"),
                              OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20,
                                            sparse_output=False)), MODEL_CATEGORICAL),
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), ENGINEERED_NUMERIC),
        ("bin", "passthrough", ENGINEERED_BINARY),
    ], verbose_feature_names_out=False)
    return Pipeline([
        ("features", FunctionTransformer(add_derived_features)),
        ("columns", columns),
    ])
