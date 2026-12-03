"""
data.py - loading, cleaning and splitting the two datasets.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


def load_brfss():
    """
    Load the CDC BRFSS 2015 dataset (253,680 survey answers, 21 features).

    We start from the 3-class file (Diabetes_012) and build our own binary target:
        0 -> no diabetes
        1 -> prediabetes (class 1) OR diabetes (class 2)

    Why not use the ready-made "binary" file? Because in that file the 4,631
    prediabetes cases are labelled 0, which contradicts our task
    ("diabetes or prediabetes"). Building the target ourselves fixes this.
    """
    df = pd.read_csv(config.BRFSS_FILE)

    # basic checks
    assert df.isna().sum().sum() == 0, "BRFSS should not contain missing values"
    info = {
        "rows": len(df),
        "features": len(config.BRFSS_FEATURES),
        "duplicate_rows": int(df.duplicated().sum()),
        "class_counts_3": df[config.BRFSS_TARGET_RAW].value_counts().sort_index().to_dict(),
    }

    df[config.TARGET] = (df[config.BRFSS_TARGET_RAW] > 0).astype(int)
    X = df[config.BRFSS_FEATURES].astype(float)
    y = df[config.TARGET]
    info["positive_rate"] = float(y.mean())
    return X, y, info


def load_pima():
    """
    Load the Pima Indians Diabetes dataset (768 women, 8 clinical features).
    The CSV has no header, so we add the column names.
    Zeros in Glucose, BloodPressure, SkinThickness, Insulin and BMI are impossible
    values that stand for "not measured" -> we turn them into NaN and impute them
    later (inside the pipeline, so the test set never leaks into the imputation).
    """
    df = pd.read_csv(config.PIMA_FILE, header=None, names=config.PIMA_COLUMNS)
    info = {
        "rows": len(df),
        "features": len(config.PIMA_COLUMNS) - 1,
        "zeros_treated_as_missing": {c: int((df[c] == 0).sum()) for c in config.PIMA_ZERO_AS_MISSING},
    }
    df[config.PIMA_ZERO_AS_MISSING] = df[config.PIMA_ZERO_AS_MISSING].replace(0, np.nan)

    X = df.drop(columns=config.PIMA_TARGET)
    y = df[config.PIMA_TARGET]
    info["positive_rate"] = float(y.mean())
    return X, y, info


def split(X, y):
    """Stratified train/test split: both parts keep the same share of diabetics."""
    return train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        stratify=y,
        random_state=config.RANDOM_STATE,
    )
