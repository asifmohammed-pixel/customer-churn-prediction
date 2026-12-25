
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from churn import (
    DATA_PATH,
    MODEL_PATH,
    clean,
    features_and_target,
    load_raw,
    split_cohorts,
)


def test_dataset_exists_and_loads():
    assert DATA_PATH.exists()

    df = load_raw()

    assert not df.empty
    assert "Customer Status" in df.columns
    assert "Customer ID" in df.columns


def test_clean_removes_duplicate_customers():
    df = load_raw()
    duplicated = pd.concat([df, df.iloc[[0]]], ignore_index=True)

    cleaned, log = clean(duplicated)

    assert cleaned["Customer ID"].is_unique
    assert len(cleaned) == len(df)


def test_clean_handles_no_phone_and_no_internet():
    df = load_raw().iloc[[0]].copy()

    df.loc[df.index[0], "Phone Service"] = "No"
    df.loc[df.index[0], "Internet Service"] = "No"
    df.loc[df.index[0], "Avg Monthly Long Distance Charges"] = 25
    df.loc[df.index[0], "Monthly Charge"] = 50

    cleaned, _ = clean(df)

    assert cleaned.iloc[0]["Avg Monthly Long Distance Charges"] == 0
    assert cleaned.iloc[0]["Multiple Lines"] == "No phone service"
    assert cleaned.iloc[0]["Avg Monthly GB Download"] == 0
    assert cleaned.iloc[0]["Internet Type"] == "No internet service"


def test_split_cohorts():
    df, _ = clean(load_raw())
    known, joined = split_cohorts(df)

    assert known["Customer Status"].isin(["Stayed", "Churned"]).all()
    assert joined["Customer Status"].eq("Joined").all()


def test_features_and_target():
    df, _ = clean(load_raw())
    known, _ = split_cohorts(df)

    X, y = features_and_target(known)

    assert len(X) == len(y)
    assert "Customer Status" not in X.columns
    assert set(y.unique()).issubset({0, 1})


def test_trained_model_loads_and_predicts():
    assert MODEL_PATH.exists()

    bundle = joblib.load(MODEL_PATH)

    assert "model" in bundle
    assert "threshold" in bundle
    assert 0 <= bundle["threshold"] <= 1

    df, _ = clean(load_raw())
    known, _ = split_cohorts(df)
    X, _ = features_and_target(known)

    probabilities = bundle["model"].predict_proba(X.head(5))

    assert probabilities.shape == (5, 2)
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
