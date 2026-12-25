"""Data cleaning, feature engineering and preprocessing for the churn project."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "telecom_customer_churn.csv"
MODEL_PATH = ROOT / "models" / "churn_model.joblib"

# Not used as inputs:
#  - Churn Category / Churn Reason are only filled in AFTER a customer leaves (target leakage)
#  - Customer ID is an identifier; City / Zip / Latitude / Longitude have too many
#    distinct values for a dataset of this size and invite overfitting
DROP_COLUMNS = ["Customer ID", "City", "Zip Code", "Latitude", "Longitude",
                "Customer Status", "Churn Category", "Churn Reason"]

INTERNET_ADDONS = ["Online Security", "Online Backup", "Device Protection Plan",
                   "Premium Tech Support", "Streaming TV", "Streaming Movies",
                   "Streaming Music", "Unlimited Data"]
SERVICE_COUNT_COLUMNS = INTERNET_ADDONS[:-1]


def load_raw(path=DATA_PATH):
    return pd.read_csv(path)


def clean(df):
    """Return (cleaned copy, log of each cleaning step)."""
    df = df.copy()
    log = []

    def note(step, rows):
        log.append({"step": step, "rows_affected": int(rows)})

    n = len(df)
    df = df.drop_duplicates(subset="Customer ID")
    note("Removed duplicate Customer IDs", n - len(df))

    # Blank values that have a business meaning are filled with that meaning.
    note("Offer blank -> 'None' (no offer accepted)", df["Offer"].isna().sum())
    df["Offer"] = df["Offer"].fillna("None")

    no_phone = df["Phone Service"].eq("No")
    note("No phone service: long distance charge -> 0, multiple lines -> 'No phone service'",
         no_phone.sum())
    df.loc[no_phone, "Avg Monthly Long Distance Charges"] = 0.0
    df.loc[no_phone, "Multiple Lines"] = "No phone service"

    no_net = df["Internet Service"].eq("No")
    note("No internet service: internet fields -> 'No internet service', GB download -> 0",
         no_net.sum())
    df.loc[no_net, "Avg Monthly GB Download"] = 0.0
    for col in ["Internet Type", *INTERNET_ADDONS]:
        df.loc[no_net, col] = "No internet service"

    # A monthly bill cannot be negative. Mark as missing; the model pipeline
    # imputes it with the TRAINING median, so no test information leaks.
    negative = df["Monthly Charge"] < 0
    note("Negative Monthly Charge -> missing (median-imputed inside the pipeline)",
         negative.sum())
    df.loc[negative, "Monthly Charge"] = np.nan

    return df.reset_index(drop=True), pd.DataFrame(log)


def split_cohorts(df):
    """Customers with a known outcome (Stayed/Churned) and newly joined customers."""
    known = df[df["Customer Status"].isin(["Stayed", "Churned"])].reset_index(drop=True)
    joined = df[df["Customer Status"].eq("Joined")].reset_index(drop=True)
    return known, joined


def features_and_target(df):
    X = df.drop(columns=DROP_COLUMNS)
    y = df["Customer Status"].eq("Churned").astype(int)
    return X, y


def add_features(X):
    """Row-wise engineered features (no statistics learned from other rows)."""
    X = X.copy()
    tenure = X["Tenure in Months"].clip(lower=1)
    X["Addon Count"] = X[SERVICE_COUNT_COLUMNS].eq("Yes").sum(axis=1)
    X["Avg Charge per Tenure Month"] = X["Total Charges"] / tenure
    X["Long Distance Share"] = (
        X["Total Long Distance Charges"] / X["Total Revenue"].replace(0, np.nan)
    ).fillna(0)
    X["Has Referrals"] = (X["Number of Referrals"] > 0).astype(int)
    X["Has Dependents"] = (X["Number of Dependents"] > 0).astype(int)
    X["Is Month to Month"] = X["Contract"].eq("Month-to-Month").astype(int)
    X["Had Refund"] = (X["Total Refunds"] > 0).astype(int)
    X["Had Extra Data Charges"] = (X["Total Extra Data Charges"] > 0).astype(int)
    return X


def make_pipeline(model):
    """Feature engineering + imputing + scaling/encoding + model, fitted as one unit."""
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    categorical = OneHotEncoder(handle_unknown="ignore", drop="if_binary",
                                sparse_output=False)
    preprocess = ColumnTransformer([
        ("num", numeric, make_column_selector(dtype_include=np.number)),
        ("cat", categorical, make_column_selector(dtype_exclude=np.number)),
    ])
    return Pipeline([("features", FunctionTransformer(add_features)),
                     ("preprocess", preprocess),
                     ("model", model)])
