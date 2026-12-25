
"""Score customers with the trained churn model.

Usage:
    python src/predict.py
    python src/predict.py path/to/file.csv

Input CSV must contain customer features.
Customer Status, Churn Category and Churn Reason are optional.
"""

import sys

import joblib
import pandas as pd

from churn import MODEL_PATH, ROOT, clean, load_raw, DROP_COLUMNS


def main():
    if not MODEL_PATH.exists():
        sys.exit("No model found. Run notebooks/churn_analysis.ipynb first.")

    bundle = joblib.load(MODEL_PATH)

    path = (
        sys.argv[1]
        if len(sys.argv) > 1
        else ROOT / "data" / "sample_customers.csv"
    )

    df = load_raw(path)

    # Remove target and post-churn columns when supplied.
    df = df.drop(
        columns=["Customer Status", "Churn Category", "Churn Reason"],
        errors="ignore",
    )

    # Add temporary columns so the existing cleaning function can run.
    df["Customer Status"] = "Joined"
    df["Churn Category"] = "None"
    df["Churn Reason"] = "None"

    df, _ = clean(df)

    # Prepare features without requiring a known churn outcome.
    X = df.drop(columns=DROP_COLUMNS, errors="ignore")

    probabilities = bundle["model"].predict_proba(X)[:, 1]

    result = df[
        ["Customer ID", "Contract", "Tenure in Months", "Monthly Charge"]
    ].copy()

    result["churn_probability"] = probabilities.round(3)
    result["at_risk"] = probabilities >= bundle["threshold"]

    result = result.sort_values(
        "churn_probability", ascending=False
    )

    output = ROOT / "reports" / "predictions.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)

    print(
        f"Scored {len(result)} customers, "
        f"{result['at_risk'].sum()} flagged at risk."
    )
    print(result.head(10).to_string(index=False))
    print(f"Saved to {output}")


if __name__ == "__main__":
    main()
