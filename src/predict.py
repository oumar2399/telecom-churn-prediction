"""What is actually used to predict churn risk, and how to use it."""
"""Give a churn risk score to customers, and rank them by money at risk."""
import argparse

import joblib
import pandas as pd

from src.features import TARGET, prepare
from src.reasons import main_reasons
from src.data import MODEL_PATH


def predict(customers: pd.DataFrame, model=None) -> pd.DataFrame:
    """Return Customer_ID, churn risk and money at risk, highest money first."""
    if model is None:
        model = joblib.load(MODEL_PATH)
    X = prepare(customers).drop(columns=TARGET, errors="ignore")
    X = X[model.feature_name_]  # same columns, same order as in training
    risk = model.predict_proba(X)[:, 1]
    result = pd.DataFrame({
        "Customer_ID": customers["Customer_ID"].values,
        "churn_risk": risk.round(3),
        "monthly_revenue": customers["rev_Mean"].values,
    })
    result["money_at_risk"] = (result["churn_risk"] * result["monthly_revenue"]).round(2)
    result["main_reasons"] = main_reasons(model, X)
    return result.sort_values("money_at_risk", ascending=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score customers for churn risk.")
    parser.add_argument("input", help="CSV file with customer data (Client + Record columns)")
    parser.add_argument("output", help="Where to save the ranked list (CSV)")
    args = parser.parse_args()

    customers = pd.read_csv(args.input)
    ranked = predict(customers)
    ranked.to_csv(args.output, index=False)
    print(f"Scored {len(ranked)} customers. Top 5 by money at risk:")
    print(ranked.head())