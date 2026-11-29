"""Clean the raw table and create the extra clues (features) for the model."""
import numpy as np
import pandas as pd

# Columns more than 30% empty in the training data (decided once, then frozen)
TOO_EMPTY = ["ownrent", "lor", "dwlltype", "numbcars", "HHstatin", "dwllsize"]
ID_COL = "Customer_ID"
TARGET = "churn"


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add the 5 clues from our hypotheses H1 to H4 + network quality."""
    df = df.copy()  # never change the original table by accident
    df["phone_age_vs_tenure"] = df["eqpdays"] / (df["months"] * 30.4)          # H1 old phone
    df["contract_window"] = df["months"].between(10, 12).astype(int)          # H2 1-year moment
    df["extra_share"] = df["ovrrev_Mean"] / df["rev_Mean"].replace(0, np.nan)  # H3 surprise bills
    df["usage_change_pct"] = df["change_mou"] / df["mou_Mean"].replace(0, np.nan)  # H4 usage drop
    df["drop_rate"] = df["drop_blk_Mean"] / df["attempt_Mean"].replace(0, np.nan)  # network quality
    new_cols = ["phone_age_vs_tenure", "contract_window", "extra_share", "usage_change_pct", "drop_rate"]
    df[new_cols] = df[new_cols].replace([np.inf, -np.inf], np.nan)
    return df


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Full cleaning: drop useless columns, add clues, mark text columns as categories."""
    df = df.drop(columns=TOO_EMPTY + [ID_COL], errors="ignore")
    df = add_features(df)
    text_cols = df.select_dtypes(exclude="number").columns
    for col in text_cols:
        df[col] = df[col].fillna("unknown").astype("category")
    return df


if __name__ == "__main__":
    from src.data import load_raw_data

    data = prepare(load_raw_data())
    print("Shape after preparation:", data.shape)
    print(data[["phone_age_vs_tenure", "contract_window", "extra_share",
                "usage_change_pct", "drop_rate"]].describe().round(2))