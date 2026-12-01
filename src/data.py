"""Load the raw customer data, join the two files, and check it looks right."""
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"

MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "churn_model.joblib"

# Columns our features and model cannot live without
REQUIRED_COLUMNS = ["Customer_ID", "churn", "months", "eqpdays", "rev_Mean",
                    "mou_Mean", "change_mou", "ovrrev_Mean", "drop_blk_Mean", "attempt_Mean"]


def check_data(df: pd.DataFrame) -> None:
    """Stop with a clear message if the data breaks one of our basic rules."""
    problems = []
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        problems.append(f"missing columns: {missing}")
    else:
        if df["Customer_ID"].duplicated().any():
            problems.append("some Customer_ID appear twice")
        if not df["churn"].isin([0, 1]).all():
            problems.append("churn must only contain 0 and 1")
        if (df["months"] < 0).any():
            problems.append("months cannot be negative")
        if (df["eqpdays"] < -10).any():
            problems.append("phone age (eqpdays) is very negative")
    if problems:
        raise ValueError("Data check failed: " + "; ".join(problems))


def load_raw_data(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Read Client.csv and Record.csv, join them on Customer_ID, and check the result."""
    client = pd.read_csv(raw_dir / "Client.csv")
    record = pd.read_csv(raw_dir / "Record.csv")
    df = record.merge(client, on="Customer_ID", how="inner")
    check_data(df)
    return df