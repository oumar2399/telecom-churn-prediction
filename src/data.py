"""Load the raw customer data and join the two files into one table."""
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"


def load_raw_data(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Read Client.csv and Record.csv and join them on Customer_ID."""
    client = pd.read_csv(raw_dir / "Client.csv")
    record = pd.read_csv(raw_dir / "Record.csv")
    df = record.merge(client, on="Customer_ID", how="inner")
    return df


if __name__ == "__main__":
    df = load_raw_data()
    print("Shape:", df.shape)
    print("Churn rate:", round(df["churn"].mean(), 3))