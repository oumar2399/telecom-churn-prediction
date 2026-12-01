"""Automatic checks for src/features.py, using a tiny fake table (no real data needed)."""
import numpy as np
import pandas as pd

from src.features import TOO_EMPTY, add_features, prepare

def make_customers():
    """Two fake customers with only the columns our clues need."""
    return pd.DataFrame({
        "Customer_ID": [1, 2],
        "churn": [1, 0],
        "eqpdays": [365, 30],
        "months": [12, 0],          
        "ovrrev_Mean": [10, 0],
        "rev_Mean": [50, 0],        
        "change_mou": [-100, 0],
        "mou_Mean": [200, 0],
        "drop_blk_Mean": [2, 0],
        "attempt_Mean": [100, 0],
        "area": ["KOBE", None],    
    })

def test_clues_are_calculated_correctly():
    df = add_features(make_customers())
    assert df.loc[0, "contract_window"] == 1          # 12 months -> near contract end
    assert df.loc[0, "extra_share"] == 10 / 50        # 20% of the bill is extra charges
    assert df.loc[0, "usage_change_pct"] == -0.5      # usage dropped by half

def test_no_infinite_values_when_dividing_by_zero():
    df = add_features(make_customers())
    new_cols = ["phone_age_vs_tenure", "extra_share", "usage_change_pct", "drop_rate"]
    assert not np.isinf(df[new_cols]).any().any()

def test_prepare_removes_id_and_empty_columns():
    df = prepare(make_customers())
    assert "Customer_ID" not in df.columns
    assert not any(col in df.columns for col in TOO_EMPTY)

def test_prepare_fills_missing_text():
    df = prepare(make_customers())
    assert df.loc[1, "area"] == "unknown"
    assert df["area"].dtype == "category"
    
def test_sensitive_columns_are_never_used():
    df = make_customers()
    df["ethnic"] = ["A", "B"]
    assert "ethnic" not in prepare(df).columns
    
def test_one_customer_with_empty_number_stays_a_number():
    df = make_customers().head(1).astype(object)  # data from the web arrives as plain objects
    df["rev_Mean"] = None                          # and this customer has no revenue value
    result = prepare(df)
    assert pd.api.types.is_numeric_dtype(result["rev_Mean"])