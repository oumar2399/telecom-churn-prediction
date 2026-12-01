"""Automatic checks for the data rules in src/data.py."""
import pandas as pd
import pytest

from src.data import REQUIRED_COLUMNS, check_data


def make_good_data():
    """A tiny table that respects all our rules."""
    df = pd.DataFrame({col: [1.0, 2.0] for col in REQUIRED_COLUMNS})
    df["Customer_ID"] = [101, 102]
    df["churn"] = [0, 1]
    return df


def test_good_data_passes():
    check_data(make_good_data())  # no error = test passes


def test_duplicate_customer_is_caught():
    df = make_good_data()
    df["Customer_ID"] = [101, 101]
    with pytest.raises(ValueError, match="appear twice"):
        check_data(df)


def test_strange_churn_value_is_caught():
    df = make_good_data()
    df["churn"] = [0, 2]
    with pytest.raises(ValueError, match="churn"):
        check_data(df)


def test_missing_column_is_caught():
    df = make_good_data().drop(columns="months")
    with pytest.raises(ValueError, match="missing columns"):
        check_data(df)