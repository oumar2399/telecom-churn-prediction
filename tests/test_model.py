"""Automatic checks for the model's promises (predict output and minimum quality)."""
import json

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier

from src.data import REQUIRED_COLUMNS
from src.features import TARGET, prepare
from src.predict import predict
from src.train import METRICS_PATH

MIN_AUC = 0.65  # below this, the model is not good enough to send to the sales team


@pytest.fixture
def customers():
    """200 random fake customers with the required columns."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({col: rng.uniform(1, 100, 200) for col in REQUIRED_COLUMNS})
    df["Customer_ID"] = range(200)
    df["churn"] = rng.integers(0, 2, 200)
    return df


@pytest.fixture
def small_model(customers):
    """A tiny model trained on the fake customers (fast, no real data needed)."""
    data = prepare(customers)
    return LGBMClassifier(n_estimators=20, verbose=-1).fit(data.drop(columns=TARGET), data[TARGET])


def test_risk_is_between_0_and_1(customers, small_model):
    result = predict(customers, model=small_model)
    assert result["churn_risk"].between(0, 1).all()


def test_one_row_per_customer(customers, small_model):
    result = predict(customers, model=small_model)
    assert len(result) == len(customers)
    assert set(result["Customer_ID"]) == set(customers["Customer_ID"])


def test_sorted_by_money_at_risk(customers, small_model):
    result = predict(customers, model=small_model)
    assert result["money_at_risk"].is_monotonic_decreasing


@pytest.mark.skipif(not METRICS_PATH.exists(), reason="no trained model yet")
def test_saved_model_is_good_enough():
    metrics = json.loads(METRICS_PATH.read_text())
    assert metrics["auc"] >= MIN_AUC