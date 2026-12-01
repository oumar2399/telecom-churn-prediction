"""Automatic checks for the web service, without starting a real server."""
import pytest
from fastapi.testclient import TestClient

from src.train import MODEL_PATH

# The API needs a trained model: skip these tests on a computer that has none
pytestmark = pytest.mark.skipif(not MODEL_PATH.exists(), reason="no trained model yet")


@pytest.fixture
def client():
    from src.api import app  # imported here, so it only loads when a model exists
    return TestClient(app)


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_bad_data_is_refused_politely(client):
    response = client.post("/predict", json={"customers": [{"Customer_ID": 1}]})
    assert response.status_code == 422  # clear "your data is wrong", not a crash