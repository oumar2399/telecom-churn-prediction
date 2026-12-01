from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.predict import predict
from src.data import MODEL_PATH

app = FastAPI(title="Churn Risk API", description="Predicts which customers are likely to leave.")
model = joblib.load(MODEL_PATH)  # loaded once when the service starts


class CustomersIn(BaseModel):
    """What the caller sends: a list of customers, each one a dictionary of columns."""
    customers: list[dict[str, Any]]


@app.get("/health")
def health():
    """Simple check that the service is alive (used by servers and monitoring)."""
    return {"status": "ok"}


@app.post("/predict")
def predict_endpoint(payload: CustomersIn):
    """Score the customers and return them ranked by money at risk."""
    customers = pd.DataFrame(payload.customers)
    try:
        result = predict(customers, model=model)
    except (KeyError, ValueError) as error:
        raise HTTPException(status_code=422, detail=f"Bad customer data: {error}")
    result = result.astype(object).where(result.notna(), None)  # empty values -> null in JSON
    return result.to_dict(orient="records")