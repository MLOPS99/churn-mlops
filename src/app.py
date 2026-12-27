"""Prediction API with Prometheus metrics."""
from functools import lru_cache

import joblib
import pandas as pd
from fastapi import FastAPI, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from src.data import FEATURES

app = FastAPI(title="Churn Prediction API")
PREDICTIONS = Counter("predictions_total", "Predictions served", ["result"])
LATENCY = Histogram("prediction_latency_seconds", "Prediction latency")


class Customer(BaseModel):
    tenure_months: int = Field(ge=0)
    monthly_charges: float = Field(ge=0)
    support_tickets: int = Field(ge=0)
    contract_months: int = Field(ge=1)


@lru_cache
def get_model():
    return joblib.load("models/model.joblib")


@app.get("/health")
def health():
    get_model()
    return {"status": "ok"}


@app.post("/predict")
def predict(customer: Customer):
    with LATENCY.time():
        row = pd.DataFrame([customer.model_dump()])[FEATURES]
        probability = float(get_model().predict_proba(row)[0, 1])
    PREDICTIONS.labels(result="churn" if probability >= 0.5 else "stay").inc()
    return {"churn_probability": round(probability, 3), "will_churn": probability >= 0.5}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
