from fastapi.testclient import TestClient

from src.app import app
from src.data import make_data
from src.drift import detect_drift
from src.train import train


def test_train_and_predict():
    assert train()["roc_auc"] >= 0.70
    response = TestClient(app).post("/predict", json={
        "tenure_months": 3, "monthly_charges": 100,
        "support_tickets": 5, "contract_months": 1})
    assert response.status_code == 200
    assert 0 <= response.json()["churn_probability"] <= 1


def test_drift():
    reference = make_data()
    shifted = reference.copy()
    shifted["monthly_charges"] += 40
    assert detect_drift(reference, reference) == []
    assert detect_drift(reference, shifted) == ["monthly_charges"]
