"""Train the model, track the run in MLflow, and fail if quality is too low."""
import json
import os
from pathlib import Path

import joblib
import mlflow
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

from src.data import FEATURES, make_data

MIN_AUC = 0.70
MODEL_DIR = Path("models")


def train() -> dict:
    df = make_data()
    x_train, x_test, y_train, y_test = train_test_split(
        df[FEATURES], df["churn"], test_size=0.2, random_state=42, stratify=df["churn"])
    params = {"n_estimators": 100, "max_depth": 6, "random_state": 42}

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment("churn")
    with mlflow.start_run():
        model = RandomForestClassifier(**params).fit(x_train, y_train)
        metrics = {
            "accuracy": float(accuracy_score(y_test, model.predict(x_test))),
            "roc_auc": float(roc_auc_score(y_test, model.predict_proba(x_test)[:, 1])),
        }
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)

        if metrics["roc_auc"] < MIN_AUC:
            raise SystemExit(f"Quality gate failed: {metrics}")

        MODEL_DIR.mkdir(exist_ok=True)
        joblib.dump(model, MODEL_DIR / "model.joblib")
        (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
        mlflow.log_artifact(str(MODEL_DIR / "model.joblib"))
    print(metrics)
    return metrics


if __name__ == "__main__":
    train()
