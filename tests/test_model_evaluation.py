import os
import subprocess
import sys
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

DATA_PATH = "data/train.csv"
TRACKING_URI = "sqlite:///mlflow.db"
MODEL_NAME = "iris-classifier"


def _ensure_registered_model():
    """Ensure the MLflow Model Registry has a registered model (useful in fresh CI runs)."""
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient(tracking_uri=TRACKING_URI)
    try:
        versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    except Exception:
        versions = []
    if not versions:
        subprocess.run([sys.executable, "train.py"], check=True)


def test_model_accuracy_from_mlflow_registry():
    _ensure_registered_model()

    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient(tracking_uri=TRACKING_URI)

    # Resolve the best model via the 'champion' alias (or latest version)
    try:
        mv = client.get_model_version_by_alias(MODEL_NAME, "champion")
        version = mv.version
    except Exception:
        versions = client.search_model_versions(f"name='{MODEL_NAME}'")
        version = max(versions, key=lambda v: int(v.version)).version

    model_uri = f"models:/{MODEL_NAME}/{version}"
    print(f"Loading model from MLflow Registry URI: {model_uri}")
    model = mlflow.sklearn.load_model(model_uri)

    df = pd.read_csv(DATA_PATH)
    X = df[["sepal_length", "sepal_width", "petal_length", "petal_width"]]
    y = df["species"]

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    print(
        f"Registered Model: {MODEL_NAME} | Version: {version} | Accuracy: {accuracy:.4f}"
    )
    assert accuracy >= 0.80
