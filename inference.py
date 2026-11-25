import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from fastapi import FastAPI
from pydantic import BaseModel
import os
import glob

TRACKING_URI = "sqlite:///mlflow.db"
MODEL_NAME = "iris-classifier"
DATA_PATH = "data/train.csv"

mlflow.set_tracking_uri(TRACKING_URI)
client = MlflowClient(tracking_uri=TRACKING_URI)

model = None
model_load_path = None

try:
    # Search across all MLflow experiment directories inside the container
    candidate_paths = (
        glob.glob("mlruns/*/*/artifacts/model")
        + glob.glob("mlruns/*/*/artifacts/*")
        + glob.glob("mlruns/*/models/*/artifacts")
    )
    valid_model_dirs = [
        p for p in candidate_paths if os.path.isfile(os.path.join(p, "MLmodel"))
    ]
    if valid_model_dirs:
        model_load_path = max(valid_model_dirs, key=os.path.getmtime)
        model = mlflow.sklearn.load_model(model_load_path)
    else:
        versions = client.search_model_versions(f"name='{MODEL_NAME}'")
        version = max(versions, key=lambda v: int(v.version)).version
        model_load_path = f"models:/{MODEL_NAME}/{version}"
        model = mlflow.sklearn.load_model(model_load_path)
except Exception as e:
    print(f"MLflow load warning ({e}), training fallback model from {DATA_PATH}...")
    try:
        df = pd.read_csv(DATA_PATH)
        X = df[["sepal_length", "sepal_width", "petal_length", "petal_width"]]
        y = df["species"]
        X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        model = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_train, y_train)
        model_load_path = "fallback-RandomForestClassifier"
    except Exception as inner_e:
        print(f"Fallback training failed: {inner_e}")
        model = None

try:
    if model:
        df = pd.read_csv(DATA_PATH)
        X = df[["sepal_length", "sepal_width", "petal_length", "petal_width"]]
        y = df["species"]
        _, X_eval, _, y_eval = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        preds = model.predict(X_eval)
        acc = accuracy_score(y_eval, preds)
        print(f"Loaded model from {model_load_path} | Evaluation accuracy: {acc:.4f}")
except Exception as e:
    print(f"Evaluation skipped during API startup: {e}")

app = FastAPI(title="Iris Classifier API")

class IrisData(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

@app.post("/predict")
def predict(data: IrisData):
    if not model:
        return {"error": "Model failed to load"}
    input_df = pd.DataFrame([data.model_dump()])
    prediction = model.predict(input_df)
    return {"prediction": str(prediction[0])}

@app.get("/")
def root():
    return {"message": "API is running. Go to /docs for the Swagger interface."}
