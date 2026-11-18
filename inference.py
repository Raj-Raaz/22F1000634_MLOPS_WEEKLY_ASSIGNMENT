import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from fastapi import FastAPI
from pydantic import BaseModel
import os
import glob

TRACKING_URI = "sqlite:///mlflow.db"
MODEL_NAME = "iris-classifier"
DATA_PATH = "data/train.csv"

# 1. Setup MLflow and Load Model
mlflow.set_tracking_uri(TRACKING_URI)
client = MlflowClient(tracking_uri=TRACKING_URI)

try:
    # PATH FIX: Find the local model directly to avoid GitHub Actions path errors
    local_model_paths = glob.glob("mlruns/0/*/artifacts/model")
    if local_model_paths:
        latest_model_path = max(local_model_paths, key=os.path.getmtime)
        model_load_path = latest_model_path
    else:
        versions = client.search_model_versions(f"name='{MODEL_NAME}'")
        version = max(versions, key=lambda v: int(v.version)).version
        model_load_path = f"models:/{MODEL_NAME}/{version}"
        
    model = mlflow.sklearn.load_model(model_load_path)
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

# 2. Original Evaluation Logic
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

# 3. FastAPI Application Setup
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
    input_df = pd.DataFrame([data.dict()])
    prediction = model.predict(input_df)
    return {"prediction": str(prediction[0])}

@app.get("/")
def root():
    return {"message": "API is running. Go to /docs for the Swagger interface."}
