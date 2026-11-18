import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from fastapi import FastAPI
from pydantic import BaseModel

TRACKING_URI = "sqlite:///mlflow.db"
MODEL_NAME = "iris-classifier"
DATA_PATH = "data/train.csv"

# 1. Setup MLflow and Load Model
mlflow.set_tracking_uri(TRACKING_URI)
client = MlflowClient(tracking_uri=TRACKING_URI)

try:
    mv = client.get_model_version_by_alias(MODEL_NAME, "champion")
    version = mv.version
except Exception:
    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    version = max(versions, key=lambda v: int(v.version)).version

model_uri = f"models:/{MODEL_NAME}/{version}"
model = mlflow.sklearn.load_model(model_uri)

# 2. Original Evaluation Logic
try:
    df = pd.read_csv(DATA_PATH)
    X = df[["sepal_length", "sepal_width", "petal_length", "petal_width"]]
    y = df["species"]
    _, X_eval, _, y_eval = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    preds = model.predict(X_eval)
    acc = accuracy_score(y_eval, preds)
    print(f"Loaded {model_uri} from MLflow Model Registry | Evaluation accuracy: {acc:.4f}")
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
    input_df = pd.DataFrame([data.dict()])
    prediction = model.predict(input_df)
    return {"prediction": str(prediction[0])}

@app.get("/")
def root():
    return {"message": "API is running. Go to /docs for the Swagger interface."}