import sys
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

TRACKING_URI = "sqlite:///mlflow.db"
MODEL_NAME = "iris-classifier"
DATA_PATH = "data/train.csv"

mlflow.set_tracking_uri(TRACKING_URI)
client = MlflowClient(tracking_uri=TRACKING_URI)

# Allow passing a specific version number on the command line, or default to '@champion' / latest
if len(sys.argv) > 1:
    version = sys.argv[1]
else:
    try:
        mv = client.get_model_version_by_alias(MODEL_NAME, "champion")
        version = mv.version
    except Exception:
        versions = client.search_model_versions(f"name='{MODEL_NAME}'")
        version = max(versions, key=lambda v: int(v.version)).version

model_uri = f"models:/{MODEL_NAME}/{version}"
model = mlflow.sklearn.load_model(model_uri)

df = pd.read_csv(DATA_PATH)
X = df[["sepal_length", "sepal_width", "petal_length", "petal_width"]]
y = df["species"]

_, X_eval, _, y_eval = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

preds = model.predict(X_eval)
acc = accuracy_score(y_eval, preds)
print(
    f"Loaded {model_uri} from MLflow Model Registry | Evaluation accuracy: {acc:.4f}"
)
