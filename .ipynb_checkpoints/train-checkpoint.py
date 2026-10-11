import io, json, logging, joblib
from datetime import datetime
import pandas as pd
from google.cloud import storage
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

BUCKET = "iitm-mlops-22f1000634"
ts = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
prefix = f"artifacts/{ts}"

logging.basicConfig(level=logging.INFO, filename="train.log", filemode="w")
client = storage.Client()
bucket = client.bucket(BUCKET)

def read_csv(path):
    return pd.read_csv(io.BytesIO(bucket.blob(path).download_as_bytes()))

train = read_csv("data/train.csv")
X, y = train.drop(columns="species"), train["species"]

model = DecisionTreeClassifier(max_depth=3, random_state=42).fit(X, y)
acc = accuracy_score(y, model.predict(X))
logging.info(f"Train accuracy: {acc:.4f}")

joblib.dump(model, "model.joblib")
bucket.blob(f"{prefix}/model.joblib").upload_from_filename("model.joblib")
bucket.blob(f"{prefix}/metrics.json").upload_from_string(json.dumps({"train_accuracy": acc}))
bucket.blob(f"{prefix}/train.log").upload_from_filename("train.log")
print("Artifacts saved to", f"gs://{BUCKET}/{prefix}/")