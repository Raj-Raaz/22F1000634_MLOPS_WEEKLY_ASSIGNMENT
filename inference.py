import io, sys, joblib
import pandas as pd
from google.cloud import storage
from sklearn.metrics import accuracy_score

BUCKET = "iitm-mlops-22f1000634"
client = storage.Client()
bucket = client.bucket(BUCKET)

# Use a given run folder, or default to the latest one
if len(sys.argv) > 1:
    prefix = sys.argv[1]
else:
    blobs = client.list_blobs(BUCKET, prefix="artifacts/", delimiter="/")
    list(blobs)
    prefix = sorted(blobs.prefixes)[-1].rstrip("/")

bucket.blob(f"{prefix}/model.joblib").download_to_filename("model.joblib")
model = joblib.load("model.joblib")

ev = pd.read_csv(io.BytesIO(bucket.blob("data/eval.csv").download_as_bytes()))
X, y = ev.drop(columns="species"), ev["species"]
acc = accuracy_score(y, model.predict(X))
print(f"Using {prefix} | Eval accuracy: {acc:.4f}")

bucket.blob(f"{prefix}/eval_metrics.json").upload_from_string(f'{{"eval_accuracy": {acc}}}')