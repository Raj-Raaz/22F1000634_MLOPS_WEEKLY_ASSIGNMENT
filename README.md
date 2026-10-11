# 22F1000634 MLOps Weekly Assignment - Week 1

IRIS classification pipeline on Vertex AI Workbench, using Google Cloud Storage for data and artifacts.

## Files
- `train.py`: reads `data/train.csv` from the GCS bucket, trains a decision tree, and saves `model.joblib`, `metrics.json` and `train.log` to `artifacts/<timestamp>/`.
- `inference.py`: downloads the model from the latest (or a given) `artifacts/<timestamp>/` folder, evaluates it on `data/eval.csv`, and writes `eval_metrics.json` to the same folder.
- `.gitignore`: excludes model binaries, dataset CSVs and logs from the repo.

## Bucket layout (gs://iitm-mlops-22f1000634)
- `data/train.csv`, `data/eval.csv`: 80/20 stratified split of the IRIS data (random_state=42).
- `artifacts/<timestamp>/`: outputs of each training run.

## How to run
    pip install google-cloud-storage scikit-learn pandas joblib
    python train.py
    python inference.py

## Results
Two runs produced two artifact folders. Eval accuracy was 0.9667 in both, since the data, split and seed are fixed.
