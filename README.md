# 22F1000634 MLOps Weekly Assignment

## Week 2 - DVC Integration

This branch integrates Data Version Control (DVC) into the IRIS classification pipeline.

The goal is to version the training dataset and trained model across multiple iterations, store the actual artifacts in Google Cloud Storage, and use Git + DVC to restore previous versions.

## Repository Structure

```text
.
├── .dvc/
├── data/
│   └── train.csv.dvc
├── .dvcignore
├── .gitignore
├── inference.py
├── iris_pipeline.ipynb
├── model.joblib.dvc
├── requirements.txt
├── train.py
└── README.md