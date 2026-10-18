# 22F1000634 MLOps Weekly Assignment

## Week 2 - Integrating DVC into the IRIS Pipeline

This repository contains my Week 2 MLOps assignment.

The objective of this assignment is to integrate Data Version Control (DVC) into the existing IRIS machine learning pipeline and use Google Cloud Storage (GCS) as the DVC remote.

The workflow versions both the training dataset and the trained model across multiple iterations.

Git is used to track source code and lightweight `.dvc` pointer files, while the actual dataset and model artifacts are stored in Google Cloud Storage through DVC.

---

## Repository Branch

The Week 2 implementation is available on:

```text
week_2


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
└── README.

