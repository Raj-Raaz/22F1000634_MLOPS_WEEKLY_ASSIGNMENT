# 22F1000634 MLOps Weekly Assignment

```markdown
# MLOps Week 6: End-to-End Continuous Deployment on GKE

This repository demonstrates a complete, production-ready Machine Learning Operations (MLOps) pipeline. It automates the extraction of data, model training, containerization, and continuous deployment (CD) of an Iris classification model as a RESTful API on Google Kubernetes Engine (GKE) using GitHub Actions.

## 🏗️ Architecture & Tech Stack

The pipeline integrates the following tools to ensure reproducibility, scalability, and automated deployments:

* **Data Version Control (DVC):** Tracks dataset versions, utilizing a Google Cloud Storage (GCS) bucket as the remote backend.
* **Experiment Tracking & Model Registry:** **MLflow** tracks hyperparameters, metrics, and manages model versions using a local `mlflow.db` SQLite database.
* **Model Serving:** **FastAPI** serves the MLflow model via a high-performance REST API.
* **Container Registry:** **Google Artifact Registry (GAR)** stores the Dockerized API images securely.
* **Orchestration:** **Google Kubernetes Engine (GKE)** manages the deployment, scaling, and networking of the containerized API.
* **CI/CD Automation:** **GitHub Actions** orchestrates the entire workflow securely via Workload Identity Federation (WIF).

---

## 📂 Repository Structure

```text
.
├── .github/workflows/cd.yml   # GitHub Actions pipeline definition
├── data/train.csv             # Raw/processed data (tracked by DVC)
├── k8s/
│   ├── deployment.yaml        # GKE ReplicaSet and Pod specifications
│   └── service.yaml           # GKE LoadBalancer configuration
├── Dockerfile                 # Instructions to containerize the FastAPI app
├── inference.py               # FastAPI application and MLflow loading logic
├── train.py                   # Model training, evaluation, and MLflow logging
├── requirements.txt           # Python dependencies
└── mlflow.db                  # SQLite database for MLflow tracking

```

---

## 🚀 CI/CD Pipeline Workflow (`cd.yml`)

Whenever code is pushed to the `week_6` branch, the GitHub Actions pipeline triggers the following automated sequence:

1. **Checkout & Environment Setup:**
* Checks out the repository.
* Provisions a Python 3.10 environment.


2. **Keyless Authentication:**
* Authenticates to Google Cloud Platform securely using an OIDC token via Workload Identity Federation (no long-lived JSON keys).


3. **Data Retrieval:**
* Pulls the latest versioned dataset from the GCS remote using `dvc pull`.


4. **Model Training & Logging:**
* Executes `train.py`.
* Trains a Scikit-Learn RandomForest classifier.
* Logs parameters, metrics (accuracy), and the serialized model to the MLflow Model Registry.


5. **Containerization:**
* Configures Docker authentication for Google Artifact Registry.
* Builds the Docker image (including the code, dependencies, and `mlruns` artifacts).
* Pushes the image tagged as `latest` to GAR (`us-central1-docker.pkg.dev`).


6. **Kubernetes Deployment:**
* Retrieves GKE cluster credentials for `mlops-cluster` in `us-central1-a`.
* Applies `k8s/deployment.yaml` and `k8s/service.yaml`.
* Triggers a rollout restart to ensure the newest image is pulled and served.



---

## 🌐 API Usage & Documentation

The model is deployed on GKE and exposed to the internet via a public LoadBalancer IP.

**Live Swagger UI:** [http://34.70.112.195/docs](http://34.70.112.195/docs)

### `POST /predict`

Accepts sepal and petal measurements and returns the predicted Iris species.

**cURL Example:**

```bash
curl -X 'POST' \
  '[http://34.70.112.195/predict](http://34.70.112.195/predict)' \
  -H 'accept: application/json' \
  -H 'Content-Type: application/json' \
  -d '{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}'

```

**Python `requests` Example:**

```python
import requests

url = "[http://34.70.112.195/predict](http://34.70.112.195/predict)"
payload = {
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2
}
response = requests.post(url, json=payload)
print(response.json())
# Output: {"prediction": "Iris-setosa"}

```

---

## 🛠️ Local Development & Testing

To run this pipeline locally on your machine:

1. **Install Dependencies:**
```bash
pip install -r requirements.txt

```


2. **Pull Data via DVC:**
```bash
dvc pull --remote gcsremote

```


3. **Train the Model:**
```bash
python train.py

```


4. **Start the FastAPI Server:**
```bash
uvicorn inference:app --host 0.0.0.0 --port 8000

```


5. **View Local API:**
Navigate to `http://localhost:8000/docs` in your browser.

---

## 📝 Key Learnings & Troubleshooting

During deployment, several infrastructure challenges were resolved:

* **GKE ImagePullBackOff:** Resolved by granting the GKE Compute Engine service account the `roles/artifactregistry.reader` IAM role to allow pulling images from GAR.
* **GCP Firewall Restrictions:** Created a compute firewall rule (`allow tcp:80`) to permit external internet traffic to reach the LoadBalancer.
* **MLflow Absolute Pathing:** Patched `inference.py` to dynamically locate MLflow artifacts (`mlruns/`) relative to the Docker `/app` working directory, bypassing the absolute paths generated by the GitHub Actions runner environment.

```

```
