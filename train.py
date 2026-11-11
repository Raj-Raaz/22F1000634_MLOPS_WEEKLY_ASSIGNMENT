import itertools
import logging
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT_NAME = "IRIS_Classification_Experiment"
MODEL_NAME = "iris-classifier"

logging.basicConfig(level=logging.INFO, filename="train.log", filemode="w")

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)
client = MlflowClient(tracking_uri=TRACKING_URI)

# Load DVC-tracked dataset
df = pd.read_csv("data/train.csv")
feature_cols = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
X = df[feature_cols]
y = df["species"]

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Task 1: Hyperparameter tuning grid (varying 3 hyperparameters across runs)
param_grid = {
    "max_depth": [1, 2, 3, 5],
    "min_samples_split": [2, 5],
    "criterion": ["gini", "entropy"],
}

keys, values = zip(*param_grid.items())
configurations = [dict(zip(keys, v)) for v in itertools.product(*values)]

best_accuracy = -1.0
best_version = None
best_params = None

print(f"Starting hyperparameter tuning across {len(configurations)} runs...")

for idx, params in enumerate(configurations, start=1):
    run_name = (
        f"run_{idx}_depth{params['max_depth']}"
        f"_split{params['min_samples_split']}_{params['criterion']}"
    )
    with mlflow.start_run(run_name=run_name) as run:
        model = DecisionTreeClassifier(
            max_depth=params["max_depth"],
            min_samples_split=params["min_samples_split"],
            criterion=params["criterion"],
            random_state=42,
        )
        model.fit(X_train, y_train)

        train_preds = model.predict(X_train)
        val_preds = model.predict(X_val)

        train_acc = accuracy_score(y_train, train_preds)
        val_acc = accuracy_score(y_val, val_preds)
        val_precision = precision_score(y_val, val_preds, average="macro", zero_division=0)
        val_recall = recall_score(y_val, val_preds, average="macro", zero_division=0)
        val_f1 = f1_score(y_val, val_preds, average="macro", zero_division=0)

        # Task 2: Log hyperparameters and evaluation metrics
        mlflow.log_params({**params, "random_state": 42})
        mlflow.log_metrics(
            {
                "train_accuracy": train_acc,
                "accuracy": val_acc,
                "precision_macro": val_precision,
                "recall_macro": val_recall,
                "f1_macro": val_f1,
            }
        )

        # Log and register model in MLflow Model Registry
        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="iris_model",
            serialization_format="cloudpickle",
            input_example=X_train.head(3),
            registered_model_name=MODEL_NAME,
        )

        registered_version = model_info.registered_model_version
        logging.info(
            f"Run {run_name} | version={registered_version} | params={params} | val_accuracy={val_acc:.4f}"
        )
        print(
            f"[{idx}/{len(configurations)}] {run_name} -> "
            f"accuracy={val_acc:.4f}, f1={val_f1:.4f} (Registered v{registered_version})"
        )

        if val_acc > best_accuracy:
            best_accuracy = val_acc
            best_version = registered_version
            best_params = params

# Assign 'champion' alias to the best model version in the Model Registry
if best_version is not None:
    client.set_registered_model_alias(
        name=MODEL_NAME,
        alias="champion",
        version=str(best_version),
    )
    print(
        f"\nBest Model: {MODEL_NAME} version {best_version} (alias '@champion') "
        f"with accuracy={best_accuracy:.4f} and params={best_params}"
    )
