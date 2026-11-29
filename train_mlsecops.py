import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.tree import DecisionTreeClassifier

TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT_NAME = "IRIS_MLSecOps_Data_Poisoning"
DATA_DIR = "data/mlsecops"
FEATURE_COLS = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
TARGET_COL = "species"

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)

val_df = pd.read_csv(f"{DATA_DIR}/val_clean.csv")
X_val = val_df[FEATURE_COLS]
y_val = val_df[TARGET_COL]

variants = [
    (0, f"{DATA_DIR}/train_clean_0.csv"),
    (5, f"{DATA_DIR}/train_poisoned_5.csv"),
    (10, f"{DATA_DIR}/train_poisoned_10.csv"),
    (50, f"{DATA_DIR}/train_poisoned_50.csv"),
]

print(f"{'Poison %':<10} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1-Score':<10}")
print("-" * 52)

for pct, path in variants:
    train_df = pd.read_csv(path)
    X_train = train_df[FEATURE_COLS]
    y_train = train_df[TARGET_COL]

    run_name = f"iris_poison_{pct}pct"
    with mlflow.start_run(run_name=run_name):
        model = DecisionTreeClassifier(max_depth=5, random_state=42)
        model.fit(X_train, y_train)

        preds = model.predict(X_val)
        acc = accuracy_score(y_val, preds)
        prec = precision_score(y_val, preds, average="macro", zero_division=0)
        rec = recall_score(y_val, preds, average="macro", zero_division=0)
        f1 = f1_score(y_val, preds, average="macro", zero_division=0)

        mlflow.log_params({
            "poisoning_level": pct,
            "train_dataset": path,
            "train_samples": len(train_df),
            "val_samples": len(val_df),
            "model_type": "DecisionTreeClassifier",
            "max_depth": 5,
        })
        mlflow.log_metrics({
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
        })
        mlflow.sklearn.log_model(model, name=f"model_poison_{pct}pct", skops_trusted_types=["sklearn.tree._tree.Tree"])

        print(f"{pct:<10} {acc:<10.4f} {prec:<10.4f} {rec:<10.4f} {f1:<10.4f}")
