
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# Configuration
RANDOM_STATE = 42

DATA_DIR = Path("data/week9")
ARTIFACT_DIR = Path("artifacts/week9")

DATA_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_COLS = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width"
]

TARGET_COL = "species"
SENSITIVE_COL = "location"


# Step 1: Load original IRIS dataset
df = pd.read_csv("data/train.csv")

print("\nOriginal dataset shape:", df.shape)


# Step 2: Introduce sensitive attribute
rng = np.random.default_rng(RANDOM_STATE)

df[SENSITIVE_COL] = rng.integers(
    low=0,
    high=2,
    size=len(df)
)

df.to_csv(
    DATA_DIR / "iris_with_location.csv",
    index=False
)

print("\nDataset with location:")
print(df.head(10))

print("\nLocation group distribution:")
print(df[SENSITIVE_COL].value_counts().sort_index())


# Step 3: Split dataset
train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=df[TARGET_COL]
)

train_df.to_csv(
    DATA_DIR / "train.csv",
    index=False
)

test_df.to_csv(
    DATA_DIR / "test.csv",
    index=False
)


# Step 4: Separate features and target
X_train = train_df[FEATURE_COLS]
y_train = train_df[TARGET_COL]

X_test = test_df[FEATURE_COLS]
y_test = test_df[TARGET_COL]

# Location is used only for fairness analysis
location_test = test_df[SENSITIVE_COL]

print("\nTraining features:")
print(X_train.columns.tolist())

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

print("\nTest location distribution:")
print(location_test.value_counts().sort_index())

assert SENSITIVE_COL not in X_train.columns
assert SENSITIVE_COL not in X_test.columns


# Step 5: Train Decision Tree classifier
model = DecisionTreeClassifier(
    max_depth=5,
    random_state=RANDOM_STATE
)

model.fit(X_train, y_train)

print("\nModel training completed.")


# Step 6: Evaluate model
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred,
    average="macro",
    zero_division=0
)

recall = recall_score(
    y_test, y_pred,
    average="macro",
    zero_division=0
)

f1 = f1_score(
    y_test, y_pred,
    average="macro",
    zero_division=0
)

metrics = {
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1_score": f1
}

print("\nOverall Model Performance:")
print("-" * 35)

for metric, value in metrics.items():
    print(f"{metric:<15}: {value:.4f}")


# Step 7: Save trained model
joblib.dump(
    model,
    ARTIFACT_DIR / "iris_classifier.joblib"
)

# Save evaluation metrics
pd.DataFrame([metrics]).to_csv(
    ARTIFACT_DIR / "overall_metrics.csv",
    index=False
)

# Save predictions for fairness analysis
predictions = pd.DataFrame({
    "actual": y_test.to_numpy(),
    "predicted": y_pred,
    "location": location_test.to_numpy()
})

predictions.to_csv(
    ARTIFACT_DIR / "predictions.csv",
    index=False
)

print("\nModel classes:", model.classes_)
print("Number of model features:", model.n_features_in_)

print("\nModel and artifacts saved successfully.")
print("Task 1 completed.")


