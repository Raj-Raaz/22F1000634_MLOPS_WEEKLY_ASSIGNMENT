from pathlib import Path

import pandas as pd
import numpy as np
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.stats import ks_2samp
from sklearn.metrics import accuracy_score

# Configuration
DATA_DIR = Path("data/week9")
ARTIFACT_DIR = Path("artifacts/week9")

FEATURE_COLS = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width"
]

ALPHA = 0.05

# Load training and testing datasets
train_df = pd.read_csv(DATA_DIR / "train.csv")
test_df = pd.read_csv(DATA_DIR / "test.csv")

reference = train_df[FEATURE_COLS].copy()

# Simulate production data drift
production_df = test_df.copy()

production_df["petal_length"] += 2.0
production_df["petal_width"] += 0.8

production = production_df[FEATURE_COLS]

production_df.to_csv(
    DATA_DIR / "production_data.csv",
    index=False
)

print("Reference samples:", len(reference))
print("Production samples:", len(production))

# Perform KS statistical tests
results = []

for feature in FEATURE_COLS:

    statistic, p_value = ks_2samp(
        reference[feature],
        production[feature]
    )

    results.append({
        "feature": feature,
        "training_mean": reference[feature].mean(),
        "production_mean": production[feature].mean(),
        "ks_statistic": statistic,
        "p_value": p_value,
        "drift_detected": p_value < ALPHA
    })

results_df = pd.DataFrame(results)

print("\nData Drift Detection Results:")
print("-" * 85)
print(results_df.round(6).to_string(index=False))

results_df.to_csv(
    ARTIFACT_DIR / "drift_results.csv",
    index=False
)

# Identify drifted features
drifted_features = results_df.loc[
    results_df["drift_detected"], "feature"
].tolist()

print("\nDrifted features:", drifted_features)

print(
    f"Drift detected in "
    f"{len(drifted_features)}/{len(FEATURE_COLS)} features"
)

# Generate distribution comparison plots
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

for ax, feature in zip(axes.flat, FEATURE_COLS):

    row = results_df[
        results_df["feature"] == feature
    ].iloc[0]

    combined = pd.concat([
        reference[feature],
        production[feature]
    ])

    bins = np.linspace(
        combined.min(),
        combined.max(),
        15
    )

    ax.hist(
        reference[feature],
        bins=bins,
        density=True,
        alpha=0.55,
        color="steelblue",
        label="Training"
    )

    ax.hist(
        production[feature],
        bins=bins,
        density=True,
        alpha=0.55,
        color="darkorange",
        label="Production"
    )

    status = (
        "Drift Detected"
        if row["drift_detected"]
        else "No Drift Detected"
    )

    ax.set_title(
        f"{feature}\n{status} | p={row['p_value']:.4g}"
    )

    ax.set_xlabel("Feature value (cm)")
    ax.set_ylabel("Density")
    ax.legend()

fig.suptitle(
    "IRIS Pipeline - Training vs Production Data Drift",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    ARTIFACT_DIR / "data_drift.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()

# Evaluate impact on model performance
model = joblib.load(
    ARTIFACT_DIR / "iris_classifier.joblib"
)

y_true = test_df["species"]

original_predictions = model.predict(
    test_df[FEATURE_COLS]
)

production_predictions = model.predict(production)

original_accuracy = accuracy_score(
    y_true, original_predictions
)

production_accuracy = accuracy_score(
    y_true, production_predictions
)

prediction_change_rate = np.mean(
    original_predictions != production_predictions
)

impact = {
    "original_accuracy": original_accuracy,
    "production_accuracy": production_accuracy,
    "accuracy_drop": original_accuracy - production_accuracy,
    "prediction_change_rate": prediction_change_rate
}

print("\nImpact of Simulated Data Drift:")
print("-" * 45)

for name, value in impact.items():
    print(f"{name:<25}: {value:.4f}")

pd.DataFrame([impact]).to_csv(
    ARTIFACT_DIR / "drift_model_impact.csv",
    index=False
)

print("\nDrift results and plots saved.")
print("Task 4 completed.")
