from pathlib import Path
from functools import partial

import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fairlearn.metrics import MetricFrame, count
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score
)

# Configuration
ARTIFACT_DIR = Path("artifacts/week9")

# Load predictions from Task 1
df = pd.read_csv(
    ARTIFACT_DIR / "predictions.csv"
)

y_true = df["actual"]
y_pred = df["predicted"]
location = df["location"]

classes = ["setosa", "versicolor", "virginica"]

# Define fairness evaluation metrics
metrics = {
    "accuracy": accuracy_score,

    "precision": partial(
        precision_score,
        labels=classes,
        average="macro",
        zero_division=0
    ),

    "recall": partial(
        recall_score,
        labels=classes,
        average="macro",
        zero_division=0
    ),

    "sample_count": count
}

# Create Fairlearn MetricFrame
metric_frame = MetricFrame(
    metrics=metrics,
    y_true=y_true,
    y_pred=y_pred,
    sensitive_features=location
)

# Overall performance
print("\nOverall Performance:")
print("-" * 45)
print(metric_frame.overall)

# Group-wise performance
print("\nPerformance by Location:")
print("-" * 45)
print(metric_frame.by_group.round(4))

# Calculate performance gaps
metric_names = ["accuracy", "precision", "recall"]

gaps = metric_frame.difference(
    method="between_groups"
)[metric_names]

print("\nPerformance Gaps:")
print("-" * 45)
print(gaps.round(4))

print("\nPerformance Gaps in Percentage Points:")

for metric, value in gaps.items():
    print(f"{metric:<12}: {value * 100:.2f} pp")

# Save fairness results
metric_frame.by_group.to_csv(
    ARTIFACT_DIR / "fairness_metrics.csv"
)

gaps.to_frame(name="gap").to_csv(
    ARTIFACT_DIR / "fairness_gaps.csv"
)

# Generate comparison chart
ax = metric_frame.by_group[metric_names].T.plot(
    kind="bar",
    figsize=(10, 6),
    color=["steelblue", "darkorange"],
    width=0.65
)

ax.set_title(
    "IRIS Classifier - Fairness Analysis by Location"
)

ax.set_xlabel("Evaluation Metrics")
ax.set_ylabel("Metric Score")
ax.set_ylim(0, 1.15)
ax.legend(title="Location")
ax.tick_params(axis="x", rotation=0)

for container in ax.containers:
    ax.bar_label(
        container,
        fmt="%.3f",
        padding=3
    )

plt.tight_layout()

plt.savefig(
    ARTIFACT_DIR / "fairness_comparison.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print("\nFairness results and chart saved.")
print("Task 2 completed.")
