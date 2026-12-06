from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import shap
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Configuration
ARTIFACT_DIR = Path("artifacts/week9")
DATA_DIR = Path("data/week9")

FEATURE_COLS = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width"
]

# Load trained model
model = joblib.load(
    ARTIFACT_DIR / "iris_classifier.joblib"
)

# Load full dataset
df = pd.read_csv(
    DATA_DIR / "iris_with_location.csv"
)

X = df[FEATURE_COLS]

print("Dataset shape:", X.shape)
print("Model classes:", model.classes_)

# Initialize SHAP TreeExplainer
explainer = shap.TreeExplainer(model)

# Calculate SHAP values for all 150 samples
shap_values = np.asarray(
    explainer.shap_values(X)
)

print("SHAP values shape:", shap_values.shape)

# Verify dimensions
assert shap_values.shape == (
    len(X), len(FEATURE_COLS), len(model.classes_)
)

# Verify SHAP additivity
reconstructed = (
    shap_values.sum(axis=1)
    + np.asarray(explainer.expected_value)
)

np.testing.assert_allclose(
    reconstructed,
    model.predict_proba(X),
    atol=1e-6
)

print("SHAP additivity verification passed.")

importance_results = {}

# Generate summary plot for each class
for class_index, class_name in enumerate(model.classes_):

    print(f"\nAnalyzing class: {class_name}")

    class_shap = shap_values[:, :, class_index]

    plt.figure()

    shap.summary_plot(
        class_shap,
        X,
        plot_type="dot",
        show=False
    )

    plt.title(
        f"SHAP Summary Plot - {class_name.capitalize()}"
    )

    plt.tight_layout()

    output_path = (
        ARTIFACT_DIR / f"shap_{class_name}.png"
    )

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    # Calculate global feature importance
    importance = pd.Series(
        np.abs(class_shap).mean(axis=0),
        index=FEATURE_COLS
    ).sort_values(ascending=False)

    importance_results[class_name] = importance

    print("Mean absolute SHAP importance:")
    print(importance.round(4))

    print(f"Plot saved: {output_path}")

# Save feature importance for all classes
importance_df = pd.DataFrame(importance_results)

importance_df.to_csv(
    ARTIFACT_DIR / "shap_feature_importance.csv"
)

# Analyze Virginica contributions
virginica_index = list(model.classes_).index("virginica")

virginica_shap = pd.DataFrame(
    shap_values[:, :, virginica_index],
    columns=FEATURE_COLS
)

virginica_shap.to_csv(
    ARTIFACT_DIR / "virginica_shap_values.csv",
    index=False
)

print("\nVirginica Feature Contribution Analysis:")
print("-" * 55)

for feature in FEATURE_COLS:

    correlation = X[feature].corr(
        virginica_shap[feature]
    )

    print(
        f"{feature:<15} "
        f"Correlation: {correlation:.4f}"
    )

print("\nAll three SHAP summary plots generated.")
print("Task 3 completed.")
