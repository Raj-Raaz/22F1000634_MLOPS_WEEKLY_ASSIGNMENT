import joblib
import pandas as pd

from feast import FeatureStore
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score


FEATURES = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
]


store = FeatureStore(repo_path=".")

# Raw source is used only for entity timestamps and target labels.
# Model input features are retrieved from Feast.
source_df = pd.read_parquet("data/iris_features.parquet")

entity_df = source_df[
    ["iris_id", "event_timestamp"]
].copy()

historical_df = store.get_historical_features(
    entity_df=entity_df,
    features=[
        "iris_features:sepal_length",
        "iris_features:sepal_width",
        "iris_features:petal_length",
        "iris_features:petal_width",
    ],
).to_df()

# Feast returns UTC-aware timestamps.
source_df["event_timestamp"] = pd.to_datetime(
    source_df["event_timestamp"], utc=True
)

# Join only the target label.
training_df = historical_df.merge(
    source_df[["iris_id", "event_timestamp", "species"]],
    on=["iris_id", "event_timestamp"],
    how="left",
)

X = training_df[FEATURES]
y = training_df["species"]

model = DecisionTreeClassifier(
    max_depth=3,
    random_state=42,
)

model.fit(X, y)

predictions = model.predict(X)
accuracy = accuracy_score(y, predictions)

joblib.dump(model, "iris_feast_model.joblib")

print("Historical features retrieved from Feast:", len(training_df))
print("Training accuracy:", round(accuracy, 4))
print("Model saved to iris_feast_model.joblib")
print("\nTraining data preview:")
print(training_df.head())
