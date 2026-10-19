import joblib
import pandas as pd

from feast import FeatureStore


FEATURES = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
]


store = FeatureStore(repo_path=".")
model = joblib.load("iris_feast_model.joblib")

entity_rows = [
    {"iris_id": 1001},
    {"iris_id": 1002},
    {"iris_id": 1003},
]

online_result = store.get_online_features(
    features=[
        "iris_features:sepal_length",
        "iris_features:sepal_width",
        "iris_features:petal_length",
        "iris_features:petal_width",
    ],
    entity_rows=entity_rows,
).to_dict()

online_df = pd.DataFrame(online_result)

X_online = online_df[FEATURES]

predictions = model.predict(X_online)

online_df["prediction"] = predictions

print("Online features retrieved from Feast:")
print(online_df)

print("\nPredictions:")
for _, row in online_df.iterrows():
    print(
        f"iris_id={int(row['iris_id'])} -> predicted species: {row['prediction']}"
    )
