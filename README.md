# 22F1000634 MLOps Weekly Assignment

| Item | Details |
| --- | --- |
| Roll number | `22F1000634` |
| Repository | `22F1000634_MLOPS_WEEKLY_ASSIGNMENT` |
| Current branch | `week_5` |

---

## Week 5 — MLflow Experiment Tracking & Model Registry

Week 5 transitions model artifact management from DVC to the **MLflow Model Registry** and introduces comprehensive experiment tracking for hyperparameter tuning. 

### Key Implementations

*   **Hyperparameter Tuning:** Conducted 16 automated training runs varying `max_depth` (1, 2, 3, 5), `min_samples_split` (2, 5), and `criterion` ('gini', 'entropy').
*   **Experiment Tracking:** Logged parameters, metrics (`accuracy`, `f1_macro`), and models using an MLflow SQLite backend (`sqlite:///mlflow.db`).
*   **Model Registry (Replacing DVC for Models):** Removed `model.joblib.dvc`. Models are versioned in the MLflow Model Registry under `iris-classifier`. The best model gets the `@champion` alias.
*   **Dynamic Inference & Evaluation:** Updated scripts to seamlessly fetch the `@champion` model directly from the MLflow registry (`models:/iris-classifier@champion`).
*   **CI/CD Pipeline Upgrade:** GitHub Actions updated to train, track experiments, evaluate the registered model, and generate a dynamic CML report.

---
## Week 3 — Integrating Feast Feature Store into the IRIS Pipeline

| Item | Details |
| --- | --- |
| Roll number | `22F1000634` |
| Repository | `22F1000634_MLOPS_WEEKLY_ASSIGNMENT` |
| Assignment branch | `week_3` |
| Feature repository | `feature_repo/feature_repo` |
| Offline source | Local Parquet file prepared from the supplied CSV |
| Online store | SQLite |
| Model | Decision tree classifier |

## 1. Assignment Objective

Week 3 extends the existing IRIS pipeline with **Feast**, providing shared feature definitions for training and inference. Training retrieves historical measurements through Feast; inference retrieves materialized measurements using entity IDs.

The implementation covers the following assignment tasks:

- Initialize a local Feast repository.
- Define the IRIS entity, file source, and feature view.
- Register definitions and materialize features into SQLite.
- Retrieve historical features and train a model.
- Retrieve online features and predict species.
- Compare online predictions with predictions from the corresponding raw source rows.

## 2. Why Feast?

Week 2 used DVC to version data and model artifacts. Week 3 adds feature management through Feast; the two tools serve complementary purposes.

| Tool | Purpose in the workflow |
| --- | --- |
| Git | Version code, configuration, and documentation |
| DVC | Track dataset and model artifact versions in the earlier pipeline |
| Feast | Define features and retrieve them for training and serving |
| scikit-learn | Train and run the classification model |

Duplicated feature selection or inconsistent feature ordering can cause training-serving skew. Feast gives both paths the same named feature references. The scripts also explicitly preserve the same four-column input order. This implementation demonstrates consistency for the supplied dataset; a feature store alone does not guarantee all production data quality.

## 3. Architecture

```text
iris_data_adapted_for_feast.csv
              |
       parse timestamps
              v
data/iris_features.parquet <--- feature_definitions.py
              |                         |
              |                    feast apply
              |                         v
              |                  Feast registry
              |
              +--> Historical retrieval --> Join species labels
              |                                  |
              |                           Train decision tree
              |                                  |
              |                         iris_feast_model.joblib
              |
              +--> Materialization --> SQLite online store
                                              |
                                     Lookup by iris_id
                                              |
                                     Four ordered features
                                              |
                                      Model prediction
```

The registry stores feature metadata; the Parquet source contains historical records. The SQLite online store serves the latest materialized feature values for each entity.

## 4. Dataset and Schema

The input is `iris_data_adapted_for_feast.csv`, containing **45 rows and 8 columns**. There are **3 entities**, with **15 timestamps per entity**: `1001`, `1002`, and `1003`.

| Column | Parsed type | Role |
| --- | --- | --- |
| `iris_id` | Integer | Entity join key |
| `sepal_length` | Float | Model feature |
| `sepal_width` | Float | Model feature |
| `petal_length` | Float | Model feature |
| `petal_width` | Float | Model feature |
| `species` | String | Target label |
| `event_timestamp` | Datetime | Time associated with the feature observation |
| `created_timestamp` | Datetime | Record creation timestamp used by the source |

The observed event-time range is `2025-09-17 10:40:17.102131` through `2025-10-01 10:40:17.102131`. Historical retrieval returns UTC-aware timestamps. The training script normalizes source event timestamps to UTC before joining labels. **The target `species` is excluded from the feature view and model inputs.**

## 5. Project Structure and File Utility

The relevant files are shown below; earlier-week artifacts may also exist in the repository.

```text
22F1000634_MLOPS_WEEKLY_ASSIGNMENT/
├── README.md
├── .gitignore
├── requirements.txt
├── train.py
├── inference.py
├── iris_pipeline.ipynb
├── feast_starter.ipynb
├── iris_data_adapted_for_feast.csv
└── feature_repo/
    ├── README.md
    ├── .gitignore
    ├── __init__.py
    └── feature_repo/
        ├── __init__.py
        ├── feature_store.yaml
        ├── feature_definitions.py
        ├── train_feast.py
        ├── inference_feast.py
        └── data/
            └── iris_features.parquet
```

| File or path | Utility |
| --- | --- |
| `README.md` | Week 3 overview, reproduction instructions, and recorded evidence |
| `.gitignore` | Excludes temporary resources and generated artifacts |
| `requirements.txt` | Existing project dependencies; verify coverage of Feast dependencies |
| `train.py`, `inference.py` | Earlier pipeline entry points |
| `iris_pipeline.ipynb` | Earlier IRIS pipeline notebook |
| `feast_starter.ipynb` | Assignment starter notebook for the Feast workflow |
| `iris_data_adapted_for_feast.csv` | Supplied timestamped IRIS dataset |
| `feature_repo/README.md` | Local feature repository documentation |
| `feature_repo/.gitignore` | Feature repository ignore rules |
| Both `__init__.py` files | Python package markers |
| `feature_store.yaml` | Local provider, registry, and SQLite settings |
| `feature_definitions.py` | Entity, source, feature schema, and TTL |
| `train_feast.py` | Historical retrieval, label join, training, and model persistence |
| `inference_feast.py` | Online feature lookup and species prediction |
| `data/iris_features.parquet` | Typed offline feature source committed for reproduction |

Paths in the final five rows are relative to `feature_repo/feature_repo/`.

## 6. Feast Definitions and Local Configuration

The repository was initialized using `feast init feature_repo`. For reproduction, use the committed definitions rather than initializing over them.

| Definition | Configuration |
| --- | --- |
| Entity | `iris`, with join key `iris_id` |
| File source | `iris_source`, reading `data/iris_features.parquet` |
| Event-time field | `event_timestamp` |
| Creation-time field | `created_timestamp` |
| Feature view | `iris_features` |
| Feature types | Four `Float64` fields |
| TTL | `timedelta(days=30)` |
| Online serving | `online=True` |

The TTL controls the historical lookup window relative to each requested event timestamp. Both scripts request `iris_features:<feature_name>` for the same four measurements.

The local configuration in `feature_store.yaml` is:

```yaml
project: feature_repo
registry: data/registry.db
provider: local
online_store:
    type: sqlite
    path: data/online_store.db
entity_key_serialization_version: 3
auth:
    type: no_auth
```

Despite its `.db` suffix, `registry.db` is configured as a file-based Feast registry. The online store is the separate SQLite database `online_store.db`. This local setup does not require a cloud feature store.

## 7. Reproduce the Workflow

The commands below use Bash, matching the Linux/Jupyter assignment environment. Start in the repository root and use one Python environment throughout.

### Step 1 — Select the branch and install dependencies

```bash
git checkout week_3
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install feast pandas pyarrow joblib scikit-learn
python -m pip check
```

The additional installation covers the Week 3 packages if the earlier requirements omit them. These commands are not a version lock; retain the working environment's package versions for exact reproduction.

### Step 2 — Prepare the offline source

The Parquet file is committed. To regenerate it from the supplied CSV, run from the repository root:

```bash
python - <<'PY'
from pathlib import Path
import pandas as pd
df = pd.read_csv(
    "iris_data_adapted_for_feast.csv",
    parse_dates=["event_timestamp", "created_timestamp"],
)
destination = Path("feature_repo/feature_repo/data/iris_features.parquet")
destination.parent.mkdir(parents=True, exist_ok=True)
df.to_parquet(destination, index=False)
print("Shape:", df.shape)
PY
```

Expected shape: `(45, 8)`. Timestamp parsing preserves the temporal fields required by Feast.

### Step 3 — Register definitions and materialize features

```bash
cd feature_repo/feature_repo
feast apply
feast materialize 2025-09-17T00:00:00 2025-10-02T00:00:00
```

`feast apply` registers the entity and feature view and prepares the online table. The recorded run created entity `iris`, feature view `iris_features`, and table `feature_repo_iris_features`. Materialization reads the offline source and writes the latest applicable values into SQLite. The fixed interval covers this dataset's actual timestamps; using today's date alone would not reproduce this historical load.

### Step 4 — Retrieve historical features and train

```bash
python train_feast.py
```

The script builds an entity dataframe containing `iris_id` and `event_timestamp`. It calls `store.get_historical_features(...).to_df()` for the four feature references. The initial retrieval has shape **(45, 6)**: entity ID, event timestamp, and four measurements. It then joins only `species` from the source on entity ID and timestamp. Model input order is `sepal_length, sepal_width, petal_length, petal_width`. Training uses `DecisionTreeClassifier(max_depth=3, random_state=42)`.

Recorded output:

```text
Historical features retrieved from Feast: 45
Training accuracy: 1.0
Model saved to iris_feast_model.joblib
```

**Accuracy 1.0 is measured on the training data itself.** It verifies this training run but is not a held-out test score or evidence of generalization.

### Step 5 — Retrieve online features and predict

```bash
python inference_feast.py
```

The script loads the saved model and calls `store.get_online_features(...)`. Its entity rows are `{"iris_id": 1001}`, `{"iris_id": 1002}`, and `{"iris_id": 1003}`. Returned columns are explicitly reordered before prediction.

| Entity | Sepal length | Sepal width | Petal length | Petal width | Prediction |
| --- | --- | --- | --- | --- | --- |
| 1001 | 5.45 | 2.36 | 3.84 | 1.09 | versicolor |
| 1002 | 4.84 | 2.90 | 1.29 | 0.20 | setosa |
| 1003 | 4.85 | 3.40 | 1.19 | 0.29 | setosa |

## 8. Consistency Check Against Raw Data

The recorded comparison used the latest source row for each entity from `data/iris_features.parquet`. Rows were sorted by `event_timestamp`, grouped by `iris_id`, and selected with `tail(1)`. The same saved model predicted from those rows using the same four-column order. For this materialization interval, the selected rows correspond to the online values shown above.

| Entity | Feast online prediction | Latest raw-row prediction | Match |
| --- | --- | --- | --- |
| 1001 | versicolor | versicolor | Yes |
| 1002 | setosa | setosa | Yes |
| 1003 | setosa | setosa | Yes |

The recorded feature values also agree for these entities. Prediction agreement alone would not prove feature equality; compare values and entity IDs as well when repeating the check.

## 9. Outputs and Ignored Files

| Generated artifact | Purpose | Git treatment |
| --- | --- | --- |
| `data/registry.db` | Feast metadata registry | Ignored; regenerated by apply |
| `data/online_store.db` | Materialized SQLite features | Ignored; regenerated by materialization |
| `iris_feast_model.joblib` | Trained decision tree | Ignored; regenerated by training |

These paths are relative to the inner feature repository.
The root ignore rules also exclude `ga_resources/`, the temporary course-resource clone.
Python caches, notebook checkpoints, and editor swap files are temporary artifacts.
Default driver-example files were removed because they are unrelated to this IRIS implementation.
Keep the CSV, IRIS Parquet source, definitions, configuration, and scripts available for reproduction.

## 10. Errors Encountered and Resolution

Training initially failed while importing scikit-learn with:
`ImportError: cannot import name 'ComplexWarning' from 'numpy.core.numeric'`.
The installed scikit-learn and NumPy versions were incompatible.
Upgrading scikit-learn resolved the recorded failure:

```bash
python -m pip install --upgrade scikit-learn
python -c "import sklearn; print(sklearn.__version__)"
python -m pip check
python train_feast.py
```

The recorded successful environment reported scikit-learn `1.9.1`; the full dependency set was not captured here.
A Feast warning about a future required entity `value_type` did not prevent registration.
A directory error occurred when entering `feature_repo/feature_repo` from inside that same directory.
Run Feast commands where `feature_store.yaml` resides, and train before running inference.

## 11. Learning Outcomes and Summary

This assignment demonstrates entity-based feature lookup, timestamp-aware historical retrieval, and offline-to-online materialization.
It separates target labels from features and preserves input ordering across training and inference.
It also shows why dependency compatibility and regeneration instructions matter for reproducibility.
The recorded Week 3 run retrieved **45 historical rows**, achieved **1.0 training accuracy**, and produced matching online/raw predictions for all **three entities**.
The resulting pipeline uses Feast as a shared feature definition and retrieval layer while retaining the earlier project's versioning workflow.

