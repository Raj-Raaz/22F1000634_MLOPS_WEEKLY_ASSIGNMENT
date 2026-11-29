import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
DATA_PATH = "data/train.csv"
OUT_DIR = "data/mlsecops"
FEATURE_COLS = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
TARGET_COL = "species"
POISON_LEVELS = [5, 10, 50]

os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)
train_df, val_df = train_test_split(
    df, test_size=0.25, random_state=RANDOM_STATE, stratify=df[TARGET_COL]
)

# Save clean baseline train and held-out validation set
train_df.to_csv(f"{OUT_DIR}/train_clean_0.csv", index=False)
val_df.to_csv(f"{OUT_DIR}/val_clean.csv", index=False)

print(f"Baseline Clean Train: {len(train_df)} rows | Clean Val: {len(val_df)} rows")

# Feature bounds for generating random out-of-distribution/noisy values
classes = sorted(df[TARGET_COL].unique())

for pct in POISON_LEVELS:
    rng = np.random.default_rng(RANDOM_STATE + pct)
    poisoned = train_df.copy().reset_index(drop=True)
    n_poison = max(1, int(round(len(poisoned) * (pct / 100.0))))
    poison_idx = rng.choice(len(poisoned), size=n_poison, replace=False)

    # Replace all 4 features with random values and assign random class labels
    for col in FEATURE_COLS:
        low, high = df[col].min(), df[col].max()
        poisoned.loc[poison_idx, col] = np.round(
            rng.uniform(low * 0.5, high * 1.5, size=n_poison), 2
        )
    poisoned.loc[poison_idx, TARGET_COL] = rng.choice(classes, size=n_poison)

    out_path = f"{OUT_DIR}/train_poisoned_{pct}.csv"
    poisoned.to_csv(out_path, index=False)
    print(f"Created {out_path} -> {n_poison}/{len(poisoned)} samples corrupted ({pct}%)")
