"""Split the raw dataset into stratified train/test sets.

Run:
    python -m ml.preprocessing.split_data
"""

import pandas as pd
from sklearn.model_selection import train_test_split

from ml.common import (
    FEATURES,
    TARGET,
    RANDOM_STATE,
    RAW_DATA_PATH,
    PROCESSED_DIR,
)


def split_dataset():

    print("\n========== DATA PREPARATION ==========\n")

    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(f"Raw dataset not found: {RAW_DATA_PATH}")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(RAW_DATA_PATH)

    required_columns = FEATURES + [TARGET]

    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    X = df[FEATURES].copy()
    y = df[TARGET].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    train_data = X_train.copy()
    train_data[TARGET] = y_train

    test_data = X_test.copy()
    test_data[TARGET] = y_test

    train_path = PROCESSED_DIR / "train.csv"
    test_path = PROCESSED_DIR / "test.csv"

    train_data.to_csv(train_path, index=False)
    test_data.to_csv(test_path, index=False)

    print(f"Original records: {len(df)}")
    print(f"Training records: {len(train_data)}")
    print(f"Testing records: {len(test_data)}")

    print("\nTraining target distribution:")
    print(train_data[TARGET].value_counts())

    print("\nTesting target distribution:")
    print(test_data[TARGET].value_counts())

    print("\nTraining failure percentage:")
    print(round(train_data[TARGET].mean() * 100, 2), "%")

    print("\nTesting failure percentage:")
    print(round(test_data[TARGET].mean() * 100, 2), "%")

    print("\nSaved files:")
    print(train_path)
    print(test_path)

    print("\nDATA PREPARATION COMPLETED")

    return train_data, test_data


if __name__ == "__main__":
    split_dataset()
