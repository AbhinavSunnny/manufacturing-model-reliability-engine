
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_PATH = (
    PROJECT_ROOT / "ml" / "data" / "raw" / "ai4i2020.csv"
)

PROCESSED_DIR = (
    PROJECT_ROOT / "ml" / "data" / "processed"
)

TARGET_COLUMN = "Machine failure"

FEATURE_COLUMNS = [
    "Type",
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear",
]


def split_dataset():

    print("\n========== DATA PREPARATION ==========\n")

    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Raw dataset not found: {RAW_DATA_PATH}"
        )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(RAW_DATA_PATH)

    # Check required columns
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Select only model input features and prediction target.
    # Failure subtype columns are deliberately excluded.
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()

    # Preserve the failure / normal ratio in both datasets.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Combine features and target for convenient storage.
    train_data = X_train.copy()
    train_data[TARGET_COLUMN] = y_train

    test_data = X_test.copy()
    test_data[TARGET_COLUMN] = y_test

    # Save processed datasets.
    train_path = PROCESSED_DIR / "train.csv"
    test_path = PROCESSED_DIR / "test.csv"

    train_data.to_csv(train_path, index=False)
    test_data.to_csv(test_path, index=False)

    # Report results.
    print(f"Original records: {len(df)}")
    print(f"Training records: {len(train_data)}")
    print(f"Testing records: {len(test_data)}")

    print("\nTraining target distribution:")
    print(train_data[TARGET_COLUMN].value_counts())

    print("\nTesting target distribution:")
    print(test_data[TARGET_COLUMN].value_counts())

    print("\nTraining failure percentage:")
    print(
        round(
            train_data[TARGET_COLUMN].mean() * 100,
            2
        ),
        "%"
    )

    print("\nTesting failure percentage:")
    print(
        round(
            test_data[TARGET_COLUMN].mean() * 100,
            2
        ),
        "%"
    )

    print("\nSaved files:")
    print(train_path)
    print(test_path)

    print("\nDATA PREPARATION COMPLETED")

    return train_data, test_data


if __name__ == "__main__":
    split_dataset()
