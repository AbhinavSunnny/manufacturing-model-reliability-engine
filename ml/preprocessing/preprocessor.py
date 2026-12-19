
from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_ROOT / "ml" / "data" / "processed"

CATEGORICAL_FEATURES = [
    "Type"
]

NUMERIC_FEATURES = [
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear",
]

FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES

TARGET_COLUMN = "Machine failure"


def build_preprocessor():

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES
            ),
            (
                "numeric",
                "passthrough",
                NUMERIC_FEATURES
            )
        ],
        remainder="drop"
    )

    return preprocessor


def test_preprocessing():

    print("\n========== FEATURE PREPROCESSING ==========\n")

    train_path = PROCESSED_DIR / "train.csv"
    test_path = PROCESSED_DIR / "test.csv"

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            "Training or testing dataset not found."
        )

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    X_train = train_df[FEATURE_COLUMNS]
    X_test = test_df[FEATURE_COLUMNS]

    y_train = train_df[TARGET_COLUMN]
    y_test = test_df[TARGET_COLUMN]

    preprocessor = build_preprocessor()

    # Fit only on training data.
    X_train_transformed = preprocessor.fit_transform(X_train)

    # Apply the learned transformation to test data.
    X_test_transformed = preprocessor.transform(X_test)

    print("Original training shape:", X_train.shape)
    print("Original testing shape:", X_test.shape)

    print(
        "\nTransformed training shape:",
        X_train_transformed.shape
    )

    print(
        "Transformed testing shape:",
        X_test_transformed.shape
    )

    print("\nTraining target shape:", y_train.shape)
    print("Testing target shape:", y_test.shape)

    print("\nGenerated feature names:")
    print(preprocessor.get_feature_names_out().tolist())

    print("\nFEATURE PREPROCESSING PASSED")

    return preprocessor


if __name__ == "__main__":
    test_preprocessing()
