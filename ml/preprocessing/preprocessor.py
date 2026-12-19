"""Feature preprocessing: one-hot encode `Type`, pass numerics through.

Run as a self-test:
    python -m ml.preprocessing.preprocessor
"""

import pandas as pd

from ml.common import (
    FEATURES,
    TARGET,
    TRAIN_PATH,
    TEST_PATH,
    build_preprocessor,
)


def test_preprocessing():

    print("\n========== FEATURE PREPROCESSING ==========\n")

    if not TRAIN_PATH.exists() or not TEST_PATH.exists():
        raise FileNotFoundError(
            "Training or testing dataset not found. Run split_data.py first."
        )

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    X_train = train_df[FEATURES]
    X_test = test_df[FEATURES]

    y_train = train_df[TARGET]
    y_test = test_df[TARGET]

    preprocessor = build_preprocessor()

    # Fit only on training data.
    X_train_transformed = preprocessor.fit_transform(X_train)

    # Apply the learned transformation to test data.
    X_test_transformed = preprocessor.transform(X_test)

    print("Original training shape:", X_train.shape)
    print("Original testing shape:", X_test.shape)

    print("\nTransformed training shape:", X_train_transformed.shape)
    print("Transformed testing shape:", X_test_transformed.shape)

    print("\nTraining target shape:", y_train.shape)
    print("Testing target shape:", y_test.shape)

    print("\nGenerated feature names:")
    print(preprocessor.get_feature_names_out().tolist())

    print("\nFEATURE PREPROCESSING PASSED")

    return preprocessor


if __name__ == "__main__":
    test_preprocessing()
