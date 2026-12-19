
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "ml" / "data" / "raw" / "ai4i2020.csv"

REQUIRED_COLUMNS = [
    "Type",
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear",
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
]

NUMERIC_COLUMNS = [
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear",
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
]

FAILURE_COLUMNS = [
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
]


def validate_dataset():

    print("\n========== DATA VALIDATION ==========\n")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    errors = []

    # 1. Dataset dimensions
    print(f"Total records: {len(df)}")
    print(f"Total columns: {len(df.columns)}")

    # 2. Required columns
    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        errors.append(f"Missing columns: {missing_columns}")

    # 3. Missing values
    missing_values = df.isnull().sum()
    print("\nMissing values:")
    print(missing_values[missing_values > 0])

    if missing_values.sum() > 0:
        errors.append("Dataset contains missing values.")

    # 4. Duplicate records
    duplicate_count = df.duplicated().sum()

    print(f"\nDuplicate records: {duplicate_count}")

    if duplicate_count > 0:
        errors.append(
            f"Dataset contains {duplicate_count} duplicate rows."
        )

    # 5. Data types
    print("\nData types:")
    print(df.dtypes)

    for column in NUMERIC_COLUMNS:
        if column in df.columns:
            if not pd.api.types.is_numeric_dtype(df[column]):
                errors.append(
                    f"Column {column} must be numeric."
                )
            elif not np.isfinite(df[column]).all():
                errors.append(
                    f"Column {column} contains non-finite values."
                )

    # 6. Machine type validation
    if "Type" in df.columns:
        valid_types = {"L", "M", "H"}

        invalid_types = set(df["Type"].dropna()) - valid_types

        print(f"\nMachine types: {df['Type'].value_counts().to_dict()}")

        if invalid_types:
            errors.append(
                f"Invalid machine types: {invalid_types}"
            )

    # 7. Binary target and failure labels
    for column in FAILURE_COLUMNS:
        if column in df.columns:
            invalid_values = set(df[column].dropna()) - {0, 1}

            if invalid_values:
                errors.append(
                    f"{column} contains invalid values: {invalid_values}"
                )

    # 8. Basic physical range checks
    range_checks = {
        "Air temperature": (250, 350),
        "Process temperature": (250, 400),
        "Rotational speed": (0, 10000),
        "Torque": (0, 200),
        "Tool wear": (0, 300),
    }

    for column, (minimum, maximum) in range_checks.items():
        if column in df.columns and pd.api.types.is_numeric_dtype(df[column]):
            invalid_count = (
                (df[column] < minimum) |
                (df[column] > maximum)
            ).sum()

            if invalid_count:
                errors.append(
                    f"{column}: {invalid_count} records outside "
                    f"the configured range {minimum}-{maximum}."
                )

    # 9. Target distribution
    if "Machine failure" in df.columns:
        print("\nMachine failure distribution:")
        print(df["Machine failure"].value_counts())

        print("\nFailure percentages:")
        print(
            df["Machine failure"]
            .value_counts(normalize=True)
            .mul(100)
            .round(2)
        )

    # 10. Final result
    print("\n========== VALIDATION RESULT ==========")

    if errors:
        print("VALIDATION FAILED")

        for error in errors:
            print(f"- {error}")

        raise ValueError(
            "Dataset validation failed. Review the errors above."
        )

    print("VALIDATION PASSED")
    print("Dataset is ready for the next processing stage.")

    return df


if __name__ == "__main__":
    validate_dataset()
