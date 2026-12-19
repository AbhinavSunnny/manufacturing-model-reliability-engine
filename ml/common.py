"""Shared constants, paths and utilities for the ML pipeline.

Single source of truth for feature/target names, decision-threshold
candidates, validation gates, physical feature bounds and the sklearn
preprocessor. Imported by the preprocessing, training, evaluation and
registry scripts (and by the serving backend) so the same definitions are
used everywhere.

Run every script from the project root with `python -m`, e.g.:

    python -m ml.training.train_with_mlflow
"""

import sys
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder


PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Make the project root importable so `import ml` and `import backend`
# work no matter how a script is invoked.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# --- Data paths ---------------------------------------------------------
RAW_DATA_PATH = PROJECT_ROOT / "ml" / "data" / "raw" / "ai4i2020.csv"
PROCESSED_DIR = PROJECT_ROOT / "ml" / "data" / "processed"
TRAIN_PATH = PROCESSED_DIR / "train.csv"
TEST_PATH = PROCESSED_DIR / "test.csv"

ARTIFACT_DIR = PROJECT_ROOT / "ml" / "artifacts"
EVALUATION_DIR = PROJECT_ROOT / "ml" / "evaluation"


# --- Feature and target definitions --------------------------------------
CATEGORICAL_FEATURES = ["Type"]

NUMERIC_FEATURES = [
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear",
]

FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

TARGET = "Machine failure"

RANDOM_STATE = 42

# Physical bounds (min, max) for the numeric features. Used for dataset
# validation and, mirroring these, for API input validation.
FEATURE_BOUNDS = {
    "Air temperature": (250, 350),
    "Process temperature": (250, 400),
    "Rotational speed": (0, 10000),
    "Torque": (0, 200),
    "Tool wear": (0, 300),
}


# --- Decision threshold analysis -----------------------------------------
THRESHOLD_CANDIDATES = [
    0.10, 0.15, 0.20, 0.25, 0.30, 0.35,
    0.40, 0.45, 0.50, 0.55, 0.60, 0.65,
    0.70, 0.75, 0.80, 0.85, 0.90,
]

# Acceptance criteria enforced by the model registry validation step.
VALIDATION_THRESHOLDS = {
    "recall": 0.80,
    "precision": 0.45,
    "pr_auc": 0.75,
    "f1_score": 0.60,
}

# Registered model name -> expected training model type.
MODEL_CANDIDATES = {
    "manufacturing-failure-primary": "random_forest",
    "manufacturing-failure-backup": "xgboost",
}


def build_preprocessor():
    """One-hot encode `Type`, pass numeric features through unchanged."""
    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
            ("numeric", "passthrough", NUMERIC_FEATURES),
        ],
        remainder="drop",
    )
