"""Drift detection: compare recent predictions against a training baseline.

Loads reference distributions (ml/evaluation/reference_stats.json) and recent
predictions from the SQLite prediction log, then computes the Population
Stability Index (PSI) for each numeric feature and the categorical "Type".
PSI < 0.1 = no drift; 0.1-0.2 = moderate; > 0.2 = significant.

Run from the project root:
    python -m ml.drift.detect_drift
"""

import argparse
import json
import sqlite3

import numpy as np
import pandas as pd

from backend.app.core.config import settings
from ml.common import CATEGORICAL_FEATURES, EVALUATION_DIR, NUMERIC_FEATURES


MODERATE = 0.1
SIGNIFICANT = 0.2
MIN_SAMPLES = 100

# Prediction-log column (API field) -> dataset feature name. Mirrors
# INPUT_FIELD_TO_COLUMN in backend/app/services/model_service.py.
LOG_FIELD_TO_FEATURE = {
    "type": "Type",
    "air_temperature": "Air temperature",
    "process_temperature": "Process temperature",
    "rotational_speed": "Rotational speed",
    "torque": "Torque",
    "tool_wear": "Tool wear",
}


def insufficient_sample_count(n, min_samples=MIN_SAMPLES):
    """True when there aren't enough samples for a reliable drift estimate."""
    return n < min_samples


def psi(expected, actual):
    """Population Stability Index between two proportion arrays."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    eps = 1e-6
    expected = np.clip(expected, eps, None)
    actual = np.clip(actual, eps, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def proportions_from_counts(counts):
    """Normalize an array of counts to proportions (0 stays 0 for empty)."""
    counts = np.asarray(counts, dtype=float)
    total = counts.sum()
    if total == 0:
        return counts
    return counts / total


def numeric_drift(reference, values):
    """PSI for a numeric feature given its reference stats and current values."""
    values = np.asarray(values, dtype=float)
    edges = np.asarray(reference["bin_edges"], dtype=float)
    counts = np.histogram(values, bins=edges)[0]
    return psi(reference["reference_proportions"], proportions_from_counts(counts))


def categorical_drift(reference, values):
    """PSI for a categorical feature given its reference stats and values."""
    values = np.asarray(values)
    categories = reference["categories"]
    counts = np.array([np.sum(values == c) for c in categories], dtype=float)
    return psi(reference["reference_proportions"], proportions_from_counts(counts))


def load_predictions(log_path, limit):
    """Return recent predictions (as a DataFrame) from the SQLite log."""
    conn = sqlite3.connect(log_path)
    try:
        return pd.read_sql_query(
            "SELECT * FROM predictions ORDER BY id DESC LIMIT ?",
            conn,
            params=(limit,),
        )
    finally:
        conn.close()


def drift_report(df, reference_stats):
    """Return {feature_name: psi} for every monitored feature."""
    df = df.rename(columns=LOG_FIELD_TO_FEATURE)
    report = {}
    for feature in NUMERIC_FEATURES:
        report[feature] = numeric_drift(
            reference_stats["numeric"][feature], df[feature].to_numpy()
        )
    for feature in CATEGORICAL_FEATURES:
        report[feature] = categorical_drift(
            reference_stats["categorical"][feature], df[feature].to_numpy()
        )
    return report


def _level(score):
    if score < MODERATE:
        return "none"
    if score < SIGNIFICANT:
        return "moderate"
    return "significant"


def main():
    parser = argparse.ArgumentParser(
        description="Detect feature drift in recent predictions."
    )
    parser.add_argument("--log-path", default=settings.PREDICTION_LOG_PATH)
    parser.add_argument(
        "--reference-stats",
        default=str(EVALUATION_DIR / "reference_stats.json"),
    )
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--min-samples", type=int, default=MIN_SAMPLES)
    args = parser.parse_args()

    with open(args.reference_stats) as f:
        reference_stats = json.load(f)

    df = load_predictions(args.log_path, args.limit)
    if df.empty:
        print("No predictions logged yet.")
        return

    if insufficient_sample_count(len(df), args.min_samples):
        print(
            f"Only {len(df)} predictions logged (need at least "
            f"{args.min_samples}); skipping drift check."
        )
        return

    report = drift_report(df, reference_stats)
    for feature, score in report.items():
        print(f"{feature}: PSI={score:.4f} ({_level(score)})")

    if max(report.values()) >= SIGNIFICANT:
        print("SIGNIFICANT DRIFT DETECTED")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
