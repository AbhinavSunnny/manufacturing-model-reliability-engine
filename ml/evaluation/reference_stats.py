"""Compute training-time reference distributions for drift detection.

Reads the processed training set and writes per-feature reference
distributions (decile bin edges + proportions for numeric features, value
proportions for the categorical "Type") to ml/evaluation/reference_stats.json.
detect_drift.py compares recent predictions against this baseline.

Run from the project root:
    python -m ml.evaluation.reference_stats
"""

import json

import numpy as np
import pandas as pd

from ml.common import (
    CATEGORICAL_FEATURES,
    EVALUATION_DIR,
    NUMERIC_FEATURES,
    TRAIN_PATH,
)


N_BINS = 10


def _decile_edges(values):
    """Unique, increasing bin edges from deciles of `values`."""
    edges = np.quantile(values, np.linspace(0.0, 1.0, N_BINS + 1))
    edges = np.unique(edges)
    if len(edges) < 2:
        edges = np.array([float(values.min()) - 1.0, float(values.max()) + 1.0])
    return edges


def _proportions(counts):
    counts = np.asarray(counts, dtype=float)
    total = counts.sum()
    if total == 0:
        return counts
    return counts / total


def compute_reference_stats(df):
    """Return a reference-stats dict for a training DataFrame."""
    numeric = {}
    for feature in NUMERIC_FEATURES:
        values = df[feature].to_numpy(dtype=float)
        edges = _decile_edges(values)
        proportions = _proportions(np.histogram(values, bins=edges)[0])
        numeric[feature] = {
            "bin_edges": [float(e) for e in edges],
            "reference_proportions": [float(p) for p in proportions],
        }

    categorical = {}
    for feature in CATEGORICAL_FEATURES:
        counts = df[feature].value_counts()
        categories = sorted(counts.index.tolist())
        proportions = _proportions(
            np.array([counts.get(c, 0) for c in categories], dtype=float)
        )
        categorical[feature] = {
            "categories": categories,
            "reference_proportions": [float(p) for p in proportions],
        }

    return {"numeric": numeric, "categorical": categorical}


def main():
    df = pd.read_csv(TRAIN_PATH)
    stats = compute_reference_stats(df)
    out = EVALUATION_DIR / "reference_stats.json"
    with open(out, "w") as f:
        json.dump(stats, f, indent=4)
    print("Wrote reference stats to", out)
    for feature, s in stats["numeric"].items():
        print(f"  {feature}: {len(s['bin_edges']) - 1} bins")
    for feature, s in stats["categorical"].items():
        print(f"  {feature}: categories={s['categories']}")


if __name__ == "__main__":
    main()
