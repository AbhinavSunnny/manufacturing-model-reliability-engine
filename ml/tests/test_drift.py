"""Tests for the drift-detection pure functions."""

import numpy as np
import pytest

from ml.drift.detect_drift import (
    categorical_drift,
    insufficient_sample_count,
    numeric_drift,
    proportions_from_counts,
    psi,
)


def test_psi_zero_for_identical_distributions():
    p = [0.1, 0.2, 0.3, 0.4]
    assert psi(p, p) == pytest.approx(0.0, abs=1e-9)


def test_psi_increases_with_divergence():
    p = [0.25, 0.25, 0.25, 0.25]
    q = [0.1, 0.1, 0.1, 0.7]
    assert psi(p, q) > 0.5


def test_proportions_from_counts_normalizes():
    assert proportions_from_counts([1, 2, 3, 4]) == pytest.approx(
        [0.1, 0.2, 0.3, 0.4]
    )


def test_proportions_from_counts_all_zero():
    out = proportions_from_counts([0, 0, 0])
    assert np.all(out == 0)


def test_numeric_drift_detects_shift():
    ref = {
        "bin_edges": [0.0, 1.0, 2.0, 3.0],
        "reference_proportions": [0.33, 0.33, 0.34],
    }
    score = numeric_drift(ref, np.array([0.1, 0.2, 0.3]))
    assert score > 0.5


def test_numeric_drift_small_when_similar():
    ref = {
        "bin_edges": [0.0, 1.0, 2.0, 3.0],
        "reference_proportions": [0.33, 0.33, 0.34],
    }
    score = numeric_drift(ref, np.array([0.1, 1.1, 1.9, 2.9]))
    assert score < 0.5


def test_categorical_drift_detects_shift():
    ref = {
        "categories": ["L", "M", "H"],
        "reference_proportions": [0.6, 0.3, 0.1],
    }
    score = categorical_drift(ref, np.array(["H", "H", "H"]))
    assert score > 0.5


def test_categorical_drift_zero_when_same():
    ref = {
        "categories": ["L", "M", "H"],
        "reference_proportions": [0.6, 0.3, 0.1],
    }
    values = np.array(["L"] * 6 + ["M"] * 3 + ["H"] * 1)
    score = categorical_drift(ref, values)
    assert score < 0.1


def test_insufficient_sample_count():
    assert insufficient_sample_count(0) is True
    assert insufficient_sample_count(99) is True
    assert insufficient_sample_count(100) is False
    assert insufficient_sample_count(1000) is False
