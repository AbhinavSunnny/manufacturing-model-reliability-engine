"""Tests for the decision-threshold selection guardrail."""

from ml.evaluation.threshold_analysis import select_best_threshold


def _entry(threshold, precision, recall, f1):
    return {
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
    }


def test_prefers_highest_recall_above_precision_bar():
    results = [
        _entry(0.10, 0.30, 0.99, 0.46),  # below 0.50 precision: excluded
        _entry(0.20, 0.55, 0.70, 0.60),
        _entry(0.30, 0.60, 0.80, 0.68),  # highest recall among eligible
        _entry(0.40, 0.90, 0.60, 0.72),
    ]
    assert select_best_threshold(results)["threshold"] == 0.30


def test_falls_back_to_best_f1_when_nothing_clears_bar():
    results = [
        _entry(0.10, 0.40, 0.90, 0.55),
        _entry(0.20, 0.45, 0.70, 0.50),
        _entry(0.30, 0.48, 0.50, 0.49),
    ]
    assert select_best_threshold(results)["threshold"] == 0.10


def test_breaks_recall_ties_by_f1():
    results = [
        _entry(0.20, 0.60, 0.80, 0.60),
        _entry(0.30, 0.55, 0.80, 0.65),
    ]
    assert select_best_threshold(results)["threshold"] == 0.30


def test_precision_exactly_at_bar_is_eligible():
    results = [
        _entry(0.50, 0.50, 0.60, 0.545),
        _entry(0.60, 0.49, 0.90, 0.63),
    ]
    assert select_best_threshold(results)["threshold"] == 0.50
