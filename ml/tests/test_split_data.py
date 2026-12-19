"""Tests for the stratified train/test split in ml.preprocessing.split_data.

Points split_data.RAW_DATA_PATH and PROCESSED_DIR at tmp_path so the real
dataset and processed files are never touched.
"""

import numpy as np
import pandas as pd
import pytest

from ml.common import FEATURES, TARGET
from ml.preprocessing import split_data


def _make_df(n_rows=100, failure_rate=0.2):
    n_fail = int(n_rows * failure_rate)
    y = np.array([1] * n_fail + [0] * (n_rows - n_fail))

    rng = np.random.default_rng(42)
    rng.shuffle(y)

    return pd.DataFrame({
        "Type": rng.choice(["L", "M", "H"], size=n_rows),
        "Air temperature": rng.uniform(295, 305, size=n_rows),
        "Process temperature": rng.uniform(305, 314, size=n_rows),
        "Rotational speed": rng.uniform(1200, 2900, size=n_rows),
        "Torque": rng.uniform(4, 77, size=n_rows),
        "Tool wear": rng.uniform(0, 253, size=n_rows),
        TARGET: y,
    })


@pytest.fixture
def split_env(tmp_path, monkeypatch):
    raw = tmp_path / "raw.csv"
    processed = tmp_path / "processed"
    monkeypatch.setattr(split_data, "RAW_DATA_PATH", raw)
    monkeypatch.setattr(split_data, "PROCESSED_DIR", processed)
    _make_df().to_csv(raw, index=False)
    return raw, processed


def test_split_shapes(split_env):
    train, test = split_data.split_dataset()
    assert len(train) == 80
    assert len(test) == 20
    assert list(train.columns) == FEATURES + [TARGET]
    assert list(test.columns) == FEATURES + [TARGET]


def test_stratified_ratio_preserved(split_env):
    train, test = split_data.split_dataset()
    assert train[TARGET].mean() == pytest.approx(0.2, abs=0.01)
    assert test[TARGET].mean() == pytest.approx(0.2, abs=0.01)


def test_no_train_test_overlap(split_env):
    train, test = split_data.split_dataset()
    assert set(train.index).isdisjoint(set(test.index))


def test_split_is_deterministic(split_env):
    train1, test1 = split_data.split_dataset()
    train2, test2 = split_data.split_dataset()
    pd.testing.assert_frame_equal(train1, train2)
    pd.testing.assert_frame_equal(test1, test2)


def test_missing_required_column_raises(split_env):
    raw, _ = split_env
    _make_df().drop(columns=[TARGET]).to_csv(raw, index=False)
    with pytest.raises(ValueError):
        split_data.split_dataset()
