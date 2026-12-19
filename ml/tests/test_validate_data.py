"""Tests for the dataset validation rules in ml.preprocessing.validate_data.

Each test writes a synthetic CSV and points validate_data.DATA_PATH at it,
so the real AI4I dataset is never required.
"""

import numpy as np
import pandas as pd
import pytest

from ml.preprocessing import validate_data


def _valid_df():
    return pd.DataFrame({
        "Type": ["L", "M", "H"],
        "Air temperature": [300.0, 301.0, 299.0],
        "Process temperature": [310.0, 311.0, 309.0],
        "Rotational speed": [1500.0, 1600.0, 1400.0],
        "Torque": [40.0, 45.0, 38.0],
        "Tool wear": [10.0, 20.0, 5.0],
        "Machine failure": [0, 0, 1],
        "TWF": [0, 0, 1],
        "HDF": [0, 0, 0],
        "PWF": [0, 0, 0],
        "OSF": [0, 0, 0],
        "RNF": [0, 0, 0],
    })


@pytest.fixture
def data_path(tmp_path, monkeypatch):
    path = tmp_path / "synthetic.csv"
    monkeypatch.setattr(validate_data, "DATA_PATH", path)
    return path


def _write(path, df):
    df.to_csv(path, index=False)


def test_valid_dataset_passes(data_path):
    _write(data_path, _valid_df())
    result = validate_data.validate_dataset()
    assert len(result) == 3


def test_missing_required_column_raises(data_path):
    _write(data_path, _valid_df().drop(columns=["Type"]))
    with pytest.raises(ValueError):
        validate_data.validate_dataset()


def test_missing_values_raise(data_path):
    df = _valid_df()
    df.loc[0, "Air temperature"] = np.nan
    _write(data_path, df)
    with pytest.raises(ValueError):
        validate_data.validate_dataset()


def test_duplicate_rows_raise(data_path):
    df = pd.concat([_valid_df(), _valid_df().iloc[[0]]], ignore_index=True)
    _write(data_path, df)
    with pytest.raises(ValueError):
        validate_data.validate_dataset()


def test_non_numeric_column_raises(data_path):
    df = _valid_df()
    df["Air temperature"] = "hot"
    _write(data_path, df)
    with pytest.raises(ValueError):
        validate_data.validate_dataset()


def test_non_finite_value_raises(data_path):
    df = _valid_df()
    df.loc[1, "Process temperature"] = np.inf
    _write(data_path, df)
    with pytest.raises(ValueError):
        validate_data.validate_dataset()


def test_invalid_machine_type_raises(data_path):
    df = _valid_df()
    df.loc[2, "Type"] = "X"
    _write(data_path, df)
    with pytest.raises(ValueError):
        validate_data.validate_dataset()


def test_invalid_binary_label_raises(data_path):
    df = _valid_df()
    df.loc[0, "Machine failure"] = 2
    _write(data_path, df)
    with pytest.raises(ValueError):
        validate_data.validate_dataset()


def test_out_of_range_sensor_raises(data_path):
    df = _valid_df()
    df.loc[0, "Air temperature"] = 999.0
    _write(data_path, df)
    with pytest.raises(ValueError):
        validate_data.validate_dataset()
