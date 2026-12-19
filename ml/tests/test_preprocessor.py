"""Tests for the shared feature preprocessor (ml.common.build_preprocessor)."""

import pandas as pd

from ml.common import NUMERIC_FEATURES, build_preprocessor


def _df(types):
    rows = len(types)
    return pd.DataFrame({
        "Type": list(types),
        "Air temperature": [300.0] * rows,
        "Process temperature": [310.0] * rows,
        "Rotational speed": [1500.0] * rows,
        "Torque": [40.0] * rows,
        "Tool wear": [10.0] * rows,
    })


def _dense(out):
    """OneHotEncoder returns a sparse matrix by default; normalize to dense."""
    return out.toarray() if hasattr(out, "toarray") else out


def test_output_shape_one_hot_plus_numerics():
    preprocessor = build_preprocessor()
    out = preprocessor.fit_transform(_df(["L", "M", "H"]))
    assert out.shape == (3, 8)


def test_feature_names():
    preprocessor = build_preprocessor()
    preprocessor.fit(_df(["L", "M", "H"]))
    names = set(preprocessor.get_feature_names_out().tolist())
    assert names == {
        "categorical__Type_H",
        "categorical__Type_L",
        "categorical__Type_M",
        "numeric__Air temperature",
        "numeric__Process temperature",
        "numeric__Rotational speed",
        "numeric__Torque",
        "numeric__Tool wear",
    }


def test_numeric_values_pass_through_unchanged():
    preprocessor = build_preprocessor()
    df = _df(["L", "M"])
    out = _dense(preprocessor.fit_transform(df))
    names = list(preprocessor.get_feature_names_out())
    for col in NUMERIC_FEATURES:
        idx = names.index(f"numeric__{col}")
        assert (out[:, idx] == df[col].to_numpy()).all()


def test_unknown_machine_type_is_ignored():
    preprocessor = build_preprocessor()
    preprocessor.fit(_df(["L", "M"]))
    out = _dense(preprocessor.transform(_df(["H"])))
    names = list(preprocessor.get_feature_names_out())
    type_cols = [i for i, n in enumerate(names) if n.startswith("categorical__Type")]
    assert (out[0, type_cols] == 0).all()


def test_fit_on_train_only_encodes_seen_categories():
    preprocessor = build_preprocessor()
    preprocessor.fit(_df(["L", "M"]))
    out = _dense(preprocessor.transform(_df(["M"])))
    names = list(preprocessor.get_feature_names_out())
    assert out[0, names.index("categorical__Type_M")] == 1
    assert out[0, names.index("categorical__Type_L")] == 0
