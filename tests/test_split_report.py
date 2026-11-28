import numpy as np
import pandas as pd
import pytest

import kryzokit as kp


def _data(n=100):
    return pd.DataFrame({"x": range(n), "y": [0] * (n - 20) + [1] * 20})


def test_split_sizes_and_no_overlap():
    X_tr, X_te, y_tr, y_te = kp.train_test_split(_data(), "y", test_size=0.25)
    assert len(X_te) == 25 and len(X_tr) == 75
    assert len(y_te) == 25 and len(y_tr) == 75
    assert "y" not in X_tr.columns
    assert set(X_tr["x"]).isdisjoint(set(X_te["x"]))
    assert set(X_tr["x"]) | set(X_te["x"]) == set(range(100))


def test_split_is_repeatable_and_seed_changes_it():
    a = kp.train_test_split(_data(), "y", seed=1)[1]["x"].tolist()
    b = kp.train_test_split(_data(), "y", seed=1)[1]["x"].tolist()
    c = kp.train_test_split(_data(), "y", seed=2)[1]["x"].tolist()
    assert a == b and a != c


def test_split_keeps_x_and_y_rows_aligned():
    X_tr, X_te, y_tr, y_te = kp.train_test_split(_data(), "y")
    assert (X_te["x"] >= 80).tolist() == (y_te == 1).tolist()


def test_stratified_split_keeps_class_share():
    _, _, y_tr, y_te = kp.train_test_split(_data(), "y", stratify=True)
    assert y_te.mean() == pytest.approx(0.2) and y_tr.mean() == pytest.approx(0.2)


def test_split_errors():
    with pytest.raises(KeyError):
        kp.train_test_split(_data(), "nope")
    with pytest.raises(ValueError):
        kp.train_test_split(_data(), "y", test_size=1.5)
    with pytest.raises(ValueError):
        kp.train_test_split(_data(1), "y")


def test_missing_report_sorted():
    df = pd.DataFrame({"a": [1, 2, 3, 4], "b": [np.nan, np.nan, 1, 1], "c": [np.nan, 1, 1, 1]})
    report = kp.missing_report(df)
    assert list(report.index) == ["b", "c", "a"]
    assert report.loc["b", "percent"] == 50.0


def test_overview_columns():
    df = pd.DataFrame({"a": [1, 2, np.nan], "t": ["x", "x", "y"]})
    info = kp.overview(df)
    assert list(info.columns) == ["dtype", "missing", "percent", "unique", "example"]
    assert info.loc["a", "missing"] == 1 and info.loc["t", "unique"] == 2


def test_empty_table_does_not_crash():
    df = pd.DataFrame({"a": []})
    assert len(kp.missing_report(df)) == 1
    assert len(kp.overview(df)) == 1
