import numpy as np
import pandas as pd
import pytest

import kryzokit as kp


def test_normalize_range_and_text_untouched():
    df = pd.DataFrame({"a": [10, 20, 30], "t": ["x", "y", "z"]})
    out = kp.normalize(df)
    assert out["a"].tolist() == [0.0, 0.5, 1.0]
    assert out["t"].tolist() == ["x", "y", "z"]


def test_normalize_constant_and_missing():
    df = pd.DataFrame({"c": [5.0, 5.0, np.nan], "a": [0.0, np.nan, 10.0]})
    out = kp.normalize(df)
    assert out["c"].iloc[:2].tolist() == [0.0, 0.0] and np.isnan(out["c"].iloc[2])
    assert out["a"].iloc[0] == 0.0 and out["a"].iloc[2] == 1.0


def test_standardize_mean_zero_std_one():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0]})
    out = kp.standardize(df)
    assert out["a"].mean() == pytest.approx(0)
    assert out["a"].std(ddof=0) == pytest.approx(1)


def test_standardize_constant_column():
    assert kp.standardize(pd.DataFrame({"a": [3, 3, 3]}))["a"].tolist() == [0.0, 0.0, 0.0]


def test_scalers_reject_text_columns_and_dont_change_original():
    df = pd.DataFrame({"a": [1, 2, 3], "t": ["x", "y", "z"]})
    with pytest.raises(ValueError):
        kp.normalize(df, "t")
    kp.standardize(df)
    assert df["a"].tolist() == [1, 2, 3]


def test_label_encode_alphabetical_and_mapping():
    df = pd.DataFrame({"city": ["Khulna", "Dhaka", None, "Dhaka"]})
    out, mapping = kp.label_encode(df, return_mapping=True)
    assert mapping == {"city": {"Dhaka": 0, "Khulna": 1}}
    assert out["city"].iloc[:2].tolist() == [1, 0] and np.isnan(out["city"].iloc[2])


def test_one_hot():
    df = pd.DataFrame({"city": ["Dhaka", "Khulna", "Dhaka"], "n": [1, 2, 3]})
    out = kp.one_hot(df)
    assert set(out.columns) == {"n", "city_Dhaka", "city_Khulna"}
    assert out["city_Dhaka"].tolist() == [1, 0, 1]
    assert list(kp.one_hot(df, drop_first=True).columns) == ["n", "city_Khulna"]


def test_one_hot_without_text_columns_returns_copy():
    df = pd.DataFrame({"n": [1, 2]})
    assert kp.one_hot(df).equals(df)


def test_one_hot_column_must_exist():
    with pytest.raises(KeyError):
        kp.one_hot(pd.DataFrame({"n": [1]}), columns="zzz")
