import numpy as np
import pandas as pd
import pytest

import kryzokit as kp


def test_clean_column_names():
    df = pd.DataFrame(columns=[" Annual Income ($)", "Customer ID", "AGE"])
    assert list(kp.clean_column_names(df).columns) == ["annual_income", "customer_id", "age"]


def test_clean_column_names_makes_duplicates_unique():
    df = pd.DataFrame([[1, 2, 3]], columns=["Age", "age ", "AGE"])
    assert list(kp.clean_column_names(df).columns) == ["age", "age_2", "age_3"]


def test_strip_text_only_touches_text():
    df = pd.DataFrame({"city": ["Dhaka ", " Sylhet", None], "n": [1, 2, 3]})
    out = kp.strip_text(df)
    assert out["city"].tolist()[:2] == ["Dhaka", "Sylhet"]
    assert pd.isna(out["city"].iloc[2])
    assert out["n"].tolist() == [1, 2, 3]


def test_drop_duplicates_renumbers_rows():
    df = pd.DataFrame({"a": [1, 1, 2], "b": [5, 5, 6]})
    out = kp.drop_duplicates(df)
    assert len(out) == 2 and list(out.index) == [0, 1]


def test_drop_duplicates_subset():
    df = pd.DataFrame({"a": [1, 1, 2], "b": [5, 6, 7]})
    assert len(kp.drop_duplicates(df, subset="a")) == 2


def test_fill_missing_auto_uses_median_and_mode():
    df = pd.DataFrame({"n": [1.0, np.nan, 2.0, 100.0], "t": ["a", "a", None, "b"]})
    out = kp.fill_missing(df)
    assert out["n"].tolist() == [1.0, 2.0, 2.0, 100.0]  # median of 1, 2, 100 is 2
    assert out["t"].tolist() == ["a", "a", "a", "b"]


def test_fill_missing_mean():
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0]})
    assert kp.fill_missing(df, "mean")["a"].tolist() == [1.0, 2.0, 3.0]


def test_fill_missing_constant_and_columns():
    df = pd.DataFrame({"a": [1.0, np.nan], "b": [np.nan, 2.0]})
    out = kp.fill_missing(df, "constant", columns="a", value=0)
    assert out["a"].tolist() == [1.0, 0.0]
    assert out["b"].isna().sum() == 1


def test_fill_missing_does_not_change_original():
    df = pd.DataFrame({"a": [1.0, np.nan]})
    kp.fill_missing(df)
    assert df["a"].isna().sum() == 1


def test_fill_missing_errors():
    df = pd.DataFrame({"a": [1.0, np.nan], "t": ["x", None]})
    with pytest.raises(ValueError):
        kp.fill_missing(df, "banana")
    with pytest.raises(ValueError):
        kp.fill_missing(df, "constant")
    with pytest.raises(ValueError):
        kp.fill_missing(df, "mean", columns="t")
    with pytest.raises(KeyError):
        kp.fill_missing(df, columns="nope")


def test_fill_missing_all_empty_column_is_left_alone():
    df = pd.DataFrame({"a": [np.nan, np.nan]})
    assert kp.fill_missing(df)["a"].isna().all()


def test_drop_missing_columns():
    df = pd.DataFrame({"a": [1, 2, 3, 4], "b": [np.nan, np.nan, np.nan, 1], "c": [1, np.nan, 3, 4]})
    assert list(kp.drop_missing_columns(df, 0.5).columns) == ["a", "c"]
    assert list(kp.drop_missing_columns(df, 0.9).columns) == ["a", "b", "c"]
    with pytest.raises(ValueError):
        kp.drop_missing_columns(df, 2)


def test_drop_missing_rows():
    df = pd.DataFrame({"a": [1, np.nan, 3], "b": [1, 2, np.nan]})
    assert len(kp.drop_missing_rows(df)) == 1
    assert len(kp.drop_missing_rows(df, columns="a")) == 2


def test_clip_outliers_iqr():
    df = pd.DataFrame({"a": [1, 2, 3, 4, 5, 1000]})
    out = kp.clip_outliers(df)
    assert len(out) == 6 and out["a"].max() < 1000
    assert out["a"].iloc[0] == 1


def test_clip_outliers_zscore_and_factor():
    df = pd.DataFrame({"a": [10.0] * 30 + [500.0]})
    assert kp.clip_outliers(df, method="zscore")["a"].max() < 500
    spread = pd.DataFrame({"a": [1.0, 2, 3, 4, 5, 6, 7, 8, 9, 500]})
    assert kp.clip_outliers(spread, factor=1000)["a"].max() == 500      # huge factor: nothing is "extreme"
    assert kp.clip_outliers(spread, factor=1.5)["a"].max() < 500


def test_remove_outliers_drops_rows():
    df = pd.DataFrame({"a": [1, 2, 3, 4, 5, 1000], "b": range(6)})
    out = kp.remove_outliers(df)
    assert len(out) == 5 and 1000 not in out["a"].tolist()


def test_outliers_keep_missing_values():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, np.nan, 4.0]})
    assert len(kp.remove_outliers(df)) == 5
    assert kp.clip_outliers(df)["a"].isna().sum() == 1


def test_outliers_bad_method_and_text_column():
    df = pd.DataFrame({"a": [1, 2, 3], "t": ["x", "y", "z"]})
    with pytest.raises(ValueError):
        kp.clip_outliers(df, "a", method="magic")
    with pytest.raises(ValueError):
        kp.clip_outliers(df, "t")
