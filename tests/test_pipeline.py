import numpy as np
import pandas as pd
import pytest

import kryzokit as kp


def _train():
    return pd.DataFrame({
        " Age ": [20.0, 30.0, np.nan, 40.0],
        "City": ["Dhaka", "Khulna ", "Dhaka", None],
        "Active": [True, False, True, True],
    })


def test_quick_clean():
    df = pd.DataFrame({" Age ": [20.0, 20.0, np.nan, 40.0], "City": ["Dhaka ", "Dhaka", "Khulna", None]})
    out = kp.quick_clean(df)
    assert list(out.columns) == ["age", "city"]
    assert len(out) == 3                       # repeated row removed after stripping
    assert out.isna().sum().sum() == 0


def test_preprocessor_learns_from_train_only():
    prep = kp.Preprocessor(scale="minmax", encode="onehot")
    prep.fit(_train())
    test = pd.DataFrame({" Age ": [np.nan, 100.0], "City": ["Sylhet", "Dhaka"], "Active": [False, True]})
    out = prep.transform(test)
    assert out["age"].iloc[0] == pytest.approx(0.5)         # train median 30 -> (30-20)/(40-20)
    assert out["age"].iloc[1] == pytest.approx(4.0)         # (100-20)/20, not squeezed into 0..1
    assert out[["city_Dhaka", "city_Khulna"]].iloc[0].tolist() == [0, 0]   # unseen city -> all zeros
    assert out["city_Dhaka"].iloc[1] == 1


def test_preprocessor_output_columns_are_the_same_for_train_and_test():
    prep = kp.Preprocessor(encode="onehot")
    a = prep.fit_transform(_train())
    b = prep.transform(_train().iloc[:1])
    assert list(a.columns) == list(b.columns) == prep.feature_names_


def test_preprocessor_standard_scale():
    prep = kp.Preprocessor(scale="standard")
    out = prep.fit_transform(_train())
    assert out["age"].mean() == pytest.approx(0, abs=1e-9)
    assert out["age"].std(ddof=0) == pytest.approx(1)
    assert out["active"].tolist() == [True, False, True, True]   # booleans pass through


def test_preprocessor_label_encode_unknown_is_minus_one():
    prep = kp.Preprocessor(encode="label").fit(_train())
    out = prep.transform(pd.DataFrame({" Age ": [1.0], "City": ["Sylhet"], "Active": [True]}))
    assert out["city"].tolist() == [-1]
    assert prep.transform(_train())["city"].tolist() == [0, 1, 0, 0]  # None -> filled with most common (Dhaka)


def test_preprocessor_drop_first():
    out = kp.Preprocessor(encode="onehot", drop_first=True).fit_transform(_train())
    assert "city_Dhaka" not in out.columns and "city_Khulna" in out.columns


def test_preprocessor_outliers_clip_to_train_limits():
    train = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0]})
    prep = kp.Preprocessor(outliers="iqr").fit(train)
    out = prep.transform(pd.DataFrame({"a": [-100.0, 3.0, 100.0]}))
    assert out["a"].iloc[0] > -100 and out["a"].iloc[2] < 100 and out["a"].iloc[1] == 3.0


def test_preprocessor_drop_missing_above():
    train = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [np.nan, np.nan, np.nan, 1.0]})
    prep = kp.Preprocessor(drop_missing_above=0.5).fit(train)
    assert prep.dropped_columns_ == ["b"]
    assert list(prep.transform(train).columns) == ["a"]


def test_preprocessor_fill_none_keeps_missing():
    out = kp.Preprocessor(fill=None).fit_transform(_train())
    assert out["age"].isna().sum() == 1


def test_preprocessor_missing_column_and_extra_column():
    prep = kp.Preprocessor().fit(_train())
    with pytest.raises(KeyError):
        prep.transform(pd.DataFrame({" Age ": [1.0]}))
    extra = _train().assign(Extra=1)
    assert "extra" not in prep.transform(extra).columns


def test_preprocessor_must_be_fitted_and_validates_settings():
    with pytest.raises(RuntimeError):
        kp.Preprocessor().transform(_train())
    with pytest.raises(ValueError):
        kp.Preprocessor(scale="banana")
    with pytest.raises(ValueError):
        kp.Preprocessor(drop_missing_above=3)
    assert "scale='minmax'" in repr(kp.Preprocessor(scale="minmax"))


def test_preprocessor_does_not_change_input():
    df = _train()
    kp.Preprocessor(scale="standard", encode="onehot").fit_transform(df)
    assert list(df.columns) == [" Age ", "City", "Active"] and df[" Age "].isna().sum() == 1


def test_prepare_data_end_to_end():
    df = kp.sample_data()
    df = kp.drop_duplicates(kp.strip_text(df)).drop(columns="Customer ID")
    X_tr, X_te, y_tr, y_te, prep = kp.prepare_data(df, "Purchased", stratify=True)
    assert len(X_tr) + len(X_te) == len(df) and len(y_tr) == len(X_tr)
    assert X_tr.isna().sum().sum() == 0 and X_te.isna().sum().sum() == 0
    assert list(X_tr.columns) == list(X_te.columns) == prep.feature_names_
    assert "Purchased" not in X_tr.columns and "city_Dhaka" in X_tr.columns
    assert X_tr["annual_income"].mean() == pytest.approx(0, abs=1e-9)


def test_prepare_data_drops_rows_without_target_and_accepts_options():
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "y": [0, 1, np.nan, 0, 1, 0]})
    X_tr, X_te, _, _, prep = kp.prepare_data(df, "y", test_size=0.4, scale="minmax")
    assert len(X_tr) + len(X_te) == 5
    assert prep.scale == "minmax"
    with pytest.raises(KeyError):
        kp.prepare_data(df, "nope")


def test_sample_data_is_messy_and_repeatable():
    a, b = kp.sample_data(), kp.sample_data()
    assert a.equals(b) and a.isna().sum().sum() > 0 and a.duplicated().sum() == 5


def test_charts_run_without_a_window():
    df = kp.sample_data()
    kp.histogram(df, "Satisfaction", show=False)
    kp.plot_missing(df, show=False)
    with pytest.raises(KeyError):
        kp.histogram(df, "nope", show=False)
