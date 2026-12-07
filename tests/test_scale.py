import numpy as np
import pandas as pd
import pytest

import kryzokit as kp
from kryzokit.scale import METHODS, _normal_cdf, _normal_ppf


def _df():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"income": rng.lognormal(10, 1, 200), "age": rng.integers(18, 70, 200).astype(float),
                       "temp": rng.normal(0, 5, 200), "city": ["x"] * 200})
    df.loc[3, "income"] = np.nan
    return df


@pytest.mark.parametrize("method", METHODS)
def test_every_method_runs_keeps_missing_and_round_trips(method):
    df = _df()
    scaler = kp.Scaler(method).fit(df)
    out = scaler.transform(df)
    assert out["income"].isna().sum() == 1 and (out["city"] == "x").all()
    back = scaler.inverse_transform(out)
    num = ["income", "age", "temp"]
    np.testing.assert_allclose(back[num].to_numpy(), df[num].to_numpy(), rtol=1e-3, atol=1e-3)


def test_method_results():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 100.0]})
    assert kp.scale(df, "minmax")["a"].tolist()[:2] == [0.0, 1 / 99]
    assert kp.scale(df, "minmax", feature_range=(-1, 1))["a"].agg(["min", "max"]).tolist() == [-1, 1]
    z = kp.scale(df, "standard")["a"]
    assert z.mean() == pytest.approx(0, abs=1e-9) and z.std(ddof=0) == pytest.approx(1)
    assert kp.scale(df, "robust")["a"].tolist()[2] == 0.0                  # the median becomes 0
    assert kp.scale(df, "maxabs")["a"].max() == 1.0
    assert kp.scale(df, "log")["a"].iloc[0] == pytest.approx(np.log(2))
    q = kp.scale(df, "quantile")["a"]
    assert q.min() == 0 and q.max() == 1 and q.is_monotonic_increasing


def test_power_and_log_reduce_skew():
    df = _df()
    assert abs(kp.scale(df, "power")["income"].skew()) < 0.3 < abs(df["income"].skew())
    assert abs(kp.scale(df, "log")["income"].skew()) < 0.3


def test_power_handles_negative_numbers():
    df = pd.DataFrame({"a": np.r_[np.random.default_rng(0).exponential(2, 100), -np.random.default_rng(1).exponential(1, 50)]})
    out = kp.scale(df, "power")["a"]
    assert out.notna().all() and out.mean() == pytest.approx(0, abs=1e-9)


def test_normal_helpers():
    assert _normal_ppf([0.975])[0] == pytest.approx(1.959964, abs=1e-5)
    assert _normal_cdf([1.959964])[0] == pytest.approx(0.975, abs=1e-5)
    out = kp.scale(_df(), "quantile_normal")["temp"]
    assert abs(out.mean()) < 0.1 and abs(out.std() - 1) < 0.2


def test_dict_of_methods_and_columns():
    out = kp.scale(_df(), {"income": "log", "age": "minmax"})
    assert out["age"].max() == 1 and out["temp"].equals(_df()["temp"])
    out = kp.scale(_df(), {"income": "log", "rest": "minmax"})
    assert out["temp"].min() == 0
    assert kp.scale(_df(), "minmax", columns="age")["income"].equals(_df()["income"])
    with pytest.raises(KeyError):
        kp.scale(_df(), {"nope": "log"})
    with pytest.raises(ValueError):
        kp.scale(_df(), {"city": "log"})


def test_scaler_uses_train_numbers_on_test():
    train = pd.DataFrame({"a": [0.0, 10.0]})
    test = pd.DataFrame({"a": [20.0, -10.0]})
    assert kp.Scaler("minmax").fit(train).transform(test)["a"].tolist() == [2.0, -1.0]
    assert kp.Scaler("quantile").fit(train).transform(test)["a"].tolist() == [1.0, 0.0]   # clipped to 0..1


def test_constant_column_and_validation():
    assert kp.scale(pd.DataFrame({"a": [5.0, 5.0, 5.0]}), "standard")["a"].tolist() == [0, 0, 0]
    assert kp.scale(pd.DataFrame({"a": [5.0, 5.0, 5.0]}), "power")["a"].notna().all()
    with pytest.raises(ValueError):
        kp.Scaler("banana")
    with pytest.raises(ValueError):
        kp.Scaler("minmax", feature_range=(1, 0))
    with pytest.raises(RuntimeError):
        kp.Scaler().transform(_df())
    with pytest.raises(KeyError):
        kp.Scaler("minmax").fit(_df()).transform(_df()[["age"]])


def test_scale_does_not_change_input():
    df = _df()
    kp.scale(df, "robust")
    assert df.equals(_df())


def test_preprocessor_accepts_new_scalers_and_can_undo_them():
    df = _df().drop(columns="city")
    for method in METHODS + ({"income": "log", "rest": "standard"},):
        out = kp.Preprocessor(scale=method).fit_transform(df)
        assert out.notna().all().all()
    prep = kp.Preprocessor(scale="robust").fit(df)
    back = prep.scaler_.inverse_transform(prep.transform(df))
    np.testing.assert_allclose(back["age"], df["age"])
    out = kp.Preprocessor(scale="minmax", scale_range=(-1, 1)).fit_transform(df)
    assert out["age"].min() == -1 and out["age"].max() == 1
    with pytest.raises(ValueError):
        kp.Preprocessor(scale="banana")
