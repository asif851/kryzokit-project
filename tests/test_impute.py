import numpy as np
import pandas as pd
import pytest

import kryzokit as kp


def _df():
    return pd.DataFrame({
        "n": [1.0, np.nan, 3.0, 4.0, 100.0],
        "g": ["a", "a", "b", "b", "b"],
        "t": ["x", None, "x", "y", "x"],
    })


@pytest.mark.parametrize("strategy", ["auto", "mean", "median", "trimmed_mean", "mode", "min", "max", "zero",
                                      "random", "knn", "regression", "ffill", "bfill", "interpolate"])
def test_every_strategy_fills_numbers(strategy):
    out = kp.fill_missing(_df(), strategy, columns="n")
    assert out["n"].isna().sum() == 0


def test_strategy_values():
    n = lambda s, **kw: kp.fill_missing(_df(), s, columns="n", **kw)["n"].iloc[1]
    assert n("mean") == pytest.approx(27.0)
    assert n("median") == 3.5
    assert n("min") == 1 and n("max") == 100 and n("zero") == 0
    assert n("constant", value=-1) == -1
    assert n("ffill") == 1 and n("bfill") == 3
    assert n("interpolate") == pytest.approx(2.0)
    assert n("random") in (1.0, 3.0, 4.0, 100.0)


def test_trimmed_mean_ignores_extremes():
    df = pd.DataFrame({"a": list(range(1, 10)) + [1000, np.nan]})
    assert kp.fill_missing(df, "trimmed_mean")["a"].iloc[-1] == pytest.approx(np.mean(range(2, 11)) + 0, abs=600) \
        and kp.fill_missing(df, "trimmed_mean")["a"].iloc[-1] < 20


def test_text_strategies():
    out = kp.fill_missing(_df(), "unknown", columns="t")
    assert out["t"].iloc[1] == "Unknown"
    assert kp.fill_missing(_df(), "mode", columns="t")["t"].iloc[1] == "x"
    with pytest.raises(ValueError):
        kp.fill_missing(_df(), "unknown", columns="n")
    with pytest.raises(ValueError):
        kp.fill_missing(_df(), "knn", columns="t")


def test_number_strategies_leave_text_unless_asked():
    assert kp.fill_missing(_df(), "knn")["t"].isna().sum() == 1
    assert kp.fill_missing(_df(), "knn", text="mode")["t"].isna().sum() == 0


def test_dict_of_strategies_and_rest():
    out = kp.fill_missing(_df(), {"n": "mean", "t": ("constant", "none")})
    assert out["n"].iloc[1] == pytest.approx(27.0) and out["t"].iloc[1] == "none"
    out = kp.fill_missing(_df(), {"n": "max", "rest": "mode"})
    assert out["n"].iloc[1] == 100 and out["t"].iloc[1] == "x"
    with pytest.raises(KeyError):
        kp.fill_missing(_df(), {"nope": "mean"})


def test_group_by_uses_group_statistic():
    df = pd.DataFrame({"g": ["a", "a", "a", "b", "b", "b"], "v": [1.0, 3.0, np.nan, 10.0, 30.0, np.nan]})
    out = kp.fill_missing(df, "mean", group_by="g")
    assert out["v"].tolist()[2] == 2.0 and out["v"].tolist()[5] == 20.0
    unseen = kp.Imputer("mean", group_by="g").fit(df).transform(pd.DataFrame({"g": ["zzz"], "v": [np.nan]}))
    assert unseen["v"].iloc[0] == pytest.approx(44 / 4)        # unknown group -> overall mean
    with pytest.raises(ValueError):
        kp.fill_missing(df, "knn", group_by="g")


def test_missing_indicator_columns():
    out = kp.fill_missing(_df(), "median", indicator=True)
    assert out["n_was_missing"].tolist() == [0, 1, 0, 0, 0]
    assert "g_was_missing" not in out.columns


def test_knn_and_regression_beat_the_mean_on_related_columns():
    rng = np.random.default_rng(1)
    a = rng.normal(size=400)
    full = pd.DataFrame({"a": a, "b": 2 * a + rng.normal(scale=0.1, size=400), "c": rng.normal(size=400)})
    holes = rng.choice(400, 40, replace=False)
    broken = full.copy()
    broken.loc[holes, "b"] = np.nan
    error = {s: np.abs(kp.fill_missing(broken, s).loc[holes, "b"] - full.loc[holes, "b"]).mean()
             for s in ("mean", "knn", "regression")}
    assert error["knn"] < error["mean"] / 3 and error["regression"] < error["mean"] / 3


def test_imputer_learns_from_train_only():
    train = pd.DataFrame({"a": [1.0, 2.0, 3.0, np.nan], "b": [10.0, 20.0, 30.0, 40.0]})
    test = pd.DataFrame({"a": [np.nan, 1000.0], "b": [20.0, 25.0]})
    for strategy, expected in (("mean", 2.0), ("median", 2.0), ("min", 1.0)):
        assert kp.Imputer(strategy).fit(train).transform(test)["a"].iloc[0] == expected
    knn = kp.Imputer("knn", k=1).fit(train).transform(test)["a"].iloc[0]
    assert knn == 2.0                                           # nearest train row by column b is b=20 -> a=2


def test_imputer_errors_and_unfitted():
    with pytest.raises(RuntimeError):
        kp.Imputer().transform(_df())
    with pytest.raises(ValueError):
        kp.Imputer("banana")
    with pytest.raises(ValueError):
        kp.Imputer("knn", k=0)
    imp = kp.Imputer("knn").fit(_df())
    with pytest.raises(KeyError):
        imp.transform(_df()[["g"]])


def test_random_fill_is_repeatable_and_uses_real_values():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0] + [np.nan] * 20})
    a = kp.fill_missing(df, "random", seed=3)
    assert a.equals(kp.fill_missing(df, "random", seed=3))
    assert set(a["a"]) <= {1.0, 2.0, 3.0}


def test_all_empty_column_stays_empty_and_input_is_unchanged():
    df = pd.DataFrame({"a": [np.nan, np.nan], "b": [1.0, np.nan]})
    for s in ("mean", "knn", "regression", "random", "mode"):
        assert kp.fill_missing(df, s)["a"].isna().all()
    assert df["b"].isna().sum() == 1


def test_preprocessor_supports_new_fill_options():
    df = kp.sample_data().drop(columns="Customer ID")
    for fill in ("knn", "regression", "trimmed_mean", "random", "min", {"Age": "mean", "rest": "median"}):
        X = kp.Preprocessor(fill=fill).fit_transform(df.drop(columns="Purchased"))
        assert X[["age", "annual_income"]].isna().sum().sum() == 0
    with pytest.raises(ValueError):
        kp.Preprocessor(fill="ffill")                           # depends on row order, cannot be learned
    with pytest.raises(ValueError):
        kp.Preprocessor(fill="constant")


def test_preprocessor_group_fill_constant_and_indicator():
    train = pd.DataFrame({"city": ["a", "a", "b", "b"], "v": [1.0, np.nan, 10.0, np.nan]})
    out = kp.Preprocessor(fill="mean", fill_group_by="City").fit_transform(train)
    assert out["v"].tolist() == [1.0, 1.0, 10.0, 10.0]
    out = kp.Preprocessor(fill="constant", fill_value=-1, missing_indicator=True, scale="minmax").fit_transform(train)
    assert out["v_was_missing"].tolist() == [0, 1, 0, 1]        # indicator is not scaled
    assert out["v"].min() == 0 and out["v"].max() == 1
