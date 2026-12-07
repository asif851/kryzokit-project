import pickle

import numpy as np
import pandas as pd
import pytest

import kryzokit as kp

TOOLS = [kp.Preprocessor, kp.Imputer, kp.Scaler, kp.Balancer]


def _xy():
    df = kp.sample_data(n=300).drop(columns="Customer ID").drop_duplicates()
    df["Purchased"] = (df["Satisfaction"].fillna(3) > 4).astype(int)       # an imbalanced target
    return df.drop(columns="Purchased"), df["Purchased"]


@pytest.mark.parametrize("cls", TOOLS)
def test_get_and_set_params_round_trip(cls):
    tool = cls()
    params = tool.get_params()
    assert params and cls(**params).get_params() == params
    first = next(iter(params))
    assert tool.set_params(**{first: params[first]}) is tool
    with pytest.raises(ValueError, match="Invalid setting"):
        tool.set_params(banana=1)


def test_set_params_checks_the_new_value_and_keeps_the_old_one_on_error():
    prep = kp.Preprocessor(scale="minmax")
    prep.set_params(scale="robust", fill="knn")
    assert prep.scale == "robust" and prep.fill == "knn" and "scale='robust'" in repr(prep)
    with pytest.raises(ValueError):
        prep.set_params(scale="banana")
    assert prep.scale == "robust"
    with pytest.raises(ValueError):
        kp.Balancer().set_params(method="banana")


def test_fit_accepts_y_and_arrays_get_a_clear_message():
    X, y = _xy()
    kp.Preprocessor().fit(X, y).transform(X)
    kp.Imputer().fit(X, y)
    kp.Scaler().fit(X.select_dtypes("number"), y)
    for tool in (kp.Preprocessor(), kp.Imputer(), kp.Scaler()):
        with pytest.raises(TypeError, match="pandas DataFrame"):
            tool.fit(X.to_numpy())


@pytest.mark.parametrize("make", [lambda: kp.Preprocessor(fill="knn", scale="power", encode="onehot"),
                                  lambda: kp.Imputer("regression"), lambda: kp.Scaler("quantile_normal")])
def test_fitted_objects_can_be_saved_and_loaded(make):
    X, _ = _xy()
    X = X.select_dtypes("number") if not isinstance(make(), kp.Preprocessor) else X
    tool = make().fit(X)
    loaded = pickle.loads(pickle.dumps(tool))
    pd.testing.assert_frame_equal(tool.transform(X), loaded.transform(X))


def test_feature_names_out():
    X, _ = _xy()
    prep = kp.Preprocessor(encode="onehot").fit(X)
    assert list(prep.get_feature_names_out()) == prep.feature_names_ == list(prep.transform(X).columns)
    with pytest.raises(RuntimeError):
        kp.Preprocessor().get_feature_names_out()


def test_balancer_matches_balance():
    X, y = _xy()
    X = kp.Preprocessor(scale="standard", encode="onehot").fit_transform(X)
    a = kp.Balancer("smote", k=3, seed=1).fit_resample(X, y)
    b = kp.balance(X, y, "smote", k=3, seed=1)
    assert a[0].equals(b[0]) and a[1].equals(b[1])
    assert kp.Balancer().fit(X, y).fit_resample(X, y)[1].value_counts().nunique() == 1
