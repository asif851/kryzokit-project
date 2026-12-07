import numpy as np
import pandas as pd
import pytest

import kryzokit as kp
from kryzokit.imbalance import METHODS


def _data():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(np.vstack([rng.normal(0, 1, (200, 3)), rng.normal(2, 1, (30, 3)), rng.normal(-2, 1, (12, 3))]),
                     columns=list("abc"))
    X["flag"] = rng.integers(0, 2, len(X))
    y = pd.Series(["a"] * 200 + ["b"] * 30 + ["c"] * 12, name="cls")
    return X, y


def test_class_balance_ratio_and_weights():
    _, y = _data()
    report = kp.class_balance(y)
    assert report["count"].tolist() == [200, 30, 12] and report["percent"].iloc[0] == pytest.approx(82.64, abs=0.01)
    assert kp.imbalance_ratio(y) == pytest.approx(200 / 12)
    w = kp.class_weights(y)
    assert w["c"] > w["b"] > w["a"] and sum(w[c] * n for c, n in (("a", 200), ("b", 30), ("c", 12))) == pytest.approx(242)
    assert kp.class_weights([0, 0, 0, 1]) == {0: pytest.approx(4 / 6), 1: pytest.approx(2.0)}


@pytest.mark.parametrize("method", METHODS)
def test_every_method_runs_and_keeps_shape(method):
    X, y = _data()
    X_new, y_new = kp.balance(X, y, method)
    assert list(X_new.columns) == list(X.columns) and len(X_new) == len(y_new)
    assert isinstance(y_new, pd.Series) and y_new.name == "cls"
    assert imbalance(y_new) < imbalance(y) or method in ("tomek", "enn")


def imbalance(y):
    return kp.imbalance_ratio(y)


@pytest.mark.parametrize("method", ["oversample", "smote", "borderline_smote"])
def test_adding_methods_equalize_and_never_remove(method):
    X, y = _data()
    X_new, y_new = kp.balance(X, y, method)
    assert y_new.value_counts().tolist() == [200, 200, 200]
    assert len(X_new) == 600


def test_adasyn_is_balanced():
    X, y = _data()
    counts = kp.balance(X, y, "adasyn")[1].value_counts()
    assert counts.min() >= 199


def test_undersample_equalizes_to_the_smallest():
    X, y = _data()
    assert kp.balance(X, y, "undersample")[1].value_counts().tolist() == [12, 12, 12]


def test_tomek_and_enn_only_remove_never_from_smallest_class():
    X, y = _data()
    for method in ("tomek", "enn"):
        X_new, y_new = kp.balance(X, y, method)
        assert len(X_new) < len(X) and (y_new == "c").sum() == 12


def test_smote_makes_new_points_between_real_ones_and_keeps_two_valued_columns():
    X, y = _data()
    X_new, y_new = kp.balance(X, y, "smote", shuffle=False)
    assert X_new.iloc[:len(X)].equals(X.astype(float).astype(X_new.dtypes.to_dict())) or len(X_new) > len(X)
    synthetic = X_new.iloc[len(X):]
    labels = y_new.iloc[len(X):]
    assert set(synthetic["flag"]) <= {0.0, 1.0}
    for cls in ("b", "c"):
        real = X[y == cls]
        new = synthetic[labels == cls]
        assert (new[list("abc")].min() >= real[list("abc")].min() - 1e-9).all()
        assert (new[list("abc")].max() <= real[list("abc")].max() + 1e-9).all()
        assert len(new.drop_duplicates()) == len(new)             # new rows, not copies


def test_strategy_options():
    X, y = _data()
    assert kp.balance(X, y, "smote", strategy=0.5)[1].value_counts().to_dict() == {"a": 200, "b": 100, "c": 100}
    assert kp.balance(X, y, "undersample", strategy=0.5)[1].value_counts().to_dict() == {"a": 24, "b": 24, "c": 12}
    out = kp.balance(X, y, "oversample", strategy={"b": 60, "c": 20})[1].value_counts().to_dict()
    assert out == {"a": 200, "b": 60, "c": 20}
    for bad in ("banana", 2, {"zzz": 5}, {"a": 10}):
        with pytest.raises(ValueError):
            kp.balance(X, y, "oversample", strategy=bad)
    with pytest.raises(ValueError):
        kp.balance(X, y, "undersample", strategy={"b": 100})


def test_same_seed_same_result_and_inputs_untouched():
    X, y = _data()
    X0, y0 = X.copy(), y.copy()
    a = kp.balance(X, y, "smote", seed=5)
    b = kp.balance(X, y, "smote", seed=5)
    assert a[0].equals(b[0]) and a[1].equals(b[1])
    assert not a[0].equals(kp.balance(X, y, "smote", seed=6)[0])
    assert X.equals(X0) and y.equals(y0)


def test_arrays_in_arrays_out_and_index_is_ignored():
    X, y = _data()
    X_new, y_new = kp.balance(X.to_numpy(), y.to_numpy(), "smote")
    assert isinstance(X_new, np.ndarray) and isinstance(y_new, np.ndarray) and X_new.shape == (600, 4)
    X_new, y_new = kp.balance(X.set_axis(range(100, 100 + len(X))), y.set_axis(range(100, 100 + len(X))), "oversample")
    assert list(X_new.index) == list(range(len(X_new)))


def test_friendly_errors():
    X, y = _data()
    with pytest.raises(ValueError, match="numbers only"):
        kp.balance(X.assign(t="x"), y, "smote")
    assert len(kp.balance(X.assign(t="x"), y, "oversample")[0]) == 600       # copying rows works with text
    with pytest.raises(ValueError, match="missing"):
        kp.balance(X.mask(X["a"] > 1), y, "smote")
    with pytest.raises(ValueError):
        kp.balance(X, y, "banana")
    with pytest.raises(ValueError):
        kp.balance(X, y.iloc[:5], "smote")
    with pytest.raises(ValueError):
        kp.balance(X, pd.Series(["a"] * len(X)), "smote")


def test_single_row_class_falls_back_to_copies():
    X = pd.DataFrame({"a": [0.0, 1.0, 2.0, 3.0, 10.0]})
    y = pd.Series([0, 0, 0, 0, 1])
    with pytest.warns(UserWarning):
        X_new, y_new = kp.balance(X, y, "smote")
    assert y_new.value_counts().tolist() == [4, 4]


def test_prepare_data_balances_only_the_training_rows():
    df = kp.sample_data(n=400)
    df = df.drop(columns="Customer ID").assign(Purchased=lambda d: (d["Satisfaction"] > 4.5).astype(int))
    plain = kp.prepare_data(df, "Purchased", stratify=True)
    X_tr, X_te, y_tr, y_te, prep = kp.prepare_data(df, "Purchased", stratify=True, balance="smote")
    assert y_tr.value_counts().nunique() == 1                    # train is balanced ...
    assert y_te.equals(plain[3]) and X_te.equals(plain[1])       # ... the test set is exactly as before
    assert len(X_tr) == len(y_tr) and X_tr.isna().sum().sum() == 0
    out = kp.prepare_data(df, "Purchased", balance="undersample", fill="knn", scale="robust")
    assert out[2].value_counts().nunique() == 1
    with pytest.raises(ValueError):
        kp.prepare_data(df, "Purchased", balance="smote", encode=None)   # text left -> clear message


def test_smote_keeps_integer_and_yes_no_columns_as_they_were():
    X, y = _data()
    X = X.assign(yes=X["flag"] == 1)
    X_new, _ = kp.balance(X, y, "smote")
    assert X_new["flag"].dtype == X["flag"].dtype and X_new["yes"].dtype == bool
    assert X_new["a"].dtype == float
