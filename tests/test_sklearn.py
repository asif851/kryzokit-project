import pandas as pd
import pytest

import kryzokit as kp

sklearn = pytest.importorskip("sklearn")


def _xy():
    df = kp.sample_data(n=300).drop(columns="Customer ID").drop_duplicates()
    df["Purchased"] = (df["Satisfaction"].fillna(3) > 4).astype(int)       # an imbalanced target
    return df.drop(columns="Purchased"), df["Purchased"]


def test_clone_and_get_params_deep():
    from sklearn.base import clone
    for tool in (kp.Preprocessor(scale="robust", fill={"Age": "mean", "rest": "median"}),
                 kp.Imputer("knn", k=3), kp.Scaler({"a": "log"}), kp.Balancer("adasyn")):
        copy = clone(tool)
        assert copy is not tool and copy.get_params() == tool.get_params()
        tool.get_params(deep=True)


def test_works_inside_pipeline_and_cross_validation():
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    from sklearn.pipeline import Pipeline
    X, y = _xy()
    pipe = Pipeline([("prep", kp.Preprocessor(fill="knn", scale="robust", encode="onehot")),
                     ("model", LogisticRegression(max_iter=500))])
    scores = cross_val_score(pipe, X, y, cv=4)
    assert len(scores) == 4 and scores.mean() > 0.5
    pipe.fit(X, y)
    assert pipe.predict(X.iloc[:5]).shape == (5,)
    assert list(pipe[:-1].get_feature_names_out()) == pipe.named_steps["prep"].feature_names_


def test_grid_search_can_tune_the_preprocessing():
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV
    from sklearn.pipeline import Pipeline
    X, y = _xy()
    pipe = Pipeline([("prep", kp.Preprocessor(encode="onehot")), ("model", LogisticRegression(max_iter=500))])
    grid = GridSearchCV(pipe, {"prep__fill": ["median", "knn"], "prep__scale": ["standard", "robust", "power"]}, cv=3)
    grid.fit(X, y)
    assert set(grid.best_params_) == {"prep__fill", "prep__scale"}
    assert len(grid.cv_results_["params"]) == 6


def test_set_output_and_column_transformer_style_use():
    from sklearn.pipeline import make_pipeline
    X, _ = _xy()
    out = make_pipeline(kp.Preprocessor(scale="minmax", encode="onehot")).fit_transform(X)
    assert isinstance(out, pd.DataFrame) and out.isna().sum().sum() == 0


def test_model_and_scores_work_with_balanced_training_data():
    from sklearn.ensemble import RandomForestClassifier
    X, y = _xy()
    X_train, X_test, y_train, y_test, prep = kp.prepare_data(
        pd.concat([X, y], axis=1), "Purchased", stratify=True, balance="smote")
    model = RandomForestClassifier(n_estimators=20, random_state=0).fit(X_train, y_train)
    assert model.score(prep.transform(X.iloc[:20]), y.iloc[:20]) > 0.5
