"""Small helpers shared by the other modules (not part of the public API)."""
import inspect

import pandas as pd
from pandas.api.types import is_bool_dtype, is_datetime64_any_dtype, is_numeric_dtype

try:  # scikit-learn is optional: with it installed, our classes are real scikit-learn estimators
    from sklearn.base import BaseEstimator as _Estimator
    from sklearn.base import TransformerMixin as _Transformer
except ImportError:  # pragma: no cover - exercised only where scikit-learn is missing
    class _Estimator:
        pass

    class _Transformer:
        pass


class ParamsMixin(_Estimator):
    """get_params / set_params, so that scikit-learn tools (clone, Pipeline, GridSearchCV) work.

    Rule used by all our classes: __init__ only checks and stores its arguments, unchanged."""

    @classmethod
    def _param_names(cls):
        parameters = inspect.signature(cls.__init__).parameters.values()
        return [p.name for p in parameters if p.name != "self" and p.kind != p.VAR_KEYWORD]

    def get_params(self, deep=True):
        """The settings this object was created with, as a dict."""
        return {name: getattr(self, name) for name in self._param_names()}

    def set_params(self, **params):
        """Change settings (they are checked again). Returns self."""
        valid = self._param_names()
        for name in params:
            if name not in valid:
                raise ValueError(f"Invalid setting {name!r} for {type(self).__name__}. Valid settings: {valid}")
        self.__init__(**{**self.get_params(), **params})
        return self


class TransformerBase(_Transformer, ParamsMixin):
    """Base of Preprocessor, Imputer and Scaler."""


def check_frame(df, who):
    """These tools work on pandas tables: say so clearly if something else arrives."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{who} works on a pandas DataFrame (it needs column names), not on {type(df).__name__}. "
                        f"Convert first: pd.DataFrame(data, columns=[...])")


def numeric_columns(df):
    """Names of numeric columns (booleans are not counted as numbers)."""
    return [c for c in df.columns if is_numeric_dtype(df[c]) and not is_bool_dtype(df[c])]


def category_columns(df):
    """Names of text / category columns (not numbers, booleans or dates)."""
    return [
        c for c in df.columns
        if not is_numeric_dtype(df[c]) and not is_bool_dtype(df[c]) and not is_datetime64_any_dtype(df[c])
    ]


def pick_columns(df, columns, default):
    """Return a list of column names, checking that they exist.

    columns=None  -> use `default`
    columns="a"   -> ["a"]
    """
    if columns is None:
        return list(default)
    if isinstance(columns, str):
        columns = [columns]
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"Column(s) not found: {missing}. Available columns: {list(df.columns)}")
    return list(columns)


def require_numeric(df, columns, action):
    """Raise a friendly error if any of `columns` is not numeric."""
    numeric = set(numeric_columns(df))
    bad = [c for c in columns if c not in numeric]
    if bad:
        raise ValueError(f"{action} only works on numeric columns, but these are not numeric: {bad}")
