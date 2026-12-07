"""One-call helpers: quick_clean, Preprocessor and prepare_data."""
import numpy as np
import pandas as pd

from ._utils import TransformerBase, category_columns, check_frame, numeric_columns
from .cleaning import _bounds, clean_column_names, clean_name, drop_duplicates, fill_missing, strip_text
from .imbalance import balance as _balance
from .impute import ROW_ORDER, Imputer
from .scale import Scaler
from .split import train_test_split


def quick_clean(df):
    """The everyday clean-up in ONE call.

    1. tidy column names  2. strip spaces in text  3. drop repeated rows
    4. fill missing values (numbers -> median, text -> most common)
    """
    df = clean_column_names(df)
    df = strip_text(df)
    df = drop_duplicates(df)
    return fill_missing(df)


def _check(value, allowed, name):
    if value not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, not {value!r}")


class Preprocessor(TransformerBase):
    """Learn the preprocessing from TRAINING data, then apply it to any data.

    This is how you avoid "data leakage": the median, the scaling numbers and the
    list of categories come from the training rows only, and the very same values
    are then used for the test rows (or for new data later).

        prep = Preprocessor(scale="standard", encode="onehot")
        X_train_ready = prep.fit_transform(X_train)
        X_test_ready = prep.transform(X_test)

    Settings (all optional)
    -----------------------
    clean_names         tidy the column names                      (True)
    strip_text          remove spaces around text values           (True)
    drop_missing_above  drop columns with a larger missing share   (None, or e.g. 0.5)
    fill                missing values. "auto", "mean", "median", "trimmed_mean", "mode", "min", "max",
                        "zero", "constant", "unknown", "random", "knn", "regression", or None (leave
                        them). Or a dict {column: strategy} (+ "rest"). See kp.Imputer.   ("auto")
    fill_value          the value for fill="constant"
    fill_group_by       fill with the statistic of each row's group, e.g. "city"
    knn_neighbors       neighbours for fill="knn"                  (5)
    missing_indicator   add a 0/1 '<name>_was_missing' column for every filled column  (False)
    outliers            None, "iqr" or "zscore": clip extreme numbers
    outlier_factor      override the default 1.5 (iqr) / 3 (zscore)
    scale               None, "minmax", "standard", "robust", "maxabs", "log", "power", "quantile",
                        "quantile_normal", or a dict {column: method}. See kp.Scaler.
    scale_range         (low, high) for scale="minmax"             ((0, 1))
    encode              None, "onehot" or "label"
    drop_first          with onehot, drop one column per category  (False)
    seed                for fill="random"                          (0)

    Pass only the FEATURES (without the target column). Extra columns that were not
    there during fit() are ignored by transform(). In dicts, write column names the way you
    like: they are tidied the same way as the columns.
    """

    def __init__(self, clean_names=True, strip_text=True, drop_missing_above=None, fill="auto",
                 outliers=None, outlier_factor=None, scale=None, encode=None, drop_first=False,
                 fill_value=None, fill_group_by=None, knn_neighbors=5, missing_indicator=False,
                 scale_range=(0, 1), seed=0):
        if fill is not None:
            Imputer(fill, value=fill_value, group_by=fill_group_by, k=knn_neighbors)   # checks the settings
            for strategy in (fill.values() if isinstance(fill, dict) else [fill]):
                if strategy in ROW_ORDER:
                    raise ValueError(f"fill={strategy!r} uses the order of the rows, so it cannot be learned "
                                     f"from training data. Use kp.fill_missing(df, {strategy!r}) before splitting.")
        _check(outliers, (None, "iqr", "zscore"), "outliers")
        if scale is not None:
            Scaler(scale, feature_range=scale_range)                                     # checks the settings
        _check(encode, (None, "onehot", "label"), "encode")
        if drop_missing_above is not None and not 0 <= drop_missing_above <= 1:
            raise ValueError("drop_missing_above must be between 0 and 1")
        self.clean_names = clean_names
        self.strip_text = strip_text
        self.drop_missing_above = drop_missing_above
        self.fill = fill
        self.fill_value = fill_value
        self.fill_group_by = fill_group_by
        self.knn_neighbors = knn_neighbors
        self.missing_indicator = missing_indicator
        self.outliers = outliers
        self.outlier_factor = outlier_factor
        self.scale = scale
        self.scale_range = scale_range
        self.encode = encode
        self.drop_first = drop_first
        self.seed = seed

    def __repr__(self):
        settings = ", ".join(f"{k}={v!r}" for k, v in self.get_params().items())
        return f"Preprocessor({settings})"

    # ------------------------------------------------------------------ steps
    def _prepare(self, df):
        check_frame(df, "Preprocessor")
        X = clean_column_names(df) if self.clean_names else df.copy()
        if X.columns.duplicated().any():
            raise ValueError("Column names must be unique (try clean_names=True)")
        for c in X.columns:
            if isinstance(X[c].dtype, pd.CategoricalDtype):
                X[c] = X[c].astype(object)
        return strip_text(X) if self.strip_text else X

    def _names(self, setting):
        """Tidy the column names used as dict keys, the same way the columns are tidied."""
        if self.clean_names and isinstance(setting, dict):
            return {(k if k == "rest" else clean_name(k)): v for k, v in setting.items()}
        return setting

    def _clip(self, X):
        for c, (low, high) in self.bounds_.items():
            X[c] = X[c].clip(low, high)
        return X

    def _encode(self, X):
        if not self.encode:
            return X
        parts = []
        for c in X.columns:
            if c not in self.categories_:
                parts.append(X[c])
                continue
            categories = self.categories_[c]
            if self.encode == "label":
                numbers = {value: i for i, value in enumerate(categories)}
                parts.append(X[c].map(numbers).fillna(-1).astype(int))  # unknown or missing -> -1
            else:
                use = categories[1:] if self.drop_first else categories
                parts.extend((X[c] == value).astype(int).rename(f"{c}_{value}") for value in use)
        return pd.concat(parts, axis=1) if parts else X

    # -------------------------------------------------------------------- API
    def fit(self, df, y=None):
        """Learn everything from `df` (use your TRAINING data). `y` is ignored (scikit-learn style)."""
        X = self._prepare(df)
        self.input_columns_ = list(X.columns)

        if self.drop_missing_above is None:
            self.dropped_columns_ = []
        else:
            share = X.isna().mean()
            self.dropped_columns_ = [c for c in X.columns if share[c] > self.drop_missing_above]
        X = X.drop(columns=self.dropped_columns_)
        self.numeric_columns_ = numeric_columns(X)
        self.category_columns_ = category_columns(X)

        self.imputer_ = None
        if self.fill is not None:
            group = clean_name(self.fill_group_by) if self.clean_names and self.fill_group_by else self.fill_group_by
            self.imputer_ = Imputer(self._names(self.fill), value=self.fill_value, group_by=group,
                                    k=self.knn_neighbors, seed=self.seed, indicator=self.missing_indicator,
                                    text="mode").fit(X)
            X = self.imputer_.transform(X)

        self.bounds_ = {}
        if self.outliers:
            for c in self.numeric_columns_:
                low, high = _bounds(X[c], self.outliers, self.outlier_factor)
                if not (pd.isna(low) or pd.isna(high)):
                    self.bounds_[c] = (low, high)
        X = self._clip(X)

        self.scaler_ = None
        if self.scale:
            self.scaler_ = Scaler(self._names(self.scale), columns=self.numeric_columns_,
                                  feature_range=self.scale_range).fit(X)
            X = self.scaler_.transform(X)

        self.categories_ = {}
        if self.encode:
            for c in self.category_columns_:
                self.categories_[c] = sorted(X[c].dropna().unique(), key=str)
        self.feature_names_ = list(self._encode(X).columns)
        return self

    def transform(self, df):
        """Apply what fit() learned. Works on test data or brand-new data."""
        if not hasattr(self, "input_columns_"):
            raise RuntimeError("Call fit() (or fit_transform) first, with your training data")
        X = self._prepare(df)
        missing = [c for c in self.input_columns_ if c not in X.columns]
        if missing:
            raise KeyError(f"These columns were present in fit() but are missing now: {missing}")
        X = X[self.input_columns_].drop(columns=self.dropped_columns_)
        if self.imputer_ is not None:
            X = self.imputer_.transform(X)
        X = self._clip(X)
        if self.scaler_ is not None:
            X = self.scaler_.transform(X)
        return self._encode(X)

    def fit_transform(self, df, y=None):
        """fit() and transform() on the same data (for the training set)."""
        return self.fit(df).transform(df)

    def get_feature_names_out(self, input_features=None):
        """Names of the output columns (scikit-learn style)."""
        if not hasattr(self, "feature_names_"):
            raise RuntimeError("Call fit() (or fit_transform) first, with your training data")
        return np.array(self.feature_names_, dtype=object)


def prepare_data(df, target, test_size=0.2, seed=42, stratify=False, balance=None,
                 balance_strategy="auto", **options):
    """Split, fit on train, transform both: the whole ML preparation in ONE line.

        X_train, X_test, y_train, y_test, prep = prepare_data(df, "Purchased")
        X_train, X_test, y_train, y_test, prep = prepare_data(df, "Purchased", stratify=True,
                                                              fill="knn", scale="robust", balance="smote")

    Rows without a target value are dropped first. `options` are the Preprocessor
    settings; by default numbers are standardized and text is one-hot encoded.
    balance   None, or a kp.balance method ("smote", "oversample", "undersample", "adasyn", ...).
              Only the TRAINING rows are balanced; the test rows stay untouched and honest.
    The last returned item is the fitted Preprocessor: keep it to prepare new data later.
    """
    if target not in df.columns:
        raise KeyError(f"Target column {target!r} not found. Available columns: {list(df.columns)}")
    df = df.dropna(subset=[target])
    X_train, X_test, y_train, y_test = train_test_split(df, target, test_size, seed, stratify)
    settings = {"scale": "standard", "encode": "onehot", "seed": seed}
    settings.update(options)
    prep = Preprocessor(**settings)
    X_train, X_test = prep.fit_transform(X_train), prep.transform(X_test)
    if balance:
        X_train, y_train = _balance(X_train, y_train, method=balance, strategy=balance_strategy, seed=seed)
    return X_train, X_test, y_train, y_test, prep
