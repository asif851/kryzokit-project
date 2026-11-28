"""One-call helpers: quick_clean, Preprocessor and prepare_data."""
import pandas as pd

from ._utils import category_columns, numeric_columns
from .cleaning import _bounds, _fill_value, clean_column_names, drop_duplicates, fill_missing, strip_text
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


class Preprocessor:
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
    fill                "auto", "mean", "median", "mode" or None   ("auto")
    outliers            None, "iqr" or "zscore": clip extreme numbers
    outlier_factor      override the default 1.5 (iqr) / 3 (zscore)
    scale               None, "minmax" or "standard"
    encode              None, "onehot" or "label"
    drop_first          with onehot, drop one column per category  (False)

    Pass only the FEATURES (without the target column). Extra columns that were not
    there during fit() are ignored by transform().
    """

    def __init__(self, clean_names=True, strip_text=True, drop_missing_above=None, fill="auto",
                 outliers=None, outlier_factor=None, scale=None, encode=None, drop_first=False):
        _check(fill, (None, "auto", "mean", "median", "mode"), "fill")
        _check(outliers, (None, "iqr", "zscore"), "outliers")
        _check(scale, (None, "minmax", "standard"), "scale")
        _check(encode, (None, "onehot", "label"), "encode")
        if drop_missing_above is not None and not 0 <= drop_missing_above <= 1:
            raise ValueError("drop_missing_above must be between 0 and 1")
        self.clean_names = clean_names
        self.strip_text = strip_text
        self.drop_missing_above = drop_missing_above
        self.fill = fill
        self.outliers = outliers
        self.outlier_factor = outlier_factor
        self.scale = scale
        self.encode = encode
        self.drop_first = drop_first

    def __repr__(self):
        settings = ", ".join(f"{k}={v!r}" for k, v in vars(self).items() if not k.endswith("_"))
        return f"Preprocessor({settings})"

    # ------------------------------------------------------------------ steps
    def _prepare(self, df):
        X = clean_column_names(df) if self.clean_names else df.copy()
        if X.columns.duplicated().any():
            raise ValueError("Column names must be unique (try clean_names=True)")
        for c in X.columns:
            if isinstance(X[c].dtype, pd.CategoricalDtype):
                X[c] = X[c].astype(object)
        return strip_text(X) if self.strip_text else X

    def _fill(self, X):
        for c, value in self.fill_values_.items():
            X[c] = X[c].fillna(value)
        return X

    def _clip(self, X):
        for c, (low, high) in self.bounds_.items():
            X[c] = X[c].clip(low, high)
        return X

    def _scale(self, X):
        for c, (center, spread) in self.scale_params_.items():
            X[c] = (X[c] - center) / spread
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
    def fit(self, df):
        """Learn everything from `df` (use your TRAINING data)."""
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

        self.fill_values_ = {}
        if self.fill is not None:
            for c in X.columns:
                is_num = c in self.numeric_columns_
                if self.fill == "auto":
                    strategy = "median" if is_num else "mode"
                elif self.fill in ("mean", "median") and not is_num:
                    strategy = "mode"
                else:
                    strategy = self.fill
                value = _fill_value(X[c], strategy, None, is_num)
                if value is not None:
                    self.fill_values_[c] = value
        X = self._fill(X)

        self.bounds_ = {}
        if self.outliers:
            for c in self.numeric_columns_:
                low, high = _bounds(X[c], self.outliers, self.outlier_factor)
                if not (pd.isna(low) or pd.isna(high)):
                    self.bounds_[c] = (low, high)
        X = self._clip(X)

        self.scale_params_ = {}
        if self.scale:
            for c in self.numeric_columns_:
                if self.scale == "minmax":
                    center = X[c].min()
                    spread = X[c].max() - center
                else:
                    center, spread = X[c].mean(), X[c].std(ddof=0)
                if pd.isna(spread) or spread == 0:
                    spread = 1.0
                if pd.isna(center):
                    center = 0.0
                self.scale_params_[c] = (center, spread)
        X = self._scale(X)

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
        return self._encode(self._scale(self._clip(self._fill(X))))

    def fit_transform(self, df):
        """fit() and transform() on the same data (for the training set)."""
        return self.fit(df).transform(df)


def prepare_data(df, target, test_size=0.2, seed=42, stratify=False, **options):
    """Split, fit on train, transform both: the whole ML preparation in ONE line.

        X_train, X_test, y_train, y_test, prep = prepare_data(df, "Purchased")

    Rows without a target value are dropped first. `options` are the Preprocessor
    settings; by default numbers are standardized and text is one-hot encoded.
    The last returned item is the fitted Preprocessor: keep it to prepare new data later.
    """
    if target not in df.columns:
        raise KeyError(f"Target column {target!r} not found. Available columns: {list(df.columns)}")
    df = df.dropna(subset=[target])
    X_train, X_test, y_train, y_test = train_test_split(df, target, test_size, seed, stratify)
    settings = {"scale": "standard", "encode": "onehot"}
    settings.update(options)
    prep = Preprocessor(**settings)
    return prep.fit_transform(X_train), prep.transform(X_test), y_train, y_test, prep
