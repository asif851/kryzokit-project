"""Filling missing values: many strategies, one simple interface.

    kp.fill_missing(df, "knn")                                # one call
    kp.fill_missing(df, {"age": "median", "city": "mode"})    # a different strategy per column

    imp = kp.Imputer("median", group_by="city").fit(train)    # learn from train ...
    test = imp.transform(test)                                # ... reuse on test (no leakage)
"""
import warnings

import numpy as np
import pandas as pd

from ._utils import TransformerBase, check_frame, numeric_columns, pick_columns

# strategies that learn ONE value per column from the data
_SIMPLE = ("mean", "median", "mode", "min", "max", "zero", "trimmed_mean", "constant", "unknown")
# strategies that use the order of the rows (time series style); nothing to learn
ROW_ORDER = ("ffill", "bfill", "interpolate")
STRATEGIES = ("auto",) + _SIMPLE + ROW_ORDER + ("random", "knn", "regression")
_ALIASES = {"most_frequent": "mode", "iterative": "regression", "forward_fill": "ffill",
            "backward_fill": "bfill", "linear": "interpolate"}
_NUMERIC_ONLY = {"mean", "median", "min", "max", "zero", "trimmed_mean", "interpolate", "knn", "regression"}
_GROUPABLE = {"mean", "median", "mode", "min", "max", "trimmed_mean"}
_REGRESSION_ROUNDS = 5


# ------------------------------------------------------------------------ helpers
def _parse(spec):
    """'median' -> ('median', None);  ('constant', 0) -> ('constant', 0)."""
    value = None
    if isinstance(spec, tuple) and len(spec) == 2 and spec[0] == "constant":
        spec, value = "constant", spec[1]
    spec = _ALIASES.get(spec, spec) if isinstance(spec, str) else spec
    if not isinstance(spec, str) or spec not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}, not {spec!r}")
    return spec, value


def _trimmed_mean(values, cut=0.1):
    v = np.sort(np.asarray(values, dtype=float))
    k = int(len(v) * cut)
    return v[k:len(v) - k].mean() if len(v) - 2 * k > 0 else v.mean()


def _stat(series, strategy, value):
    """The one value that replaces the missing cells of a column (None = nothing to use)."""
    if strategy == "constant":
        return value
    s = series.dropna()
    if len(s) == 0:
        return None
    if strategy == "mode":
        return s.mode().iloc[0]
    if strategy == "trimmed_mean":
        return _trimmed_mean(s)
    result = getattr(s, strategy)()          # mean / median / min / max
    return None if pd.isna(result) else result


def _nan_euclidean(Q, R):
    """Distance between every row of Q and every row of R, using only the features both rows have."""
    oq, orr = (~np.isnan(Q)).astype(float), (~np.isnan(R)).astype(float)
    q0, r0 = np.nan_to_num(Q), np.nan_to_num(R)
    common = oq @ orr.T
    squared = np.maximum((q0 ** 2) @ orr.T + oq @ (r0 ** 2).T - 2 * q0 @ r0.T, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        dist = np.sqrt(squared * Q.shape[1] / common)
    dist[common == 0] = np.inf
    return dist


# ------------------------------------------------------------------------ Imputer
class Imputer(TransformerBase):
    """Learn how to fill missing values from one table, then fill any table the same way.

    strategy   one word for all columns, or a dict {column: word} (add "rest" for the others)
    columns    only these columns (default: all suitable columns)
    value      the number/text for strategy "constant"
    group_by   fill with the statistic of the row's group, e.g. median income PER CITY
    k          neighbours for "knn"
    seed       for "random" (same seed -> same result)
    indicator  also add a 0/1 column '<name>_was_missing' for every filled column
    text       what to do with text columns when the strategy is for numbers only
               (None = leave them alone, "mode" = fill with the most common value)

    Strategies
    ----------
    auto          numbers -> median, text -> most common value
    mean median   column average / middle                       (numbers)
    trimmed_mean  average after cutting the 10 % lowest and highest (numbers)
    mode          most common value                             (any)
    min max zero  smallest / biggest value / 0                  (numbers)
    constant      the `value` you give, or ("constant", 5) inside a dict
    unknown       the text "Unknown"                            (text)
    random        a random real value of that column            (any)
    knn           average of the k most similar rows            (numbers)
    regression    predicted from the other numeric columns      (numbers)
    ffill bfill   copy the previous / next row's value          (any, uses row order)
    interpolate   straight line between the neighbouring rows   (numbers, uses row order)
    """

    def __init__(self, strategy="auto", columns=None, value=None, group_by=None, k=5, seed=0,
                 indicator=False, text=None):
        specs = strategy.values() if isinstance(strategy, dict) else [strategy]
        for spec in specs:
            name, own_value = _parse(spec)
            if name == "constant" and own_value is None and value is None:
                raise ValueError("strategy='constant' needs a value, e.g. fill_missing(df, 'constant', value=0)")
            if group_by is not None and name not in _GROUPABLE | {"auto", "constant", "unknown"}:
                raise ValueError(f"group_by works with {sorted(_GROUPABLE)}, not {name!r}")
        if text not in (None, "mode", "unknown", "random"):
            raise ValueError("text must be None, 'mode', 'unknown' or 'random'")
        if int(k) < 1:
            raise ValueError("k must be 1 or more")
        self.strategy, self.columns, self.value = strategy, columns, value
        self.group_by, self.k, self.seed = group_by, k, seed
        self.indicator, self.text = indicator, text

    def __repr__(self):
        return f"Imputer(strategy={self.strategy!r}, columns={self.columns!r}, group_by={self.group_by!r})"

    # ------------------------------------------------------------------- plan
    def _resolve(self, column, spec, is_number, explicit):
        """(strategy, value) for one column, or None to leave the column alone."""
        strategy, value = _parse(spec)
        value = self.value if value is None else value
        if strategy == "auto":
            strategy = "median" if is_number else "mode"
        if strategy in _NUMERIC_ONLY and not is_number:
            if explicit:
                raise ValueError(f"strategy='{strategy}' only works on numeric columns, "
                                 f"but these are not numeric: [{column!r}]")
            if self.text is None:
                return None
            strategy = self.text
        if strategy == "unknown":
            if is_number:
                raise ValueError(f"strategy='unknown' fills text, but {column!r} is numeric")
            strategy, value = "constant", "Unknown"
        if strategy == "zero":
            strategy, value = "constant", 0
        return strategy, value

    def _make_plan(self, df):
        numeric = set(numeric_columns(df))
        plan = {}
        if isinstance(self.strategy, dict):
            listed = {c: s for c, s in self.strategy.items() if c != "rest"}
            pick_columns(df, list(listed), [])
            for c, spec in listed.items():
                plan[c] = self._resolve(c, spec, c in numeric, True)
            if "rest" in self.strategy:
                for c in df.columns:
                    if c not in listed:
                        plan[c] = self._resolve(c, self.strategy["rest"], c in numeric, False)
        else:
            explicit = self.columns is not None
            for c in pick_columns(df, self.columns, df.columns):
                plan[c] = self._resolve(c, self.strategy, c in numeric, explicit)
        return {c: p for c, p in plan.items() if p is not None}

    # -------------------------------------------------------------------- fit
    def fit(self, df, y=None):
        """Learn everything from `df` (use your TRAINING data). `y` is ignored (scikit-learn style)."""
        check_frame(df, "Imputer")
        if self.group_by is not None:
            pick_columns(df, self.group_by, [])
        self.input_columns_ = list(df.columns)
        self.plan_ = self._make_plan(df)
        self.num_cols_ = numeric_columns(df)
        self.values_, self.group_values_, self.donors_ = {}, {}, {}

        for c, (strategy, value) in self.plan_.items():
            if strategy in ("knn", "regression") or strategy in ROW_ORDER:
                continue
            if strategy == "random":
                self.donors_[c] = df[c].dropna().to_numpy()
                continue
            fill = _stat(df[c], strategy, value)
            if fill is not None:
                self.values_[c] = fill
            if self.group_by is not None and strategy in _GROUPABLE and c != self.group_by:
                grouped = df.groupby(self.group_by)[c]
                if strategy == "mode":
                    stats = grouped.agg(lambda s: s.mode().iloc[0] if s.notna().any() else np.nan)
                elif strategy == "trimmed_mean":
                    stats = grouped.agg(lambda s: _trimmed_mean(s.dropna()) if s.notna().any() else np.nan)
                else:
                    stats = grouped.agg(strategy)
                self.group_values_[c] = stats.dropna()

        self._fit_numeric_models(df)
        self.indicator_columns_ = [c for c in self.plan_ if df[c].isna().any()] if self.indicator else []
        return self

    def _fit_numeric_models(self, df):
        self.knn_columns_ = [c for c, (s, _) in self.plan_.items() if s == "knn"]
        self.regression_columns_ = [c for c, (s, _) in self.plan_.items() if s == "regression"]
        if not (self.knn_columns_ or self.regression_columns_):
            return
        A = df[self.num_cols_].to_numpy(float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mean, std = np.nanmean(A, axis=0), np.nanstd(A, axis=0)
            low, high = np.nanmin(A, axis=0), np.nanmax(A, axis=0)
        self.has_data_ = ~np.isnan(mean)                 # False for a column that is completely empty
        self.mean_ = np.where(np.isnan(mean), 0.0, mean)
        self.std_ = np.where(np.isnan(std) | (std == 0), 1.0, std)
        self.low_ = np.where(np.isnan(low), -np.inf, low)
        self.high_ = np.where(np.isnan(high), np.inf, high)
        self.train_values_ = A
        self.train_scaled_ = (A - self.mean_) / self.std_
        self.coefficients_ = {}
        if self.regression_columns_:
            self._fit_regression(A)

    def _fit_regression(self, A):
        """Linear regression of each column on the others, repeated a few rounds (like MICE)."""
        mask = np.isnan(A)
        filled = np.where(mask, self.mean_, A)
        targets = [self.num_cols_.index(c) for c in self.regression_columns_]
        for _ in range(_REGRESSION_ROUNDS):
            for j in targets:
                observed = ~mask[:, j]
                if observed.sum() < 2:
                    continue
                others = [i for i in range(A.shape[1]) if i != j]
                Z = np.c_[np.ones(len(A)), (filled[:, others] - self.mean_[others]) / self.std_[others]]
                gram = Z[observed].T @ Z[observed] + 1e-3 * np.eye(Z.shape[1])
                w = np.linalg.solve(gram, Z[observed].T @ A[observed, j])
                self.coefficients_[j] = w
                filled[mask[:, j], j] = np.clip(Z[mask[:, j]] @ w, self.low_[j], self.high_[j])

    # -------------------------------------------------------------- transform
    def transform(self, df):
        """Fill the missing values of `df` with what fit() learned."""
        if not hasattr(self, "plan_"):
            raise RuntimeError("Call fit() (or fit_transform) first, with your training data")
        check_frame(df, "Imputer")
        needed = set(self.plan_) | ({self.group_by} if self.group_by is not None else set())
        if self.knn_columns_ or self.regression_columns_:
            needed |= set(self.num_cols_)
        absent = [c for c in self.input_columns_ if c in needed and c not in df.columns]
        if absent:
            raise KeyError(f"These columns were present in fit() but are missing now: {absent}")
        X = df.copy()
        flags = {f"{c}_was_missing": X[c].isna().to_numpy().astype(int) for c in self.indicator_columns_}
        rng = np.random.default_rng(self.seed)

        for c, (strategy, _) in self.plan_.items():
            if strategy == "ffill":
                X[c] = X[c].ffill().bfill()
            elif strategy == "bfill":
                X[c] = X[c].bfill().ffill()
            elif strategy == "interpolate":
                X[c] = X[c].interpolate(method="linear", limit_direction="both")
            elif strategy == "random":
                self._fill_random(X, c, rng)
            elif strategy not in ("knn", "regression"):
                self._fill_simple(X, c)
        if self.knn_columns_:
            self._apply_knn(X)
        if self.regression_columns_:
            self._apply_regression(X)

        for name, values in flags.items():
            X[name] = values
        return X

    def fit_transform(self, df, y=None):
        """fit() and transform() on the same data (for the training set)."""
        return self.fit(df).transform(df)

    def _fill_simple(self, X, c):
        if c in self.group_values_:
            group_fill = X[self.group_by].astype(object).map(self.group_values_[c])
            X[c] = X[c].fillna(group_fill)
        if c in self.values_:
            X[c] = X[c].fillna(self.values_[c])

    def _fill_random(self, X, c, rng):
        donors = self.donors_[c]
        missing = X[c].isna().to_numpy()
        if len(donors) and missing.any():
            values = X[c].to_numpy(copy=True)
            values[missing] = rng.choice(donors, int(missing.sum()))
            X[c] = values

    def _apply_knn(self, X):
        A = X[self.num_cols_].to_numpy(float)
        Z = (A - self.mean_) / self.std_
        targets = [(c, self.num_cols_.index(c)) for c in self.knn_columns_]
        rows = np.flatnonzero(np.isnan(A[:, [j for _, j in targets]]).any(axis=1))
        result = {j: A[:, j].copy() for _, j in targets}
        for start in range(0, len(rows), 500):               # in chunks, to keep memory small
            r = rows[start:start + 500]
            dist = _nan_euclidean(Z[r], self.train_scaled_)
            for _, j in targets:
                miss = np.isnan(A[r, j])
                donors = np.flatnonzero(~np.isnan(self.train_values_[:, j]))
                if not miss.any() or len(donors) == 0:
                    continue
                d = dist[miss][:, donors]
                kk = min(int(self.k), len(donors))
                nearest = np.argpartition(d, kk - 1, axis=1)[:, :kk]
                usable = np.isfinite(np.take_along_axis(d, nearest, 1))
                values = np.where(usable, self.train_values_[donors[nearest], j], 0.0)
                count = usable.sum(axis=1)
                fill = np.where(count > 0, values.sum(axis=1) / np.maximum(count, 1), self.mean_[j])
                result[j][r[miss]] = fill
        for c, j in targets:
            X[c] = result[j]

    def _apply_regression(self, X):
        A = X[self.num_cols_].to_numpy(float)
        mask = np.isnan(A)
        filled = np.where(mask, self.mean_, A)
        targets = [self.num_cols_.index(c) for c in self.regression_columns_]
        for _ in range(_REGRESSION_ROUNDS):
            for j in targets:
                if j not in self.coefficients_ or not mask[:, j].any():
                    continue
                others = [i for i in range(A.shape[1]) if i != j]
                Z = (filled[mask[:, j]][:, others] - self.mean_[others]) / self.std_[others]
                w = self.coefficients_[j]
                filled[mask[:, j], j] = np.clip(w[0] + Z @ w[1:], self.low_[j], self.high_[j])
        for j in targets:
            if self.has_data_[j]:                        # a completely empty column stays empty
                X[self.num_cols_[j]] = filled[:, j]
