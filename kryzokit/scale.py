"""Scaling numeric columns with many methods, one simple interface.

    kp.scale(df, "robust")                              # one call
    kp.scale(df, {"income": "log", "age": "minmax"})    # a different method per column

    sc = kp.Scaler("standard").fit(train)               # learn from train ...
    test = sc.transform(test)                           # ... reuse on test (no leakage)
    original = sc.inverse_transform(test)               # and go back to the original units
"""
import math

import numpy as np

from ._utils import TransformerBase, check_frame, numeric_columns, pick_columns, require_numeric

METHODS = ("minmax", "standard", "robust", "maxabs", "log", "power", "quantile", "quantile_normal")
_ALIASES = {"normalize": "minmax", "zscore": "standard", "yeo-johnson": "power", "yeojohnson": "power",
            "uniform": "quantile"}
_erf = np.vectorize(math.erf, otypes=[float])


# ---------------------------------------------------------------------- math helpers
def _normal_ppf(p):
    """Inverse of the normal curve (Acklam's approximation, accurate to about 1e-9)."""
    p = np.asarray(p, dtype=float)
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00]
    out = np.empty_like(p)
    low, high = p < 0.02425, p > 1 - 0.02425
    mid = ~(low | high)
    q = p[mid] - 0.5
    r = q * q
    out[mid] = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
               (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    for part, sign in ((low, 1), (high, -1)):
        q = np.sqrt(-2 * np.log(p[part] if sign == 1 else 1 - p[part]))
        out[part] = sign * (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
                    ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    return out


def _normal_cdf(z):
    return 0.5 * (1 + _erf(np.asarray(z, dtype=float) / math.sqrt(2)))


def _yeo_johnson(x, lam):
    out = np.empty_like(x, dtype=float)
    pos = x >= 0
    out[pos] = np.log1p(x[pos]) if abs(lam) < 1e-8 else ((x[pos] + 1) ** lam - 1) / lam
    out[~pos] = -np.log1p(-x[~pos]) if abs(lam - 2) < 1e-8 else -((1 - x[~pos]) ** (2 - lam) - 1) / (2 - lam)
    return out


def _yeo_johnson_inverse(y, lam):
    out = np.empty_like(y, dtype=float)
    pos = y >= 0
    with np.errstate(invalid="ignore", divide="ignore"):
        out[pos] = np.expm1(y[pos]) if abs(lam) < 1e-8 else (lam * y[pos] + 1) ** (1 / lam) - 1
        out[~pos] = -np.expm1(-y[~pos]) if abs(lam - 2) < 1e-8 else 1 - (1 - (2 - lam) * y[~pos]) ** (1 / (2 - lam))
    return out


def _best_lambda(x):
    """The Yeo-Johnson lambda that makes the values look most like a normal curve."""
    if len(x) < 3 or np.ptp(x) == 0:
        return 1.0
    log_part = np.sum(np.sign(x) * np.log1p(np.abs(x)))
    best, best_ll = 1.0, -np.inf
    for lam in np.linspace(-2, 4, 121):
        var = np.var(_yeo_johnson(x, lam))
        if var <= 0 or not np.isfinite(var):
            continue
        ll = -len(x) / 2 * np.log(var) + (lam - 1) * log_part
        if ll > best_ll:
            best, best_ll = lam, ll
    return float(best)


def _safe(value, default):
    return default if value is None or not np.isfinite(value) or value == 0 else float(value)


# --------------------------------------------------------------------------- Scaler
class Scaler(TransformerBase):
    """Learn the scaling from one table, then apply the same numbers to any table.

    method         one word for all numeric columns, or a dict {column: word}
                   (add "rest" to say what the other numeric columns get)
    columns        only these columns (default: all numeric columns)
    feature_range  (low, high) for "minmax", default (0, 1)

    Methods
    -------
    minmax            squeeze into 0..1                         (sensitive to outliers)
    standard          mean 0, standard deviation 1              (z-score)
    robust            (value - median) / IQR                    (good when there are outliers)
    maxabs            divide by the biggest absolute value      (keeps zeros and signs)
    log               log(1 + value), for right-skewed money/count columns
    power             Yeo-Johnson: makes skewed data bell-shaped (then standardized)
    quantile          rank-based, spreads values evenly over 0..1
    quantile_normal   rank-based, result looks like a normal curve

    Missing values stay missing. Every method can be undone with inverse_transform().
    """

    def __init__(self, method="standard", columns=None, feature_range=(0, 1)):
        for m in (method.values() if isinstance(method, dict) else [method]):
            self._check(m)
        low, high = feature_range
        if not low < high:
            raise ValueError("feature_range must be (low, high) with low < high")
        self.method, self.columns, self.feature_range = method, columns, feature_range

    @staticmethod
    def _check(m):
        m = _ALIASES.get(m, m)
        if m not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, not {m!r}")
        return m

    def __repr__(self):
        return f"Scaler(method={self.method!r}, columns={self.columns!r})"

    # -------------------------------------------------------------------- fit
    def _make_plan(self, df):
        candidates = pick_columns(df, self.columns, numeric_columns(df))
        if isinstance(self.method, dict):
            listed = {c: self._check(m) for c, m in self.method.items() if c != "rest"}
            pick_columns(df, list(listed), [])
            require_numeric(df, list(listed), "scale")
            plan = dict(listed)
            if "rest" in self.method:
                rest = self._check(self.method["rest"])
                plan.update({c: rest for c in candidates if c not in listed})
            return plan
        require_numeric(df, candidates, "scale")
        return {c: self._check(self.method) for c in candidates}

    def fit(self, df, y=None):
        """Learn the scaling numbers from `df` (use your TRAINING data). `y` is ignored."""
        check_frame(df, "Scaler")
        self.plan_ = self._make_plan(df)
        self.params_ = {}
        for c, method in self.plan_.items():
            x = df[c].dropna().to_numpy(float)
            self.params_[c] = self._learn(x, method)
        return self

    def _learn(self, x, method):
        empty = len(x) == 0
        if method == "minmax":
            low = 0.0 if empty else x.min()
            return {"low": low, "span": 1.0 if empty else _safe(x.max() - low, 1.0)}
        if method == "standard":
            return {"center": 0.0 if empty else x.mean(), "spread": 1.0 if empty else _safe(x.std(), 1.0)}
        if method == "robust":
            q1, med, q3 = (0.0, 0.0, 1.0) if empty else np.percentile(x, [25, 50, 75])
            return {"center": med, "spread": _safe(q3 - q1, 1.0)}
        if method == "maxabs":
            return {"spread": 1.0 if empty else _safe(np.abs(x).max(), 1.0)}
        if method == "log":
            return {"shift": 0.0 if empty else min(0.0, float(x.min()))}
        if method == "power":
            lam = _best_lambda(x)
            y = _yeo_johnson(x, lam) if len(x) else x
            return {"lam": lam, "center": 0.0 if empty else y.mean(), "spread": 1.0 if empty else _safe(y.std(), 1.0)}
        # quantile / quantile_normal
        n = min(len(x), 1000)
        grid = np.linspace(0, 1, max(n, 2))
        return {"grid": grid, "values": np.quantile(x, grid) if len(x) else np.array([0.0, 1.0])}

    # -------------------------------------------------------------- transform
    def transform(self, df):
        """Scale `df` with the numbers learned by fit()."""
        check_frame(df, "Scaler")
        self._need_fit(df)
        df = df.copy()
        low, high = self.feature_range
        for c, method in self.plan_.items():
            x, p = df[c].to_numpy(float), self.params_[c]
            with np.errstate(invalid="ignore"):
                if method == "minmax":
                    y = (x - p["low"]) / p["span"] * (high - low) + low
                elif method in ("standard", "robust"):
                    y = (x - p["center"]) / p["spread"]
                elif method == "maxabs":
                    y = x / p["spread"]
                elif method == "log":
                    y = np.log1p(np.maximum(x - p["shift"], 0))
                elif method == "power":
                    y = np.full_like(x, np.nan)
                    ok = ~np.isnan(x)
                    y[ok] = (_yeo_johnson(x[ok], p["lam"]) - p["center"]) / p["spread"]
                else:
                    u = np.interp(x, p["values"], p["grid"])
                    y = _normal_ppf(np.clip(u, 1e-7, 1 - 1e-7)) if method == "quantile_normal" else u
                    y = np.where(np.isnan(x), np.nan, y)
            df[c] = y
        return df

    def inverse_transform(self, df):
        """Undo transform(): back to the original units (quantile methods are approximate)."""
        self._need_fit(df, only_present=True)
        df = df.copy()
        low, high = self.feature_range
        for c, method in self.plan_.items():
            if c not in df.columns:
                continue
            y, p = df[c].to_numpy(float), self.params_[c]
            with np.errstate(invalid="ignore"):
                if method == "minmax":
                    x = (y - low) / (high - low) * p["span"] + p["low"]
                elif method in ("standard", "robust"):
                    x = y * p["spread"] + p["center"]
                elif method == "maxabs":
                    x = y * p["spread"]
                elif method == "log":
                    x = np.expm1(y) + p["shift"]
                elif method == "power":
                    x = np.full_like(y, np.nan)
                    ok = ~np.isnan(y)
                    x[ok] = _yeo_johnson_inverse(y[ok] * p["spread"] + p["center"], p["lam"])
                else:
                    u = _normal_cdf(y) if method == "quantile_normal" else y
                    x = np.interp(u, p["grid"], p["values"])
                    x = np.where(np.isnan(y), np.nan, x)
            df[c] = x
        return df

    def fit_transform(self, df, y=None):
        """fit() and transform() on the same data (for the training set)."""
        return self.fit(df).transform(df)

    def _need_fit(self, df, only_present=False):
        if not hasattr(self, "plan_"):
            raise RuntimeError("Call fit() (or fit_transform) first, with your training data")
        if not only_present:
            absent = [c for c in self.plan_ if c not in df.columns]
            if absent:
                raise KeyError(f"These columns were present in fit() but are missing now: {absent}")


def scale(df, method="standard", columns=None, feature_range=(0, 1)):
    """Scale numeric columns in ONE call. Methods: minmax, standard, robust, maxabs, log,
    power, quantile, quantile_normal (see kp.Scaler). Uses the whole table: for machine learning
    use Preprocessor / Scaler so the numbers come from the training rows only."""
    return Scaler(method, columns, feature_range).fit_transform(df)
