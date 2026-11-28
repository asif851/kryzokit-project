"""Cleaning: names, text, duplicates, missing values and outliers."""
import re

import pandas as pd

from ._utils import category_columns, numeric_columns, pick_columns, require_numeric


def clean_column_names(df):
    """Make column names lowercase with underscores: ' Annual Income ($)' -> 'annual_income'."""
    df = df.copy()
    used, new = set(), []
    for name in df.columns:
        base = re.sub(r"[^0-9a-zA-Z]+", "_", str(name).strip().lower()).strip("_") or "column"
        candidate, k = base, 2
        while candidate in used:
            candidate = f"{base}_{k}"
            k += 1
        used.add(candidate)
        new.append(candidate)
    df.columns = new
    return df


def strip_text(df, columns=None):
    """Remove spaces at the start and end of text values ('Dhaka ' -> 'Dhaka')."""
    df = df.copy()
    for c in pick_columns(df, columns, category_columns(df)):
        df[c] = df[c].astype(object).map(lambda v: v.strip() if isinstance(v, str) else v)
    return df


def drop_duplicates(df, subset=None):
    """Remove repeated rows (keeps the first one) and renumber the rows."""
    subset = pick_columns(df, subset, df.columns) if subset is not None else None
    return df.drop_duplicates(subset=subset).reset_index(drop=True)


# ----------------------------------------------------------------- missing values
_STRATEGIES = ("auto", "mean", "median", "mode", "constant")


def _fill_value(series, strategy, value, is_numeric):
    """The single value that should replace the missing cells of one column."""
    if strategy == "constant":
        return value
    if strategy == "auto":
        strategy = "median" if is_numeric else "mode"
    if strategy in ("mean", "median"):
        result = series.mean() if strategy == "mean" else series.median()
    else:
        modes = series.mode()
        result = modes.iloc[0] if len(modes) else None
    return None if result is None or pd.isna(result) else result


def fill_missing(df, strategy="auto", columns=None, value=None):
    """Fill empty cells.

    strategy="auto"     numbers -> median, text -> most common value (default)
    strategy="mean"     column average (numeric columns only)
    strategy="median"   column middle value (numeric columns only)
    strategy="mode"     most common value
    strategy="constant" the `value` you give, e.g. fill_missing(df, "constant", value=0)

    columns=None means "all suitable columns".
    """
    if strategy not in _STRATEGIES:
        raise ValueError(f"strategy must be one of {_STRATEGIES}, not {strategy!r}")
    if strategy == "constant" and value is None:
        raise ValueError("strategy='constant' needs a value, e.g. fill_missing(df, 'constant', value=0)")
    df = df.copy()
    numeric = numeric_columns(df)
    if columns is None:
        cols = numeric if strategy in ("mean", "median") else list(df.columns)
    else:
        cols = pick_columns(df, columns, [])
        if strategy in ("mean", "median"):
            require_numeric(df, cols, f"strategy='{strategy}'")
    for c in cols:
        fill = _fill_value(df[c], strategy, value, c in numeric)
        if fill is not None:
            df[c] = df[c].fillna(fill)
    return df


def drop_missing_columns(df, threshold=0.5):
    """Drop columns where MORE than `threshold` (0 to 1) of the values are missing."""
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    if len(df) == 0:
        return df.copy()
    fraction = df.isna().mean()
    return df.drop(columns=[c for c in df.columns if fraction[c] > threshold])


def drop_missing_rows(df, columns=None):
    """Drop rows that have a missing value (in `columns`, or in any column)."""
    columns = pick_columns(df, columns, []) if columns is not None else None
    return df.dropna(subset=columns).reset_index(drop=True)


# ----------------------------------------------------------------------- outliers
def _bounds(series, method, factor):
    """Lowest and highest value that still counts as 'normal'."""
    s = series.dropna()
    if method == "iqr":
        f = 1.5 if factor is None else factor
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        spread = q3 - q1
        return q1 - f * spread, q3 + f * spread
    if method == "zscore":
        f = 3 if factor is None else factor
        mean, std = s.mean(), s.std(ddof=0)
        return mean - f * std, mean + f * std
    raise ValueError("method must be 'iqr' or 'zscore'")


def clip_outliers(df, columns=None, method="iqr", factor=None):
    """Pull extreme values back to the nearest normal value (rows are kept).

    method="iqr"    normal = Q1 - 1.5*IQR ... Q3 + 1.5*IQR   (default factor 1.5)
    method="zscore" normal = mean +- 3 standard deviations   (default factor 3)
    """
    df = df.copy()
    cols = pick_columns(df, columns, numeric_columns(df))
    require_numeric(df, cols, "clip_outliers")
    for c in cols:
        low, high = _bounds(df[c], method, factor)
        if not (pd.isna(low) or pd.isna(high)):
            df[c] = df[c].clip(low, high)
    return df


def remove_outliers(df, columns=None, method="iqr", factor=None):
    """Drop the rows that contain an extreme value (see clip_outliers for the rules)."""
    cols = pick_columns(df, columns, numeric_columns(df))
    require_numeric(df, cols, "remove_outliers")
    keep = pd.Series(True, index=df.index)
    for c in cols:
        low, high = _bounds(df[c], method, factor)
        if not (pd.isna(low) or pd.isna(high)):
            keep &= df[c].isna() | ((df[c] >= low) & (df[c] <= high))
    return df[keep].reset_index(drop=True)
