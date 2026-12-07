"""Cleaning: names, text, duplicates, missing values and outliers."""
import re

import pandas as pd

from ._utils import category_columns, numeric_columns, pick_columns, require_numeric
from .impute import Imputer


def clean_name(name):
    """One column name tidied: ' Annual Income ($)' -> 'annual_income'."""
    return re.sub(r"[^0-9a-zA-Z]+", "_", str(name).strip().lower()).strip("_") or "column"


def clean_column_names(df):
    """Make column names lowercase with underscores: ' Annual Income ($)' -> 'annual_income'."""
    df = df.copy()
    used, new = set(), []
    for name in df.columns:
        base = clean_name(name)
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
def fill_missing(df, strategy="auto", columns=None, value=None, group_by=None, k=5, seed=0,
                 indicator=False, text=None):
    """Fill empty cells. Many strategies, one function.

        fill_missing(df)                              # numbers -> median, text -> most common
        fill_missing(df, "knn")                       # average of the 5 most similar rows
        fill_missing(df, "median", group_by="city")   # median PER CITY
        fill_missing(df, {"age": "mean", "city": "mode", "income": "knn"})

    strategy   auto, mean, median, trimmed_mean, mode, min, max, zero, constant, unknown,
               random, knn, regression, ffill, bfill, interpolate  (see kp.Imputer for details)
               or a dict {column: strategy}; add "rest" to say what the other columns get
    columns    only these columns (default: all suitable columns)
    value      the value for strategy="constant"
    group_by   use the statistic of each row's group (mean, median, mode, min, max, trimmed_mean)
    indicator  True adds a 0/1 column '<name>_was_missing' for every filled column
    text       for number-only strategies, what to do with text columns: None = leave, "mode" = fill

    Uses the whole table. To avoid data leakage in machine learning, use Preprocessor
    (or kp.Imputer) so that the numbers are learned from the training rows only.
    """
    return Imputer(strategy, columns, value, group_by, k, seed, indicator, text).fit_transform(df)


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
