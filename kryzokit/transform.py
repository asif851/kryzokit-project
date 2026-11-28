"""Scaling numeric columns."""
from ._utils import numeric_columns, pick_columns, require_numeric


def normalize(df, columns=None):
    """Min-max scaling: every value becomes a number from 0 to 1."""
    df = df.copy()
    cols = pick_columns(df, columns, numeric_columns(df))
    require_numeric(df, cols, "normalize")
    for c in cols:
        low = df[c].min()
        span = df[c].max() - low
        if span != span or span == 0:  # NaN (empty column) or constant column
            span = 1
        df[c] = (df[c] - low) / span
    return df


def standardize(df, columns=None):
    """Z-score scaling: mean becomes 0 and standard deviation becomes 1."""
    df = df.copy()
    cols = pick_columns(df, columns, numeric_columns(df))
    require_numeric(df, cols, "standardize")
    for c in cols:
        std = df[c].std(ddof=0)
        if std != std or std == 0:
            std = 1
        df[c] = (df[c] - df[c].mean()) / std
    return df
