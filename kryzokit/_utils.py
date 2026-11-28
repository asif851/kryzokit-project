"""Small helpers shared by the other modules (not part of the public API)."""
from pandas.api.types import is_bool_dtype, is_datetime64_any_dtype, is_numeric_dtype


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
