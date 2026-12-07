"""Quick reports about a table."""
import re

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_datetime64_any_dtype, is_numeric_dtype


def missing_report(df):
    """How many values are missing in each column (most missing first)."""
    missing = df.isna().sum()
    percent = (missing / len(df) * 100).round(2) if len(df) else missing * 0.0
    report = pd.DataFrame({"missing": missing, "percent": percent})
    return report.sort_values("missing", ascending=False, kind="stable")


def overview(df):
    """One row per column: type, missing, unique values and an example value."""
    rows = {}
    for c in df.columns:
        s = df[c]
        present = s.dropna()
        rows[c] = {
            "dtype": str(s.dtype),
            "missing": int(s.isna().sum()),
            "percent": round(float(s.isna().mean()) * 100, 2) if len(s) else 0.0,
            "unique": int(s.nunique()),
            "example": present.iloc[0] if len(present) else None,
        }
    return pd.DataFrame.from_dict(rows, orient="index")


# ------------------------------------------------------------------- full report
class DataReport:
    """Result of data_report(): print it to read it.

    .table     one row per column (type, missing %, unique, skew, outliers, notes)
    .tips      list of suggestions, each one names the kryzokit function that helps
    """

    def __init__(self, text, table, tips):
        self.text, self.table, self.tips = text, table, tips

    def __repr__(self):
        return self.text

    __str__ = __repr__


def _outlier_count(s):
    s = s.dropna()
    if len(s) < 4:
        return 0
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    spread = q3 - q1
    return int(((s < q1 - 1.5 * spread) | (s > q3 + 1.5 * spread)).sum())


def _looks_like_id(s, name):
    present = s.dropna()
    if len(present) < 3 or present.nunique() < 0.95 * len(present):     # (a few repeated rows are fine)
        return False
    if is_numeric_dtype(s):
        whole = bool((present == present.round()).all())
        named = re.search(r"(^|[^a-z])(id|index|no|number|code)($|[^a-z])", str(name).lower()) is not None
        counting = present.min() in (0, 1) and present.nunique() == present.max() - present.min() + 1   # 1, 2, 3 ...
        return whole and (named or counting)
    return not is_datetime64_any_dtype(s) and len(present) >= 20


def data_report(df, target=None):
    """A readable health check of a table, with tips about what to do next.

        print(kp.data_report(df, "purchased"))

    Shows size, duplicates, missing values, column types, skew, outliers, constant and ID-like
    columns and (if you give the target) how balanced the classes are.
    """
    if target is not None and target not in df.columns:
        raise KeyError(f"Target column {target!r} not found. Available columns: {list(df.columns)}")
    n = len(df)
    rows, tips = {}, []
    for c in df.columns:
        s = df[c]
        number = is_numeric_dtype(s) and not is_bool_dtype(s)
        kind = ("number" if number else "yes/no" if is_bool_dtype(s)
                else "date" if is_datetime64_any_dtype(s) else "text")
        pct = float(s.isna().mean() * 100) if n else 0.0
        notes = []
        skew = float(s.skew()) if number and s.notna().sum() > 2 else np.nan
        outliers = _outlier_count(s) if number else 0
        if pct > 50:
            notes.append("mostly empty")
        if s.nunique(dropna=True) <= 1:
            notes.append("constant")
        elif _looks_like_id(s, c) and c != target:
            notes.append("looks like an ID")
        if number and abs(skew) > 1 and c != target:
            notes.append("skewed")
        if outliers and c != target:
            notes.append("outliers")
        rows[c] = {"type": kind, "missing_%": round(pct, 1), "unique": int(s.nunique()),
                   "skew": round(skew, 2) if skew == skew else np.nan, "outliers": outliers,
                   "notes": ", ".join(notes)}
    table = pd.DataFrame.from_dict(rows, orient="index")

    def names(flag):
        return [c for c in table.index if flag in table.loc[c, "notes"] and c != target]

    dupes = int(df.duplicated().sum())
    total_missing = int(df.isna().sum().sum())
    if dupes:
        tips.append(f"{dupes} repeated row(s): kp.drop_duplicates(df)")
    if names("mostly empty"):
        tips.append(f"mostly empty column(s) {names('mostly empty')}: kp.drop_missing_columns(df, 0.5)")
    if total_missing:
        tips.append("missing values: kp.fill_missing(df, 'median') - or 'knn', 'regression', 'mode', "
                    "group_by=... (kp.plot_missing_map(df) shows where they are)")
    if names("constant"):
        tips.append(f"constant column(s) {names('constant')} carry no information: drop them")
    if names("looks like an ID"):
        tips.append(f"ID-like column(s) {names('looks like an ID')}: drop them before modelling")
    if names("skewed"):
        tips.append(f"skewed column(s) {names('skewed')}: try scale='power' or scale='log'")
    if names("outliers"):
        tips.append(f"outliers in {names('outliers')}: Preprocessor(outliers='iqr') or scale='robust'")
    text_columns = [c for c in table.index if table.loc[c, "type"] == "text" and c != target]
    if text_columns:
        tips.append(f"text column(s) {text_columns} need numbers for most models: Preprocessor(encode='onehot')")

    head = [f"Rows: {n}   Columns: {df.shape[1]}   Repeated rows: {dupes}   "
            f"Missing cells: {total_missing} ({total_missing / max(n * df.shape[1], 1) * 100:.1f}%)"]
    if target is not None:
        balance = df[target].value_counts(dropna=False)
        ratio = balance.max() / balance.min() if len(balance) else 1.0
        shares = ", ".join(f"{k}: {v / n * 100:.0f}%" for k, v in balance.items())
        if is_numeric_dtype(df[target]) and df[target].nunique() > 10:
            head.append(f"Target '{target}': {df[target].nunique()} different values (regression-like), "
                        f"so no class balance to check")
        else:
            head.append(f"Target '{target}': {shares}   (biggest class is {ratio:.1f}x the smallest)")
            if ratio >= 3:
                tips.append(f"classes are imbalanced ({ratio:.1f}:1): prepare_data(..., balance='smote') "
                            f"or kp.class_weights(y_train)")
            elif ratio >= 1.5:
                tips.append(f"classes are slightly imbalanced ({ratio:.1f}:1): consider "
                            f"balance='smote' or kp.class_weights(y_train)")
    lines = ["DATA REPORT", "=" * 11] + head + ["", table.to_string(), ""]
    lines += ["Tips:"] + [f"  - {t}" for t in tips] if tips else ["No problems found."]
    return DataReport("\n".join(lines), table, tips)
