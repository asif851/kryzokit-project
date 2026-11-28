"""Quick reports about a table."""
import pandas as pd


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
