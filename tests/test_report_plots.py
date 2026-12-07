import numpy as np
import pandas as pd
import pytest

import kryzokit as kp


def test_data_report_finds_the_problems():
    df = kp.sample_data()
    df["constant"] = 1
    df["empty"] = np.where(np.arange(len(df)) % 200 < 20, 1.0, np.nan)
    report = kp.data_report(df.drop(columns="Purchased").assign(Purchased=(df["Satisfaction"] > 4.7).astype(int)),
                            "Purchased")
    text = str(report)
    assert "DATA REPORT" in text and "Repeated rows: 5" in text and "Target 'Purchased'" in text
    notes = report.table["notes"]
    assert "constant" in notes["constant"] and "mostly empty" in notes["empty"] and "looks like an ID" in notes["Customer ID"]
    assert "outliers" in notes["Annual Income ($)"]
    joined = " ".join(report.tips)
    for hint in ("drop_duplicates", "fill_missing", "drop_missing_columns", "imbalanced", "text column"):
        assert hint in joined
    assert repr(report) == text


def test_data_report_on_clean_data_and_errors():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"a": rng.normal(size=60), "b": rng.normal(size=60), "y": [0, 1] * 30})
    report = kp.data_report(df, "y")
    assert "No problems found." in str(report) and report.tips == []
    with pytest.raises(KeyError):
        kp.data_report(df, "nope")
    assert "regression-like" in str(kp.data_report(pd.DataFrame({"t": np.arange(50.0)}), "t"))


def test_new_charts_run_without_a_window():
    df = kp.sample_data()
    kp.plot_missing_map(df, show=False)
    kp.plot_balance(df["Purchased"], show=False)
    kp.plot_boxplots(df, show=False)
    kp.plot_correlation(df, show=False)
    kp.plot_before_after(df, kp.scale(df, "robust"), "Annual Income ($)", show=False)
    with pytest.raises(KeyError):
        kp.plot_before_after(df, df, "nope", show=False)
    with pytest.raises(ValueError):
        kp.plot_boxplots(df, columns="City", show=False)


def test_target_column_is_not_flagged_as_skewed_or_outlier():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=300), "y": (rng.random(300) < 0.05).astype(int)})
    report = kp.data_report(df, "y")
    assert report.table.loc["y", "notes"] == "" and "skewed" not in " ".join(report.tips)
