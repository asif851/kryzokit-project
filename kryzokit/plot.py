"""Quick charts."""
import matplotlib.pyplot as plt
import numpy as np

from ._utils import numeric_columns, pick_columns, require_numeric
from .imbalance import class_balance, imbalance_ratio
from .report import missing_report


def histogram(df, column, bins=10, show=True):
    """Bar chart of how often each range of values appears in one column."""
    pick_columns(df, column, [])
    ax = df[column].plot(kind="hist", bins=bins, edgecolor="black")
    ax.set_title(column)
    if show:
        plt.show()
    return ax


def plot_missing(df, show=True):
    """Bar chart of the percentage of missing values in each column."""
    ax = missing_report(df)["percent"].plot(kind="bar", edgecolor="black")
    ax.set_ylabel("% missing")
    ax.set_title("Missing values per column")
    plt.tight_layout()
    if show:
        plt.show()
    return ax


def plot_missing_map(df, show=True):
    """Picture of the table: every missing cell is a dark mark (shows patterns across columns)."""
    fig, ax = plt.subplots(figsize=(max(4, 0.6 * len(df.columns)), 5))
    ax.imshow(df.isna().to_numpy(), aspect="auto", cmap="Greys", interpolation="nearest")
    ax.set_xticks(range(len(df.columns)))
    ax.set_xticklabels(df.columns, rotation=90)
    ax.set_ylabel("rows")
    ax.set_title("Missing cells (dark = missing)")
    plt.tight_layout()
    if show:
        plt.show()
    return ax


def plot_balance(y, show=True):
    """Bar chart of how many rows each class has."""
    report = class_balance(y)
    ax = report["count"].plot(kind="bar", edgecolor="black", rot=0)
    for i, (count, percent) in enumerate(zip(report["count"], report["percent"])):
        ax.text(i, count, f"{count}\n{percent:.0f}%", ha="center", va="bottom")
    ax.set_ylabel("rows")
    ax.set_title(f"Class balance (biggest is {imbalance_ratio(y):.1f}x the smallest)")
    ax.margins(y=0.15)
    plt.tight_layout()
    if show:
        plt.show()
    return ax


def plot_before_after(before, after, column, bins=20, show=True):
    """Two histograms side by side: the same column before and after a step
    (fill_missing, scale, clip_outliers ...). Missing values are not drawn."""
    pick_columns(before, column, [])
    pick_columns(after, column, [])
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    for ax, data, name in zip(axes, (before, after), ("before", "after")):
        data[column].dropna().plot(kind="hist", bins=bins, edgecolor="black", ax=ax)
        ax.set_title(f"{column} - {name}")
    plt.tight_layout()
    if show:
        plt.show()
    return fig


def plot_boxplots(df, columns=None, show=True):
    """One box per numeric column: points beyond the whiskers are outliers.
    Values are standardized so columns with different units fit on one chart."""
    cols = pick_columns(df, columns, numeric_columns(df))
    require_numeric(df, cols, "plot_boxplots")
    data = []
    for c in cols:
        s = df[c].dropna()
        data.append(((s - s.mean()) / (s.std(ddof=0) or 1)).to_numpy())
    fig, ax = plt.subplots(figsize=(max(4, 0.9 * len(cols)), 4))
    ax.boxplot(data)
    ax.set_xticks(range(1, len(cols) + 1))
    ax.set_xticklabels(cols)
    ax.set_ylabel("standardized value")
    ax.set_title("Outliers per column")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    plt.tight_layout()
    if show:
        plt.show()
    return ax


def plot_correlation(df, show=True):
    """Heat map of how strongly the numeric columns move together (-1 ... 1)."""
    cols = numeric_columns(df)
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(max(4, 0.8 * len(cols)), max(3.5, 0.7 * len(cols))))
    image = ax.imshow(corr.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=90)
    ax.set_yticks(range(len(cols)))
    ax.set_yticklabels(cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            value = corr.iloc[i, j]
            if not np.isnan(value):
                ax.text(j, i, f"{value:.1f}", ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=ax)
    ax.set_title("Correlation")
    plt.tight_layout()
    if show:
        plt.show()
    return ax
