"""Quick charts."""
import matplotlib.pyplot as plt

from ._utils import pick_columns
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
