"""kryzokit - data preprocessing made easy.

    import kryzokit as kp

    df = kp.quick_clean(df)                                  # one-call clean-up
    X_train, X_test, y_train, y_test, prep = kp.prepare_data(df, "target", balance="smote")
"""
from .cleaning import (clean_column_names, clip_outliers, drop_duplicates, drop_missing_columns,
                       drop_missing_rows, fill_missing, remove_outliers, strip_text)
from .datasets import sample_data
from .encoding import label_encode, one_hot
from .imbalance import Balancer, balance, class_balance, class_weights, imbalance_ratio
from .impute import Imputer
from .pipeline import Preprocessor, prepare_data, quick_clean
from .plot import (histogram, plot_balance, plot_before_after, plot_boxplots, plot_correlation,
                   plot_missing, plot_missing_map)
from .report import data_report, missing_report, overview
from .scale import Scaler, scale
from .split import train_test_split
from .transform import normalize, standardize

__version__ = "0.2.0"
__all__ = [
    "clean_column_names", "strip_text", "drop_duplicates", "fill_missing", "drop_missing_columns",
    "drop_missing_rows", "clip_outliers", "remove_outliers", "normalize", "standardize",
    "label_encode", "one_hot", "train_test_split", "missing_report", "overview",
    "histogram", "plot_missing", "quick_clean", "Preprocessor", "prepare_data", "sample_data",
    "Imputer", "Scaler", "Balancer", "scale", "balance", "class_balance", "class_weights", "imbalance_ratio",
    "data_report", "plot_missing_map", "plot_balance", "plot_before_after", "plot_boxplots",
    "plot_correlation",
]
