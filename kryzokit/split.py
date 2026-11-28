"""Splitting data into training and test parts."""
import numpy as np
import pandas as pd


def train_test_split(df, target, test_size=0.2, seed=42, stratify=False):
    """Split a table into X_train, X_test, y_train, y_test.

    target    name of the column you want to predict
    test_size fraction used for testing (0.2 = 20 %)
    seed      same seed -> same split every time
    stratify  True keeps the share of every class equal in both parts
    """
    if target not in df.columns:
        raise KeyError(f"Target column {target!r} not found. Available columns: {list(df.columns)}")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1, for example 0.2")
    n = len(df)
    if n < 2:
        raise ValueError("Need at least 2 rows to split the data")
    rng = np.random.default_rng(seed)

    if stratify:
        codes = pd.factorize(df[target])[0]
        test_positions = []
        for code in np.unique(codes):
            group = rng.permutation(np.flatnonzero(codes == code))
            k = int(round(len(group) * test_size))
            if len(group) > 1:
                k = min(max(k, 1), len(group) - 1)
            test_positions.extend(group[:k])
        test_positions = np.array(sorted(test_positions), dtype=int)
    else:
        k = min(max(int(round(n * test_size)), 1), n - 1)
        test_positions = np.sort(rng.permutation(n)[:k])

    is_test = np.zeros(n, dtype=bool)
    is_test[test_positions] = True
    X = df.drop(columns=target)
    y = df[target]
    return (
        X[~is_test].reset_index(drop=True),
        X[is_test].reset_index(drop=True),
        y[~is_test].reset_index(drop=True),
        y[is_test].reset_index(drop=True),
    )
