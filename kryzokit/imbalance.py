"""Imbalanced classes: look at them, then fix them by adding rows (over-sampling, SMOTE)
or removing rows (under-sampling) - all in one call.

    kp.class_balance(y)                         # how many rows per class
    X_res, y_res = kp.balance(X, y, "smote")    # make the classes equal

IMPORTANT: balance only the TRAINING data, never the test data
(kp.prepare_data(df, "target", balance="smote") does this for you).
"""
import warnings

import numpy as np
import pandas as pd

from ._utils import ParamsMixin

OVER = ("oversample", "smote", "borderline_smote", "adasyn")
UNDER = ("undersample", "tomek", "enn")
COMBINED = ("smote_tomek", "smote_enn")
METHODS = OVER + UNDER + COMBINED


# ------------------------------------------------------------------------- looking
def class_balance(y):
    """Rows and percent per class, biggest class first."""
    y = pd.Series(np.asarray(y) if not isinstance(y, pd.Series) else y)
    counts = y.value_counts(dropna=False)
    report = pd.DataFrame({"count": counts, "percent": (counts / max(len(y), 1) * 100).round(2)})
    report.index.name = y.name if y.name is not None else "class"
    return report


def imbalance_ratio(y):
    """Size of the biggest class divided by the smallest (1.0 = perfectly balanced)."""
    counts = class_balance(y)["count"]
    return float(counts.max() / counts.min()) if len(counts) else 1.0


def class_weights(y):
    """Weight per class, to pass to a model instead of changing the data:
    class_weight=kp.class_weights(y_train). Rare classes get bigger weights."""
    counts = class_balance(y)["count"]
    n, classes = counts.sum(), len(counts)
    return {(c.item() if hasattr(c, "item") else c): float(n / (classes * k)) for c, k in counts.items()}


# ---------------------------------------------------------------------- neighbours
def _nearest(Q, R, k, self_index=None, chunk=1000):
    """Indices (into R) of the k nearest rows of R for every row of Q.

    self_index[i] = position in R of the row Q[i] itself (so it is not its own neighbour)."""
    r2 = (R ** 2).sum(axis=1)
    out = np.empty((len(Q), k), dtype=int)
    for s in range(0, len(Q), chunk):
        q = Q[s:s + chunk]
        d = (q ** 2).sum(axis=1)[:, None] + r2[None, :] - 2 * q @ R.T
        if self_index is not None:
            d[np.arange(len(q)), self_index[s:s + chunk]] = np.inf
        idx = np.argpartition(d, k - 1, axis=1)[:, :k]
        order = np.argsort(np.take_along_axis(d, idx, 1), axis=1)
        out[s:s + chunk] = np.take_along_axis(idx, order, 1)
    return out


def _numbers(X, method):
    """X as a float matrix, with a friendly error if it is not ready for distance maths."""
    bad_text = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c])]
    if bad_text:
        raise ValueError(f"'{method}' measures distances, so it needs numbers only, but these columns are "
                         f"text: {bad_text}. Encode them first (kp.one_hot) or use prepare_data(..., balance=...).")
    M = X.to_numpy(float)
    if np.isnan(M).any():
        raise ValueError(f"'{method}' cannot handle missing values: fill them first (kp.fill_missing).")
    return M


# ------------------------------------------------------------------- how many rows
def _targets(counts, strategy, labels, over):
    """{class code: wanted number of rows} for the classes that must change."""
    sizes = dict(enumerate(counts))
    lo, hi = min(sizes.values()), max(sizes.values())
    if isinstance(strategy, dict):
        code_of = {label: i for i, label in enumerate(labels)}
        wanted = {}
        for label, n in strategy.items():
            if label not in code_of:
                raise ValueError(f"Class {label!r} not found. Classes are: {list(labels)}")
            code = code_of[label]
            if (over and n < sizes[code]) or (not over and n > sizes[code]):
                raise ValueError(f"Class {label!r} has {sizes[code]} rows, so you cannot "
                                 f"{'over' if over else 'under'}-sample it to {n}")
            wanted[code] = int(n)
        return {c: n for c, n in wanted.items() if n != sizes[c]}
    if strategy == "auto":
        goal = hi if over else lo
    elif isinstance(strategy, (int, float)) and not isinstance(strategy, bool) and 0 < strategy <= 1:
        goal = int(round(strategy * hi)) if over else int(lo / strategy)     # strategy = smallest / biggest
    else:
        raise ValueError("strategy must be 'auto', a number between 0 and 1 (smallest/biggest class "
                         "after balancing, e.g. 0.5), or a dict {class: number_of_rows}")
    return {c: goal for c, n in sizes.items() if (n < goal if over else n > goal)}


# ---------------------------------------------------------------- making new rows
def _synthetic(Mc, n_new, k, rng, bases=None, two_valued=None, M_all=None):
    """New rows between a row of the class and one of its k nearest class neighbours."""
    nc = len(Mc)
    if nc < 2:
        warnings.warn("A class has only 1 row, so its new rows are plain copies.")
        return np.repeat(Mc, n_new, axis=0)
    kk = min(k, nc - 1)
    near = _nearest(Mc, Mc, kk, self_index=np.arange(nc))
    base = rng.integers(0, nc, n_new) if bases is None else bases
    pick = near[base, rng.integers(0, kk, n_new)]
    new = Mc[base] + rng.random((n_new, 1)) * (Mc[pick] - Mc[base])
    # columns with only two different values (like one-hot) must stay one of those two values
    for j in (two_valued if two_valued is not None else []):
        low, high = M_all[:, j].min(), M_all[:, j].max()
        share_high = ((Mc[near[base], j] == high).sum(axis=1) + (Mc[base, j] == high)) / (kk + 1)
        new[:, j] = np.where(share_high > 0.5, high, np.where(share_high < 0.5, low, Mc[base, j]))
    return new


def _largest_remainder(weights, total):
    """Split `total` into whole numbers that follow `weights` (and add up exactly)."""
    raw = weights / weights.sum() * total
    whole = np.floor(raw).astype(int)
    leftover = total - whole.sum()
    whole[np.argsort(-(raw - whole))[:leftover]] += 1
    return whole


def _oversample_synthetic(method, M, codes, targets, k, rng):
    two_valued = [j for j in range(M.shape[1]) if len(np.unique(M[:, j])) <= 2]
    rows, labels = [], []
    for c, goal in targets.items():
        idx = np.flatnonzero(codes == c)
        n_new = goal - len(idx)
        Mc = M[idx]
        bases = None
        if method in ("borderline_smote", "adasyn") and len(idx) >= 2 and len(M) > 2:
            m = min(10, len(M) - 1)
            other = (codes[_nearest(Mc, M, m, self_index=idx)] != c).sum(axis=1)
            if method == "borderline_smote":
                danger = np.flatnonzero((other >= m / 2) & (other < m))   # near the border, but not noise
                if len(danger):
                    bases = rng.choice(danger, n_new)
            elif other.sum() > 0:
                bases = np.repeat(np.arange(len(idx)), _largest_remainder(other.astype(float), n_new))
        rows.append(_synthetic(Mc, n_new, k, rng, bases, two_valued, M))
        labels.append(np.full(n_new, c))
    return np.vstack(rows), np.concatenate(labels)


# ------------------------------------------------------------- cleaning (removing)
def _to_remove(method, M, codes, counts, which):
    """Positions of rows that tomek / enn want to delete."""
    n = len(M)
    if n < 3:
        return np.array([], dtype=int)
    smallest = int(np.argmin(counts))
    allowed = np.ones(n, bool) if which == "all" else codes != smallest
    if method == "tomek":
        nearest = _nearest(M, M, 1, self_index=np.arange(n))[:, 0]
        link = (nearest[nearest] == np.arange(n)) & (codes[nearest] != codes)
        return np.flatnonzero(link & allowed)
    k = min(3, n - 1)
    rows = np.flatnonzero(allowed)
    votes = codes[_nearest(M[rows], M, k, self_index=rows)]
    winner = np.argmax(np.stack([(votes == c).sum(axis=1) for c in range(len(counts))], axis=1), axis=1)
    return rows[winner != codes[rows]]


# ------------------------------------------------------------------------ main API
def balance(X, y, method="smote", strategy="auto", k=5, seed=42, shuffle=True):
    """Make the classes of the training data more equal. Returns X_resampled, y_resampled.

    method
      Add rows:      "oversample"  copy random rows of the small classes
                     "smote"       create NEW rows between neighbours of a small class
                     "borderline_smote"  SMOTE, but only around the hard cases at the class border
                     "adasyn"      SMOTE that creates more rows where the class is hardest to learn
      Remove rows:   "undersample" delete random rows of the big classes
                     "tomek"       delete big-class rows that sit right next to a small-class row
                     "enn"         delete rows whose neighbours mostly belong to another class
      Both:          "smote_tomek", "smote_enn"   (add with SMOTE, then clean up)
    strategy  "auto" -> all classes get as many rows as the biggest (adding) or smallest (removing);
              0.5    -> smallest class ends up with half the rows of the biggest;
              {"yes": 500, "no": 800} -> exact number of rows per class
    k         neighbours used by SMOTE and friends
    seed      same seed -> same result

    SMOTE & co. need numbers only (no text, no missing values) and work best on scaled data.
    X can be a DataFrame or an array; the result has the same kind. Never changes your inputs.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, not {method!r}")
    was_array = not isinstance(X, pd.DataFrame)
    Xdf = pd.DataFrame(np.asarray(X)) if was_array else X.reset_index(drop=True)
    y_name = y.name if isinstance(y, pd.Series) else None
    y_array = np.asarray(y)
    if len(Xdf) != len(y_array):
        raise ValueError(f"X has {len(Xdf)} rows but y has {len(y_array)} values")
    if pd.isna(y_array).any():
        raise ValueError("y has missing values: drop those rows first")
    codes, labels = pd.factorize(y_array)
    labels = np.asarray(labels)
    if len(labels) < 2:
        raise ValueError("y has only one class, so there is nothing to balance")
    rng = np.random.default_rng(seed)

    X_out, y_out = _run(Xdf, y_array, codes, labels, method, strategy, int(k), rng)
    if shuffle:
        order = rng.permutation(len(X_out))
        X_out, y_out = X_out.iloc[order], y_out[order]
    X_out = X_out.reset_index(drop=True)
    X_out = X_out.to_numpy() if was_array else X_out
    return X_out, (pd.Series(y_out, name=y_name) if isinstance(y, pd.Series) else y_out)


def _run(Xdf, y_array, codes, labels, method, strategy, k, rng):
    counts = np.bincount(codes, minlength=len(labels))
    if method in COMBINED:
        first, clean = method.split("_")
        X1, y1 = _run(Xdf, y_array, codes, labels, first, strategy, k, rng)
        c1 = pd.Series(y1).map({label: i for i, label in enumerate(labels)}).to_numpy()
        return _remove(X1.reset_index(drop=True), y1, c1, len(labels), clean, "all")
    if method in UNDER and method != "undersample":
        return _remove(Xdf, y_array, codes, len(labels), method, "majority")

    if method == "undersample":
        keep = np.arange(len(codes))
        for c, goal in _targets(counts, strategy, labels, over=False).items():
            idx = np.flatnonzero(codes == c)
            keep = np.setdiff1d(keep, rng.choice(idx, len(idx) - goal, replace=False))
        return Xdf.iloc[keep], y_array[keep]

    targets = _targets(counts, strategy, labels, over=True)
    if method == "oversample":
        extra = [rng.choice(np.flatnonzero(codes == c), goal - counts[c], replace=True)
                 for c, goal in targets.items()]
        keep = np.concatenate([np.arange(len(codes))] + extra) if extra else np.arange(len(codes))
        return Xdf.iloc[keep], y_array[keep]

    # SMOTE family: needs numbers
    M = _numbers(Xdf, method)
    if not targets:
        return Xdf, y_array
    new_rows, new_codes = _oversample_synthetic(method, M, codes, targets, k, rng)
    synthetic = pd.DataFrame(new_rows, columns=Xdf.columns)
    for c in Xdf.columns:                      # keep yes/no and whole-number columns as they were
        if pd.api.types.is_bool_dtype(Xdf[c]):
            synthetic[c] = synthetic[c].round().astype(bool)
        elif pd.api.types.is_integer_dtype(Xdf[c]) and (synthetic[c] == synthetic[c].round()).all():
            synthetic[c] = synthetic[c].astype(Xdf[c].dtype)
    return pd.concat([Xdf, synthetic], ignore_index=True), np.concatenate([y_array, labels[new_codes]])


def _remove(Xdf, y_array, codes, n_classes, method, which):
    M = _numbers(Xdf, method)
    counts = np.bincount(codes, minlength=n_classes)
    drop = _to_remove(method, M, codes, counts, which)
    keep = np.setdiff1d(np.arange(len(codes)), drop)
    return Xdf.iloc[keep], y_array[keep]


class Balancer(ParamsMixin):
    """balance() as an object with the settings stored: for pipelines that can resample
    (imbalanced-learn's Pipeline calls fit_resample on the training folds only).

        Balancer("smote", k=3).fit_resample(X_train, y_train)
    """

    def __init__(self, method="smote", strategy="auto", k=5, seed=42, shuffle=True):
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, not {method!r}")
        self.method, self.strategy, self.k, self.seed, self.shuffle = method, strategy, k, seed, shuffle

    def __repr__(self):
        return f"Balancer(method={self.method!r}, strategy={self.strategy!r}, k={self.k!r})"

    def fit(self, X, y=None):
        return self

    def fit_resample(self, X, y):
        """Return the balanced X and y."""
        return balance(X, y, self.method, self.strategy, self.k, self.seed, self.shuffle)
