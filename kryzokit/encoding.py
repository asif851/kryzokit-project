"""Turning text categories into numbers."""
import pandas as pd

from ._utils import category_columns, pick_columns


def label_encode(df, columns=None, return_mapping=False):
    """Replace each category by a whole number: 'Dhaka'->0, 'Khulna'->1 ... (alphabetical).

    Missing values stay missing. With return_mapping=True you also get the
    dictionaries that show which number belongs to which category.
    """
    df = df.copy()
    mappings = {}
    for c in pick_columns(df, columns, category_columns(df)):
        values = df[c].astype(object)
        categories = sorted(values.dropna().unique(), key=str)
        mapping = {value: number for number, value in enumerate(categories)}
        df[c] = values.map(mapping)
        mappings[c] = mapping
    return (df, mappings) if return_mapping else df


def one_hot(df, columns=None, drop_first=False):
    """One new 0/1 column per category: city -> city_Dhaka, city_Khulna ..."""
    cols = pick_columns(df, columns, category_columns(df))
    if not cols:
        return df.copy()
    return pd.get_dummies(df, columns=cols, drop_first=drop_first, dtype=int)
