"""A small messy practice dataset."""
import numpy as np
import pandas as pd


def sample_data(n=200, seed=0):
    """Make a messy customer table for practice.

    It contains: ugly column names, spaces around text, missing values,
    a few extreme incomes and 5 repeated rows. The column 'Purchased' (0/1)
    is the thing you would try to predict.
    """
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 70, n).astype(float)
    income = rng.normal(50000, 15000, n).round(0)
    satisfaction = rng.integers(1, 6, n).astype(float)
    city = rng.choice(["Dhaka", "Chattogram", "Sylhet", "Khulna"], n).astype(object)
    gender = rng.choice(["Male", "Female"], n).astype(object)
    chance = 1 / (1 + np.exp(-((income - 50000) / 15000 + (satisfaction - 3) / 2)))
    purchased = (rng.random(n) < chance).astype(int)

    # make it messy
    city = np.where(rng.random(n) < 0.15, [str(c) + " " for c in city], city).astype(object)
    income[rng.choice(n, 3, replace=False)] *= 10  # extreme values
    age[rng.random(n) < 0.08] = np.nan
    income[rng.random(n) < 0.05] = np.nan
    satisfaction[rng.random(n) < 0.06] = np.nan
    city[rng.random(n) < 0.05] = None

    df = pd.DataFrame({
        "Customer ID": np.arange(1, n + 1),
        " Age ": age,
        "Annual Income ($)": income,
        "City": city,
        "Gender": gender,
        "Satisfaction": satisfaction,
        "Purchased": purchased,
    })
    return pd.concat([df, df.iloc[:5]], ignore_index=True)  # 5 repeated rows
