# kryzokit

**Data preprocessing made easy.** Clean, scale, encode and split a pandas table in a few readable lines,
so you can spend your time on the model instead of on boilerplate. Made for students and beginners.

```python
import kryzokit as kp

X_train, X_test, y_train, y_test, prep = kp.prepare_data(df, "target")
```

That one line splits your data, fills missing values, scales the numbers and one-hot encodes the text,
learning everything from the **training rows only** (no data leakage).

## Install

```bash
pip install kryzokit          # after it is published on PyPI
pip install -e .               # from this folder, while developing
```

Needs Python 3.9+, pandas, numpy and matplotlib.

## Five-minute tour

```python
import kryzokit as kp

df = kp.sample_data()                  # a messy practice table
print(kp.overview(df))                 # type, missing, unique values, example - for every column
kp.plot_missing(df)                    # chart of missing values

# safe clean-up steps
df = kp.clean_column_names(df)         # ' Annual Income ($)' -> 'annual_income'
df = kp.strip_text(df)                 # 'Dhaka ' -> 'Dhaka'
df = kp.drop_duplicates(df)

# the whole ML preparation
X_train, X_test, y_train, y_test, prep = kp.prepare_data(df, "purchased", stratify=True)

# new data later? use the same preparation
X_new = prep.transform(new_rows)
```

## All functions

Every function returns a **new** table and never changes the one you give it.

| Group | Function | What it does |
|---|---|---|
| Look | `overview(df)` | One row per column: type, missing, unique values, example |
| | `missing_report(df)` | Missing count and percent per column, worst first |
| | `histogram(df, "col")`, `plot_missing(df)` | Quick charts (`show=False` to get the chart without opening a window) |
| Clean | `clean_column_names(df)` | Lowercase names with underscores |
| | `strip_text(df)` | Remove spaces around text |
| | `drop_duplicates(df)` | Remove repeated rows |
| Missing | `fill_missing(df, strategy="auto")` | `auto` (numbers: median, text: most common), `mean`, `median`, `mode`, `constant` |
| | `drop_missing_columns(df, threshold=0.5)` | Drop columns with too many empty cells |
| | `drop_missing_rows(df)` | Drop rows that have empty cells |
| Outliers | `clip_outliers(df, method="iqr")` | Pull extreme values back to the normal range (`iqr` or `zscore`) |
| | `remove_outliers(df, method="iqr")` | Drop rows with extreme values |
| Scale | `normalize(df)` | Min-max: values from 0 to 1 |
| | `standardize(df)` | Z-score: mean 0, standard deviation 1 |
| Encode | `label_encode(df)` | Category -> number (`return_mapping=True` shows which) |
| | `one_hot(df)` | One 0/1 column per category |
| Split | `train_test_split(df, "target")` | `X_train, X_test, y_train, y_test` (`stratify=True` keeps class shares) |
| One call | `quick_clean(df)` | Names + text + duplicates + missing values, all at once |
| | `Preprocessor(...)` | Learn on train data, apply to test/new data |
| | `prepare_data(df, "target")` | Split + `Preprocessor` in one line |
| Practice | `sample_data()` | A messy table with a 0/1 `Purchased` column |

## Preprocessor options

```python
prep = kp.Preprocessor(
    fill="auto",             # "auto", "mean", "median", "mode" or None
    scale="standard",        # None, "minmax" or "standard"
    encode="onehot",         # None, "onehot" or "label"
    outliers="iqr",          # None, "iqr" or "zscore"  (clips extreme numbers)
    drop_missing_above=0.5,  # drop columns with more than 50 % missing
)
X_train = prep.fit_transform(X_train)    # learn from the training rows
X_test = prep.transform(X_test)          # reuse exactly the same numbers
```

Give it the **features only** (no target column). Unknown categories in new data become all zeros
(`onehot`) or `-1` (`label`).

## Important rule: learn from the training data only

Filling, scaling and encoding use numbers calculated from the data (a median, a mean, a list of
categories). If you calculate them on the **whole** table before splitting, information from the test
rows leaks into training and your test score looks better than it really is.

* Safe before splitting (they do not look at other rows): `clean_column_names`, `strip_text`, `drop_duplicates`.
* Do **after** splitting, with `Preprocessor` / `prepare_data`: filling, outliers, scaling, encoding.
* `quick_clean` and the single functions (`fill_missing`, `normalize`, ...) are great for exploring and
  for small exercises, but they use the whole table.

Also drop ID columns (customer id, row number) before you prepare data. They are not useful for prediction.

## Develop and test

```bash
python -m venv venv
venv\Scripts\activate              # macOS / Linux: source venv/bin/activate
pip install -r requirements-dev.txt
pip install -e .
pytest
python examples/demo.py
```

## Publish

```bash
python -m build
twine upload --repository testpypi dist/*   # test first
twine upload dist/*
```

Check that the name `kryzokit` is free on pypi.org first; if it is taken change `name` in
`pyproject.toml` (the import name `kryzokit` can stay). Raise `version` for every new upload.

## License

MIT
# kryzokit-project
