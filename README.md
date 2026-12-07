# kryzokit

**Data preprocessing made easy.** Look at, clean, fill, scale, encode, split and balance a pandas table in a
few readable lines, so you can spend your time on the model instead of on boilerplate.
Made for students and beginners. Only needs pandas, numpy and matplotlib (no scikit-learn).

```python
import kryzokit as kp

X_train, X_test, y_train, y_test, prep = kp.prepare_data(df, "target")
```

That one line splits your data, fills missing values, scales the numbers and one-hot encodes the text,
learning everything from the **training rows only** (no data leakage). Want more? Still one line:

```python
X_train, X_test, y_train, y_test, prep = kp.prepare_data(
    df, "target", stratify=True, fill="knn", scale="robust", balance="smote")
```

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
print(kp.data_report(df, "Purchased")) # health check + tips on what to do next
kp.plot_missing_map(df)                # where are the missing cells?

# safe clean-up steps
df = kp.clean_column_names(df)         # ' Annual Income ($)' -> 'annual_income'
df = kp.strip_text(df)                 # 'Dhaka ' -> 'Dhaka'
df = kp.drop_duplicates(df)

# the whole ML preparation (balance="smote" only touches the training rows)
X_train, X_test, y_train, y_test, prep = kp.prepare_data(df, "purchased", stratify=True,
                                                         fill="knn", scale="robust", balance="smote")

# new data later? use the same preparation
X_new = prep.transform(new_rows)
```

## All functions

Every function returns a **new** table and never changes the one you give it.

| Group | Function | What it does |
|---|---|---|
| Look | `data_report(df, "target")` | Health check: duplicates, missing, skew, outliers, ID columns, class balance + tips (`print` it) |
| | `overview(df)` | One row per column: type, missing, unique values, example |
| | `missing_report(df)` | Missing count and percent per column, worst first |
| Plot | `plot_missing(df)`, `plot_missing_map(df)` | Missing % per column / where the missing cells are |
| | `histogram(df, "col")`, `plot_boxplots(df)` | One column's distribution / outliers of all columns |
| | `plot_correlation(df)`, `plot_balance(y)` | Correlation heat map / rows per class |
| | `plot_before_after(before, after, "col")` | See what fill / scale / clip did to a column |
| | | All charts accept `show=False` to get the chart without opening a window |
| Clean | `clean_column_names(df)` | Lowercase names with underscores |
| | `strip_text(df)` | Remove spaces around text |
| | `drop_duplicates(df)` | Remove repeated rows |
| Missing | `fill_missing(df, strategy)` | 15 strategies, see below |
| | `Imputer(strategy)` | Same, but learns on train data and applies to test/new data |
| | `drop_missing_columns(df, threshold=0.5)` | Drop columns with too many empty cells |
| | `drop_missing_rows(df)` | Drop rows that have empty cells |
| Outliers | `clip_outliers(df, method="iqr")` | Pull extreme values back to the normal range (`iqr` or `zscore`) |
| | `remove_outliers(df, method="iqr")` | Drop rows with extreme values |
| Scale | `scale(df, method)` | 8 methods, see below |
| | `Scaler(method)` | Same, but learns on train data; has `inverse_transform` |
| | `normalize(df)`, `standardize(df)` | Short forms of `minmax` and `standard` |
| Encode | `label_encode(df)` | Category -> number (`return_mapping=True` shows which) |
| | `one_hot(df)` | One 0/1 column per category |
| Split | `train_test_split(df, "target")` | `X_train, X_test, y_train, y_test` (`stratify=True` keeps class shares) |
| Balance | `class_balance(y)`, `imbalance_ratio(y)` | Rows and percent per class / biggest divided by smallest |
| | `balance(X, y, method)` | Over-sampling, SMOTE, under-sampling and more, see below |
| | `Balancer(method)` | `balance()` as an object with `fit_resample` (for resampling pipelines) |
| | `class_weights(y)` | Weights for models that accept `class_weight=` (no data change) |
| One call | `quick_clean(df)` | Names + text + duplicates + missing values, all at once |
| | `Preprocessor(...)` | Learn on train data, apply to test/new data |
| | `prepare_data(df, "target")` | Split + `Preprocessor` (+ optional balancing) in one line |
| Practice | `sample_data()` | A messy table with a 0/1 `Purchased` column |

## Missing values: 15 strategies

```python
kp.fill_missing(df)                                  # numbers -> median, text -> most common
kp.fill_missing(df, "knn")                           # average of the 5 most similar rows
kp.fill_missing(df, "median", group_by="city")       # median PER CITY
kp.fill_missing(df, {"age": "mean", "city": "unknown", "income": "knn", "rest": "median"})
kp.fill_missing(df, "median", indicator=True)        # also adds age_was_missing = 0/1 columns
```

| Strategy | Fills with | Works on |
|---|---|---|
| `auto` | median for numbers, most common for text | all |
| `mean`, `median`, `trimmed_mean` | average / middle / average without the 10 % most extreme values | numbers |
| `mode` | most common value | all |
| `min`, `max`, `zero` | smallest value / biggest value / 0 | numbers |
| `constant` | the `value=` you give (in a dict: `("constant", 5)`) | all |
| `unknown` | the text `"Unknown"` | text |
| `random` | a random real value of that column (keeps the spread) | all |
| `knn` | average of the `k` most similar rows (`k=5`) | numbers |
| `regression` | predicted from the other numeric columns (like MICE) | numbers |
| `ffill`, `bfill` | previous / next row's value | all, uses row order |
| `interpolate` | straight line between neighbouring rows | numbers, uses row order |

Number-only strategies leave text columns alone; add `text="mode"` to fill those too.
`ffill`, `bfill` and `interpolate` depend on row order, so use them before splitting (time series),
not inside `Preprocessor`.

## Scaling: 8 methods

```python
kp.scale(df, "robust")                               # one method for all numeric columns
kp.scale(df, {"income": "log", "age": "minmax"})     # a method per column ("rest": ... for the others)
scaler = kp.Scaler("standard").fit(train)            # learn on train ...
test_scaled = scaler.transform(test)                 # ... apply to test
original = scaler.inverse_transform(test_scaled)     # ... and undo it
```

| Method | Result | Good for |
|---|---|---|
| `minmax` | 0 to 1 (`feature_range=(-1, 1)` for another range) | neural networks, images |
| `standard` | mean 0, standard deviation 1 | most models |
| `robust` | (value - median) / IQR | data with outliers |
| `maxabs` | divide by the biggest absolute value | sparse data, keeps signs |
| `log` | log(1 + value) | money, counts, right-skewed data |
| `power` | Yeo-Johnson: skewed data becomes bell-shaped | skewed data, negatives allowed |
| `quantile` | rank-based, evenly spread 0 to 1 | very odd distributions |
| `quantile_normal` | rank-based, bell-shaped | very odd distributions |

Missing values stay missing, so fill first or let `Preprocessor` do it in the right order.

## Imbalanced classes

```python
print(kp.class_balance(y_train))                         # rows and percent per class
X_res, y_res = kp.balance(X_train, y_train, "smote")     # make the classes equal
kp.plot_balance(y_res)
```

| Method | What it does |
|---|---|
| `oversample` | copies random rows of the small classes |
| `smote` | creates **new** rows between neighbours of a small class |
| `borderline_smote` | SMOTE, but only around the hard cases at the class border |
| `adasyn` | SMOTE that creates more rows where the class is hardest to learn |
| `undersample` | deletes random rows of the big classes |
| `tomek` | deletes big-class rows that sit right next to a small-class row |
| `enn` | deletes rows whose neighbours mostly belong to another class |
| `smote_tomek`, `smote_enn` | add with SMOTE, then clean up the border |

`strategy="auto"` equalizes all classes; `strategy=0.5` makes the smallest class half of the biggest;
`strategy={"yes": 500, "no": 800}` sets exact numbers. `seed=` makes it repeatable.

* SMOTE and friends measure distances, so they need numbers only (no text, no missing values) and
  work best on scaled data. `prepare_data(..., balance="smote")` takes care of the order for you.
* **Balance the training data only.** Never the test data: the test set must look like the real world.
* Don't want to change the data? `class_weights(y_train)` gives weights for models that accept `class_weight=`.

## Preprocessor options

```python
prep = kp.Preprocessor(
    fill="auto",             # any strategy from the table above (not ffill/bfill/interpolate), a dict, or None
    scale="standard",        # None, or any of the 8 scaling methods, or a dict {column: method}
    encode="onehot",         # None, "onehot" or "label"
    outliers="iqr",          # None, "iqr" or "zscore"  (clips extreme numbers)
    drop_missing_above=0.5,  # drop columns with more than 50 % missing
    fill_value=None,         # the value for fill="constant"
    fill_group_by=None,      # e.g. "city": fill with the statistic of each city
    knn_neighbors=5,         # for fill="knn"
    missing_indicator=False, # add <name>_was_missing columns
    scale_range=(0, 1),      # for scale="minmax"
)
X_train = prep.fit_transform(X_train)    # learn from the training rows
X_test = prep.transform(X_test)          # reuse exactly the same numbers
```

The steps always run in this order: clean names, drop empty columns, fill, clip outliers, scale, encode.
In dicts you can write column names the way they are in your file (`"Annual Income ($)"`): they are tidied
the same way as the columns.

Give it the **features only** (no target column). Unknown categories in new data become all zeros
(`onehot`) or `-1` (`label`).

## Use with scikit-learn

`Preprocessor`, `Imputer` and `Scaler` follow the scikit-learn rules (`fit(X, y=None)`, `transform`,
`get_params`, `set_params`, `get_feature_names_out`). scikit-learn is **not required**, but if it is installed
they work inside `Pipeline`, `cross_val_score` and `GridSearchCV`:

```python
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, GridSearchCV

pipe = Pipeline([("prep", kp.Preprocessor(fill="knn", scale="robust", encode="onehot")),
                 ("model", LogisticRegression(max_iter=500))])

cross_val_score(pipe, X, y, cv=5)            # the preprocessing is learned again inside every fold

GridSearchCV(pipe, {"prep__fill": ["median", "knn", "regression"],
                    "prep__scale": ["standard", "robust", "power"]}, cv=5).fit(X, y)   # tune it like a model
```

* Give the pipeline a **pandas DataFrame** (not a NumPy array): the tools need column names.
* Save a fitted preprocessor with `pickle` / `joblib` and load it in your app: `prep.transform(new_rows)`.
* Balancing changes the number of rows, which a normal scikit-learn `Pipeline` cannot do.
  Use `kp.prepare_data(..., balance="smote")`, or put `kp.Balancer("smote")` in an
  imbalanced-learn `Pipeline` (it has the `fit_resample` method that `Pipeline` expects).
  Or skip resampling and pass `class_weight=kp.class_weights(y_train)` to your model.

## Important rule: learn from the training data only

Filling, scaling and encoding use numbers calculated from the data (a median, a mean, a list of
categories). If you calculate them on the **whole** table before splitting, information from the test
rows leaks into training and your test score looks better than it really is.

* Safe before splitting (they do not look at other rows): `clean_column_names`, `strip_text`, `drop_duplicates`.
* Do **after** splitting, with `Preprocessor` / `prepare_data`: filling, outliers, scaling, encoding, balancing.
* `quick_clean` and the single functions (`fill_missing`, `scale`, `normalize`, ...) are great for exploring and
  for small exercises, but they use the whole table. Their train-safe versions are `Imputer` and `Scaler`.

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
