"""Run:  python examples/demo.py   (after pip install -e .)"""
import pandas as pd
import kryzokit as kp

pd.set_option("display.max_columns", None)   # show all columns when printing
pd.set_option("display.width", 150)

# 1. A messy practice table (ugly names, spaces, missing values, repeated rows)
df = kp.sample_data()
print("Rows, columns:", df.shape)
print(kp.overview(df), "\n")

# 2. Safe clean-up steps (these do not look at other rows, so no leakage)
df = kp.clean_column_names(df)
df = kp.strip_text(df)
df = kp.drop_duplicates(df)
df = df.drop(columns="customer_id")          # an ID is not useful for prediction
print("After cleaning:", df.shape, "\n")

# 3. One line: split + fill + scale + encode
X_train, X_test, y_train, y_test, prep = kp.prepare_data(df, "purchased", stratify=True)
print("X_train:", X_train.shape, " X_test:", X_test.shape)
print("Features:", prep.feature_names_, "\n")
print(X_train.head(3).round(2), "\n")

# 4. New data later? Same preparation, using what was learned from the training rows
new_customer = df.drop(columns="purchased").iloc[[0]]
print("New customer ready for the model:\n", prep.transform(new_customer).round(2))

# 5. A look at the missing values
kp.plot_missing(kp.sample_data())
