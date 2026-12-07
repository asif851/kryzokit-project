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

# 3. A health check, with tips on what to do next
print(kp.data_report(df, "purchased"), "\n")

# 4. One line: split + fill + scale + encode (+ balance the training rows)
X_train, X_test, y_train, y_test, prep = kp.prepare_data(
    df, "purchased", stratify=True, fill="knn", scale="robust", balance="smote")
print("X_train:", X_train.shape, " X_test:", X_test.shape)
print("Class balance in training data:\n", kp.class_balance(y_train), "\n")
print("Features:", prep.feature_names_, "\n")
print(X_train.head(3).round(2), "\n")

# 5. New data later? Same preparation, using what was learned from the training rows
new_customer = df.drop(columns="purchased").iloc[[0]]
print("New customer ready for the model:\n", prep.transform(new_customer).round(2), "\n")

# 6. Single steps, to explore
raw = kp.sample_data()
filled = kp.fill_missing(raw, "median", group_by="Gender")      # 15 strategies: "knn", "regression", ...
kp.plot_missing_map(raw)
kp.plot_before_after(raw, kp.scale(filled, "power"), "Annual Income ($)")
kp.plot_balance(y_train)
