import pandas as pd
from src.cleaning import (clean_orders, write_audit_table, assert_clean,
                          split_data, flag_outliers, value_fences,
                          impute_train_test, count_missing)

raw = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])

# tasks 2 and 3: clean and check
log = []
clean = clean_orders(raw, log)
write_audit_table(log)
assert_clean(clean)
for row in log:
    print(row)

# task 4a: split first, so nothing below touches test data when learning
train, test = split_data(clean)
print("train rows:", len(train), "| test rows:", len(test))
print("cancel rate train:", round(train["cancelled"].mean(), 4),
      "| test:", round(test["cancelled"].mean(), 4))

# task 4b: outlier flags (fences learned on train only)
train, test = flag_outliers(train, test)
low, high = value_fences(train)
n_out_train = int(train["is_value_outlier"].sum())
n_out_test = int(test["is_value_outlier"].sum())
print("value fences:", round(low, 1), "to", round(high, 1))
print("outliers train:", n_out_train, "| test:", n_out_test)

# save split files with missing values still in place
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)

# task 4c: imputation (median and mode learned on train only)
train_i, test_i, medians, wmode = impute_train_test(train, test)
print("medians:", medians, "| weather mode:", wmode)
assert count_missing(train_i) == 0 and count_missing(test_i) == 0, "missing values remain"
train_i.to_csv("data/train_imputed.csv", index=False)
test_i.to_csv("data/test_imputed.csv", index=False)

# append task 4 results to the audit report
with open("reports/partA_data_audit.md", "a", encoding="utf-8") as f:
    f.write("\n## Task 4: split, outliers and imputation\n\n")
    f.write("| Item | Train | Test |\n|---|---|---|\n")
    f.write(f"| Rows | {len(train)} | {len(test)} |\n")
    f.write(f"| Outliers flagged | {n_out_train} | {n_out_test} |\n")
    f.write(f"| Missing cells after imputation | {count_missing(train_i)} | {count_missing(test_i)} |\n")
    f.write(f"\nOutlier fences (training set only): {low:.1f} to {high:.1f}\n")
    f.write(f"\nImputation values (training set only): {medians}, weather mode = {wmode}\n")

print("Saved train.csv, test.csv, train_imputed.csv, test_imputed.csv")