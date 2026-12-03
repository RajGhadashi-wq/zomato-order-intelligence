import pandas as pd
from src.cleaning import count_missing, remove_duplicates,  standardise_strings, fix_types,  remove_impossible, clean_orders, write_audit_table
from src.cleaning import clean_orders, write_audit_table, assert_clean

df = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])
print("raw          rows:", len(df), "| missing:", count_missing(df))

df = remove_duplicates(df)
print("after step 1 rows:", len(df), "| missing:", count_missing(df))

df = standardise_strings(df)
print("after step 2 rows:", len(df), "| missing:", count_missing(df))
print(sorted(df["city"].unique()))

df = fix_types(df)
print("after step 3 rows:", len(df), "| missing:", count_missing(df))
print(df["order_value_inr"].dtype, df["order_ts"].dtype)
print(df["order_ts"].min(), "to", df["order_ts"].max())

df = remove_impossible(df)
print("after step 4 rows:", len(df), "| missing:", count_missing(df))


raw = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])

log = []
clean = clean_orders(raw, log)
write_audit_table(log)

for row in log:
    print(row)
print("clean rows:", len(clean))

assert_clean(clean)