import pandas as pd
from src.cleaning import count_missing, remove_duplicates

df = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])
print("raw          rows:", len(df), "| missing:", count_missing(df))

df = remove_duplicates(df)
print("after step 1 rows:", len(df), "| missing:", count_missing(df))

