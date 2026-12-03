import pandas as pd

df = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])

print("Shape:", df.shape)
print()
print(df.head())
print()
print(df.dtypes)