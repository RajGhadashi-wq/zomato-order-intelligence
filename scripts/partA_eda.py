import numpy as np
import pandas as pd

train = pd.read_csv("data/train_imputed.csv")

# ---- (1) skewness before and after a log transform ----
skew_rows = []
for col in ["delivery_time_min", "order_value_inr"]:
    before = train[col].skew()
    after = np.log1p(train[col]).skew()
    skew_rows.append((col, round(before, 3), round(after, 3)))

# ---- (2) three features most correlated with delivery_time_min ----
# ids are labels and cancelled / refund_issued are outcomes, so they are not features
exclude = ["delivery_time_min", "order_id", "customer_id", "restaurant_id",
           "cancelled", "refund_issued"]
num = train.select_dtypes(include="number").drop(columns=exclude)
corr = num.corrwith(train["delivery_time_min"]).sort_values(key=abs, ascending=False)
top3 = corr.head(3)

# ---- (3) data-quality table, counted on the raw file without its duplicates ----
raw = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])
raw = raw.drop_duplicates()

five = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}
n_zero_items = int((raw["items"] == 0).sum())
n_neg_dist = int((raw["distance_km"] < 0).sum())
n_missing_cells = int(raw[["distance_km", "prep_time_min", "rider_load"]].isna().sum().sum()
                      + (raw["weather"] == "NA").sum())
n_dd_dates = int(raw["order_ts"].astype(str).str.match(r"^\d{2}/\d{2}/\d{4}").sum())
n_city_bad = int((~raw["city"].isin(five)).sum())
n_text_value = int(raw["order_value_inr"].astype(str).str.contains("INR").sum())

ts = pd.to_datetime(train["order_ts"])
n_outside = int(((ts < "2026-01-01") | (ts > "2026-04-30 23:59")).sum())
n_future = int((ts > pd.Timestamp.now()).sum())

dq = pd.DataFrame([
    ("Accuracy", "impossible values: items equal to 0 and negative distance_km",
     n_zero_items + n_neg_dist, "Cleaning step 4"),
    ("Completeness", "missing cells in distance_km, prep_time_min, rider_load and weather (including the text NA)",
     n_missing_cells, "Step 2 (NA to missing), then imputation in task 4"),
    ("Consistency", "two date formats, city case and spelling variants, order value stored as text",
     f"{n_dd_dates} dates, {n_city_bad} cities, {n_text_value} values", "Steps 2 and 3"),
    ("Timeliness", "timestamps outside 2026-01-01 to 2026-04-30 or in the future",
     n_outside + n_future, "None needed"),
], columns=["Dimension", "Concrete defect", "Rows affected", "Fixed by"])

print(pd.DataFrame(skew_rows, columns=["feature", "skew_before", "skew_after_log"]))
print(top3)
print(dq.to_string(index=False))


def md(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in r) + " |")
    return "\n".join(lines)


path = "reports/partA_data_audit.md"
text = open(path, encoding="utf-8").read().split("\n## Task 7")[0]
text += "\n## Task 7: Exploratory analysis (training set)\n\n"
text += "### Skewness before and after log1p\n\n"
text += md(pd.DataFrame(skew_rows, columns=["feature", "skew_before", "skew_after_log"])) + "\n\n"
text += "### Three features most correlated with delivery_time_min (Pearson)\n\n"
text += md(top3.round(3).rename("correlation").reset_index().rename(columns={"index": "feature"})) + "\n\n"
text += "### Data-quality table\n\n" + md(dq) + "\n"
open(path, "w", encoding="utf-8").write(text)
print("Report updated.")