import pandas as pd
from src.cleaning import merge_reference

train = pd.read_csv("data/train_imputed.csv")
m = merge_reference(train)
print("merged shape:", m.shape)

# (a) mean delivery time, order count, cancellation rate by city and weather
tab_a = (m.groupby(["city", "weather"])
           .agg(mean_delivery_min=("delivery_time_min", "mean"),
                orders=("order_id", "count"),
                cancel_rate=("cancelled", "mean"))
           .round(3).reset_index())

# (b) per-city percentage of orders with delivery time above 60 minutes
m["over_60"] = m["delivery_time_min"] > 60
tab_b = (m.groupby("city")["over_60"].mean().mul(100).round(2)
           .rename("pct_over_60").reset_index())

print(tab_a)
print(tab_b)


def md(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in r) + " |")
    return "\n".join(lines)


# append to the audit report (running twice does not duplicate the section)
path = "reports/partA_data_audit.md"
text = open(path, encoding="utf-8").read().split("\n## Task 5")[0]
text += "\n## Task 5: merged tables\n\n"
text += "### (a) By city and weather\n\n" + md(tab_a) + "\n\n"
text += "### (b) Share of orders above 60 minutes, by city\n\n" + md(tab_b) + "\n"
open(path, "w", encoding="utf-8").write(text)
print("Report updated.")