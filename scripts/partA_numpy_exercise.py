import numpy as np
import pandas as pd

train = pd.read_csv("data/train_imputed.csv")

# convert the three columns to NumPy arrays
delivery = train["delivery_time_min"].to_numpy(dtype=float)
city = train["city"].to_numpy()
weather = train["weather"].to_numpy()

cities = np.unique(city)        # sorted: Bengaluru, Delhi, Hyderabad, Mumbai, Pune
weathers = np.unique(weather)   # sorted: clear, heavy_rain, rain

# Boolean masks: one column per city and one column per weather type
city_mask = city[:, None] == cities[None, :]        # shape (n, 5)
weather_mask = weather[:, None] == weathers[None, :]  # shape (n, 3)

# (a) percentage of orders per city with delivery_time_min above 60
over60 = delivery > 60
pct_over60 = (over60[:, None] & city_mask).sum(axis=0) / city_mask.sum(axis=0) * 100

# (b) 5 x 3 matrix of mean delivery time by city and weather
sums = city_mask.T.astype(float) @ (weather_mask * delivery[:, None])   # (5, 3)
counts = city_mask.T.astype(float) @ weather_mask.astype(float)         # (5, 3)
mean_matrix = sums / counts

print("cities:", cities)
print("weathers:", weathers)
print("(a) pct over 60:", np.round(pct_over60, 2))
print("(b) mean matrix:\n", np.round(mean_matrix, 2))

# the same two results with pandas, not rounded
pd_pct = (train.assign(o=train["delivery_time_min"] > 60)
               .groupby("city")["o"].mean().mul(100))
pd_mat = train.pivot_table(index="city", columns="weather",
                           values="delivery_time_min", aggfunc="mean")

diff_a = float(np.abs(pct_over60 - pd_pct.to_numpy()).max())
diff_b = float(np.abs(mean_matrix - pd_mat.to_numpy()).max())
print("max abs difference (a):", diff_a)
print("max abs difference (b):", diff_b)
assert diff_a < 1e-6 and diff_b < 1e-6, "NumPy and pandas results disagree"
print("NumPy and pandas agree.")

# append to the audit report
def row(label, values):
    return "| " + label + " | " + " | ".join(f"{v:.2f}" for v in values) + " |"

path = "reports/partA_data_audit.md"
text = open(path, encoding="utf-8").read().split("\n## Task 6")[0]
text += "\n## Task 6: NumPy exercise\n\n### (a) Percent of orders above 60 minutes, by city\n\n"
text += "| city | pct_over_60 |\n|---|---|\n"
text += "\n".join(f"| {c} | {p:.2f} |" for c, p in zip(cities, pct_over60)) + "\n\n"
text += "### (b) Mean delivery time (min) by city and weather\n\n"
text += "| city | " + " | ".join(weathers) + " |\n|" + "---|" * (len(weathers) + 1) + "\n"
text += "\n".join(row(c, mean_matrix[i]) for i, c in enumerate(cities)) + "\n\n"
text += f"Maximum absolute difference from pandas: (a) {diff_a:.2e}, (b) {diff_b:.2e}\n"
open(path, "w", encoding="utf-8").write(text)
print("Report updated.")