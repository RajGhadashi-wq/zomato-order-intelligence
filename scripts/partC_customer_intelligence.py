import os

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

FEATURES = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
cust = pd.read_csv("data/customers.csv")
print("customers:", len(cust), "| missing values in the four columns:", int(cust[FEATURES].isna().sum().sum()))
report = []

# ---------------- Task 1: segmentation with K-Means ----------------
X = StandardScaler().fit_transform(cust[FEATURES])      # mean 0 and standard deviation 1 per column
assert np.allclose(X.mean(axis=0), 0, atol=1e-9) and np.allclose(X.std(axis=0), 1, atol=1e-9)

D = squareform(pdist(X))                                  # distance between every pair of customers


def dunn_index(labels):
    """Dunn index from the definition: the smallest distance between points of DIFFERENT clusters
    divided by the largest distance between two points of the SAME cluster."""
    same = labels[:, None] == labels[None, :]
    return float(D[~same].min() / D[same].max())


rows = []
for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    rows.append({"k": k, "wss": float(km.inertia_), "dunn": dunn_index(km.labels_)})
tab = pd.DataFrame(rows)
tab["wss_drop_pct"] = -tab["wss"].pct_change() * 100       # fall of the WSS from the previous K
print(tab.round(4).to_string(index=False))


def drop_text(v):
    return "-" if pd.isna(v) else f"{v:.1f}%"


tab_md = ("| K | Within-cluster sum of squares | Fall from previous K | Dunn index |\n|---|---|---|---|\n" + "\n".join(
    f"| {int(r.k)} | {r.wss:.1f} | {drop_text(r.wss_drop_pct)} | {r.dunn:.4f} |" for r in tab.itertuples()))

report.append(f"""# Part C: Customer segmentation, anomaly detection and restaurant recommendation

## Task 1: Segmentation with K-Means

The four behavioural columns of `customers.csv` (`monthly_orders`, `avg_order_value_inr`, `promo_share`,
`late_night_share`) were standardised to mean 0 and standard deviation 1 over all {len(cust)} customers, so that the
column with the largest scale (order value, in rupees) does not dominate the distances. K-Means was run with 10
initialisations (`n_init=10`) and seed 42 for K from 2 to 7.

- **Within-cluster sum of squares (WSS):** the sum of squared distances from every customer to its cluster centre.
  It always falls when K grows, so the elbow is the K after which the fall becomes small.
- **Dunn index**, computed from the definition: the smallest distance between two points of different clusters
  divided by the largest distance between two points of the same cluster. A higher value means clusters that are
  compact and well separated.

{tab_md}
""")

# --- write report (keep this block at the bottom) ---
os.makedirs("reports", exist_ok=True)
with open("reports/partC_customer_intelligence.md", "w", encoding="utf-8") as f:
    f.write("\n".join(report))
print("Report updated.")