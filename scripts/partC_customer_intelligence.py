import os
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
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
# ---------------- Task 2: choice of K, segment profiles and PCA ----------------

# --- choice of K, using both columns of the task 1 table ---
wss = {1: float((X ** 2).sum())}                       # K = 1 is the total sum of squares
wss.update({int(r.k): float(r.wss) for r in tab.itertuples()})
dunn = {int(r.k): float(r.dunn) for r in tab.itertuples()}
cand = list(range(2, 7))                                # K = 7 has no K + 1 to compare with
fall_in = {k: wss[k - 1] - wss[k] for k in cand}
fall_out = {k: wss[k] - wss[k + 1] for k in cand}
slowdown = {k: fall_in[k] / fall_out[k] for k in cand}
rank_elbow = {k: i for i, k in enumerate(sorted(cand, key=lambda k: -slowdown[k]), start=1)}
rank_dunn = {k: i for i, k in enumerate(sorted(cand, key=lambda k: -dunn[k]), start=1)}
K = min(cand, key=lambda k: (rank_elbow[k] + rank_dunn[k], k))
K_elbow = min(cand, key=lambda k: rank_elbow[k])
K_dunn = min(cand, key=lambda k: rank_dunn[k])

print("K | fall into K | fall out of K | slowdown | Dunn | rank elbow | rank Dunn")
for k in cand:
    print(f"{k} | {fall_in[k]:.1f} | {fall_out[k]:.1f} | {slowdown[k]:.2f} | {dunn[k]:.4f} | {rank_elbow[k]} | {rank_dunn[k]}")
print(f"chosen K = {K} (sharpest elbow: K = {K_elbow}; highest Dunn index: K = {K_dunn})")

agree_text = ("Both criteria point to the same K." if K_elbow == K_dunn == K else
              f"The two criteria do not point to the same K (the sharpest elbow is at K = {K_elbow}, the highest Dunn "
              f"index at K = {K_dunn}); the rule balances them.")
choice_md = ("| K | WSS | Fall into K | Fall out of K | Slowdown | Dunn index | Rank (elbow) | Rank (Dunn) | Rank sum |\n"
             "|---|---|---|---|---|---|---|---|---|\n" + "\n".join(
                 f"| {k} | {wss[k]:.1f} | {fall_in[k]:.1f} | {fall_out[k]:.1f} | {slowdown[k]:.2f} | {dunn[k]:.4f} | "
                 f"{rank_elbow[k]} | {rank_dunn[k]} | {rank_elbow[k] + rank_dunn[k]} |" for k in cand))

report.append(f"""**Choice of K.** Both columns of the table are used. The elbow criterion is the slowdown of the WSS: the fall
in WSS when going to K clusters divided by the fall when going on to K + 1 (a large value means the curve bends
sharply at K). The Dunn index measures how compact and well separated the clusters are. For K from 2 to 6 (K = 7
has no K + 1) the K values were ranked on each criterion, and the K with the smallest sum of ranks was chosen
(ties go to the smaller K).

{choice_md}

**Chosen K = {K}.** The WSS falls by {fall_in[K]:.1f} when going to {K} clusters but only by {fall_out[K]:.1f} when going
on to {K + 1}, a slowdown by a factor of {slowdown[K]:.2f}; the Dunn index at K = {K} is {dunn[K]:.4f}
(rank {rank_dunn[K]} of {len(cand)}, the best value is {dunn[K_dunn]:.4f} at K = {K_dunn}). {agree_text}
""")

# --- final segmentation and profiles ---
km = KMeans(n_clusters=K, n_init=10, random_state=42).fit(X)
sizes = pd.Series(km.labels_).value_counts()
order = list(sizes.index)                                       # old labels, from the largest segment to the smallest
remap = {old: new for new, old in enumerate(order, start=1)}
seg = pd.Series(km.labels_).map(remap).to_numpy()               # segment 1 is the largest
centres_std = km.cluster_centers_[order]                        # centres in standardised units, same order
Z = pd.DataFrame(centres_std, index=range(1, K + 1), columns=FEATURES)   # distance from the overall mean in std units

cust_seg = cust.assign(segment=seg)
profile = cust_seg.groupby("segment")[FEATURES].mean()          # unscaled means
counts = cust_seg["segment"].value_counts().sort_index()
assert counts.sum() == len(cust)

DESC = {"monthly_orders": "frequent", "avg_order_value_inr": "big-basket",
        "promo_share": "promo-driven", "late_night_share": "late-night"}
ACTION = {
    "none": "Send a one-time free-delivery voucher for the next order to lift the order frequency of these "
            "below-average customers, and check whether their monthly orders rise afterwards.",
    "promo_share": "Replace blanket promo codes with a loyalty reward (for example a free dessert after the fifth order of "
                   "the month), so these promo-sensitive customers keep ordering while the discount cost per order falls.",
    "late_night_share": "Guarantee rider capacity after 11 pm and promote a late-night menu and bundle from the kitchens "
                        "that are open, because these customers order large baskets when supply is thin.",
    "avg_order_value_inr": "Offer a premium tier with free delivery above a high basket value and recommend premium "
                           "restaurants, to protect and grow the spend of these big-basket customers.",
    "monthly_orders": "Launch a subscription (a flat monthly fee for free delivery) to lock in these frequent orderers "
                      "and cut the delivery fee they pay per order.",
}


def name_and_action(z):
    pos = z[z > 0.5].sort_values(ascending=False)               # features clearly above the overall mean
    if pos.empty:
        return "Low-activity customers", ACTION["none"]
    top = list(pos.index[:2])
    return (" ".join(DESC[f] for f in top) + " customers").capitalize(), ACTION[top[0]]


named = [name_and_action(Z.loc[i]) for i in range(1, K + 1)]
names = [n for n, _ in named]
if len(set(names)) < len(names):                                 # make equal names unique
    names = [f"{n} (segment {i})" for i, n in enumerate(names, start=1)]
actions = [a for _, a in named]

print("segment profiles (unscaled means):")
print(profile.assign(size=counts).round(3).to_string())
for i, n in enumerate(names, start=1):
    print(f"segment {i}: {n}")

prof_md = ("| Segment | Business name | Customers (share) | Mean monthly orders | Mean order value (INR) | Mean promo share | "
           "Mean late-night share | Recommended action |\n|---|---|---|---|---|---|---|---|\n" + "\n".join(
               f"| {i} | {names[i - 1]} | {counts[i]} ({counts[i] / len(cust):.1%}) | {profile.loc[i, 'monthly_orders']:.2f} | "
               f"{profile.loc[i, 'avg_order_value_inr']:.0f} | {profile.loc[i, 'promo_share']:.3f} | "
               f"{profile.loc[i, 'late_night_share']:.3f} | {actions[i - 1]} |" for i in range(1, K + 1)))
z_md = ("| Segment | monthly_orders | avg_order_value_inr | promo_share | late_night_share |\n|---|---|---|---|---|\n" + "\n".join(
    f"| {i} | " + " | ".join(f"{Z.loc[i, f]:+.2f}" for f in FEATURES) + " |" for i in range(1, K + 1)))

# --- PCA on the four standardised features ---
pca = PCA(n_components=4).fit(X)
evr = pca.explained_variance_ratio_
cum = np.cumsum(evr)
assert abs(evr.sum() - 1.0) < 1e-6, "explained-variance ratios do not sum to 1"
n95 = int(np.argmax(cum >= 0.95) + 1)
coords = pca.transform(centres_std)[:, :2]
corr = np.corrcoef(X.T)
max_off = float(np.abs(corr[~np.eye(4, dtype=bool)]).max())
print("PCA explained-variance ratios:", np.round(evr, 4).tolist(), "| sum", round(float(evr.sum()), 8))
print(f"components needed for 95 percent of the variance: {n95}")
print("centroid coordinates (PC1, PC2):")
for i in range(1, K + 1):
    print(f"  segment {i}: ({coords[i - 1, 0]:+.3f}, {coords[i - 1, 1]:+.3f})")

pca_md = ("| Component | Explained-variance ratio | Cumulative |\n|---|---|---|\n" + "\n".join(
    f"| PC{j + 1} | {evr[j]:.4f} | {cum[j]:.4f} |" for j in range(4)) + f"\n| Sum | {evr.sum():.6f} | |")
cen_md = ("| Segment | PC1 | PC2 |\n|---|---|---|\n" + "\n".join(
    f"| {i} ({names[i - 1]}) | {coords[i - 1, 0]:+.3f} | {coords[i - 1, 1]:+.3f} |" for i in range(1, K + 1)))

cum2 = float(cum[1])
if n95 >= 3:
    lim1 = (f"PCA compresses these data poorly: {n95} of the 4 components are needed to keep 95 percent of the variance "
            f"and a two-dimensional picture keeps only {cum2:.1%} of it (the largest absolute correlation between two "
            f"features is {max_off:.2f}).")
else:
    lim1 = (f"PCA summarises these data in {n95} components, but a two-dimensional picture keeps only {cum2:.1%} of the "
            f"variance, so the plane hides part of the structure.")
lim2 = ("Each component is also a linear mixture of all four columns, so it is harder to explain to the business than the "
        "original features, and being linear, PCA cannot show curved or non-linear structure.")

report.append(f"""## Task 2: Segment profiles and dimensionality reduction

K-Means with K = {K} (10 initialisations, seed 42) was fitted on the standardised features. The segments are numbered
from the largest to the smallest. The profile table gives the size and the mean of the **original, unscaled**
features of each segment, a business name and one concrete action.

{prof_md}

The names and actions follow from how far each segment's centre lies from the overall mean, measured in standard
deviations of the whole customer base (a name uses the features that are more than 0.5 above the mean):

{z_md}

**PCA on the four standardised features**

{pca_md}

The explained-variance ratios sum to 1 (asserted to within 1e-6). **{n95}** component(s) are needed to keep 95 percent
of the variance.

Coordinates of each cluster centroid in the plane of the first two principal components:

{cen_md}

**Limitation of PCA for these data.** {lim1} {lim2}
""")

# --- write report (keep this block at the bottom) ---
os.makedirs("reports", exist_ok=True)
with open("reports/partC_customer_intelligence.md", "w", encoding="utf-8") as f:
    f.write("\n".join(report))
print("Report updated.")