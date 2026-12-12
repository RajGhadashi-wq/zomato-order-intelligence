import os
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split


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
    lim1 = (f"Two components keep {cum2:.1%} of the variance, just short of the 95 percent target, so {n95} components "
            f"are needed to reach it; a two-dimensional picture therefore drops {1 - cum2:.1%} of the variation, which "
            f"could hide a difference between customers that lies only along the dropped directions (the largest "
            f"absolute correlation between two features is {max_off:.2f}).")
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
# ---------------- Task 3: anomaly detection, three methods ----------------

train_imp = pd.read_csv("data/train_imputed.csv")
orders = pd.concat([train_imp, pd.read_csv("data/test_imputed.csv")], ignore_index=True)   # training and test together
assert orders["order_id"].is_unique
truth_ids = pd.read_csv("data/anomaly_truth.csv")["order_id"]
truth_mask = orders["order_id"].isin(set(truth_ids)).to_numpy()
n_truth_file, n_truth_present = int(truth_ids.nunique()), int(truth_mask.sum())
print(f"orders: {len(orders)} | injected anomalies in anomaly_truth.csv: {n_truth_file} | still present after cleaning: {n_truth_present}")

IF_FEATURES = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
assert not orders[IF_FEATURES].isna().any().any()
v = orders["order_value_inr"].astype(float)

Z_NAME, IQR_NAME, IF_NAME = "(a) Z-score rule (|z| > 3)", "(b) IQR rule (1.5 x IQR)", "(c) Isolation forest (contamination 0.01)"

# (a) z-score rule on order_value_inr, using the mean and standard deviation of all orders
z = (v - v.mean()) / v.std(ddof=0)
flag_z = (z.abs() > 3).to_numpy()

# (b) interquartile-range rule on order_value_inr
q1, q3 = float(v.quantile(0.25)), float(v.quantile(0.75))
iqr = q3 - q1
lo_fence, hi_fence = q1 - 1.5 * iqr, q3 + 1.5 * iqr
flag_iqr = ((v < lo_fence) | (v > hi_fence)).to_numpy()


# (c) isolation forest on the five features
def iforest_flags(contamination):
    iso = IsolationForest(contamination=contamination, random_state=42)
    return iso.fit_predict(orders[IF_FEATURES]) == -1


def score(flag):
    flag = np.asarray(flag, dtype=bool)
    tp = int((flag & truth_mask).sum())
    fp = int((flag & ~truth_mask).sum())
    fn = int((~flag & truth_mask).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return dict(flagged=int(flag.sum()), tp=tp, fp=fp, fn=fn, precision=precision, recall=recall, f1=f1)


methods = {Z_NAME: score(flag_z), IQR_NAME: score(flag_iqr), IF_NAME: score(iforest_flags(0.01))}
for name, s in methods.items():
    print(f"{name}: flagged {s['flagged']} | TP {s['tp']} FP {s['fp']} FN {s['fn']} | "
          f"precision {s['precision']:.4f} recall {s['recall']:.4f} F1 {s['f1']:.4f}")
print(f"z-score cut: |z| > 3 means value above {v.mean() + 3 * v.std(ddof=0):.0f} INR | IQR fences: {lo_fence:.0f} to {hi_fence:.0f} INR")


def table_md(rows, label):
    return (f"| {label} | Orders flagged | True positives | Precision | Recall | F1 |\n|---|---|---|---|---|---|\n" + "\n".join(
        f"| {n} | {s['flagged']} | {s['tp']} | {s['precision']:.4f} | {s['recall']:.4f} | {s['f1']:.4f} |" for n, s in rows.items()))


only_iqr = int((flag_iqr & ~flag_z).sum())
report.append(f"""## Task 3: Anomaly detection, three methods

The three methods were run on the {len(orders)} cleaned orders (training and test together, imputed versions, so the
isolation forest sees no missing values). The labels come from `anomaly_truth.csv`, which lists the {n_truth_file} orders
into which an abnormal basket (25 to 39 items, INR 14,000 to 40,000) was injected; {n_truth_present} of them are still
present after cleaning, and recall is computed against those. The truth file is used only to score the methods.

- **(a) Z-score rule:** a basket is flagged when its absolute z-score on `order_value_inr` exceeds 3, using the mean and
  the standard deviation of all orders. In rupees, this is a value above {v.mean() + 3 * v.std(ddof=0):.0f}.
- **(b) IQR rule:** a basket is flagged outside Q1 - 1.5 IQR and Q3 + 1.5 IQR, that is outside
  {lo_fence:.0f} to {hi_fence:.0f} INR.
- **(c) Isolation forest:** `IsolationForest(contamination=0.01, random_state=42)` on `items`, `order_value_inr`,
  `distance_km`, `prep_time_min` and `rider_load`. The contamination sets how many orders are flagged: about 1 percent.

{table_md(methods, "Method")}

The IQR rule flags {only_iqr} orders that the z-score rule does not flag.
""")

# ---------------- Task 4: sensitivity and limits ----------------
contam = {}
for c in (0.005, 0.01, 0.02):
    contam[f"Isolation forest, contamination {c}"] = score(iforest_flags(c))
for name, s in contam.items():
    print(f"{name}: flagged {s['flagged']} | TP {s['tp']} FP {s['fp']} FN {s['fn']} | "
          f"precision {s['precision']:.4f} recall {s['recall']:.4f} F1 {s['f1']:.4f}")
assert contam["Isolation forest, contamination 0.01"]["flagged"] == methods[IF_NAME]["flagged"]

# evidence on when a z-score rule fails: skew, and masking of the mean and standard deviation
skew_part_a = float(train_imp["order_value_inr"].skew())                  # the Part A figure (training set)
std_all, std_normal = float(v.std(ddof=0)), float(v[~truth_mask].std(ddof=0))
cut_all = float(v.mean() + 3 * std_all)
cut_normal = float(v[~truth_mask].mean() + 3 * std_normal)
min_anom, max_normal = float(v[truth_mask].min()), float(v[~truth_mask].max())
z_fn = methods[Z_NAME]["fn"]
print(f"skewness of order_value_inr (Part A, training set): {skew_part_a:.3f}")
print(f"standard deviation with all orders {std_all:.0f} vs without the injected baskets {std_normal:.0f} INR "
      f"| 3-sigma cut {cut_all:.0f} vs {cut_normal:.0f} INR | smallest injected basket {min_anom:.0f} | largest normal basket {max_normal:.0f}")

# deployment choice: highest F1; if the z-score rule is within 0.01 of another method, take the other one
ranked = sorted(methods, key=lambda m: -methods[m]["f1"])
best = ranked[0]
tied = [m for m in ranked if methods[best]["f1"] - methods[m]["f1"] <= 0.01]
deploy = tied[1] if (best == Z_NAME and len(tied) > 1) else best
sd = methods[deploy]
print("deploy:", deploy)

if deploy != best:
    why = (f"{best} reaches the same F1 within 0.01, but it depends on the mean and standard deviation of a single "
           f"strongly skewed column, which the extreme baskets themselves distort, so the tied method is the safer choice")
elif deploy == Z_NAME:
    why = ("it has the highest F1 in the table, and it is the simplest rule to explain, although it carries the risks "
           "described below")
elif deploy == IQR_NAME:
    why = ("it has the highest F1 in the table, and its quartile-based fences are not distorted by the extreme baskets")
else:
    why = ("it has the highest F1 in the table, it looks at five features instead of one column, and its output does not "
           "depend on the mean and standard deviation of a skewed column")

mask_text = (f"all {n_truth_present} injected baskets (the smallest is INR {min_anom:.0f}) lie above even the inflated "
             f"cut of INR {cut_all:.0f}, so the z-score rule still catches them here (it misses {z_fn})"
             if min_anom > cut_all else
             f"the smallest injected basket (INR {min_anom:.0f}) lies below the inflated cut of INR {cut_all:.0f}, so the "
             f"z-score rule misses {z_fn} of them")

report.append(f"""## Task 4: Sensitivity and limits

**Contamination of the isolation forest.** The contamination is the share of orders that the forest is forced to flag,
so it directly sets the number of flagged orders ({n_truth_present} of {len(orders)} orders, about
{n_truth_present / len(orders):.1%}, are truly abnormal).

{table_md(contam, "Setting")}

A contamination below the true share caps the recall (too few orders are flagged), and one above it caps the precision
(too many flags), so the value must be set from knowledge of the real anomaly rate.

**Method to deploy: {deploy}.** In the table it reaches precision {sd['precision']:.4f}, recall {sd['recall']:.4f} and
F1 {sd['f1']:.4f} with {sd['flagged']} orders flagged; {why}. The rule used to choose: the highest F1 in the table of
task 3, and if the z-score rule wins by 0.01 or less, the other method within that margin.

**When a z-score rule fails on data of this kind.** (1) Strong skew: in a long right tail, ordinary large values get
large z-scores and are flagged as false alarms, and the rule says nothing about the other side. (2) Masking: extreme
values inflate the mean and the standard deviation that the rule itself uses, which pushes the cut upwards so that
moderate anomalies slip through.

**Are these conditions present here?** Yes, both. The skewness of `order_value_inr` is {skew_part_a:.3f} in the Part A
training set. The injected baskets raise the standard deviation from {std_normal:.0f} to {std_all:.0f} INR and move the
3-sigma cut from {cut_normal:.0f} to {cut_all:.0f} INR, while the largest normal basket is INR {max_normal:.0f}. Even
so, {mask_text}, because the injected baskets are extreme. A milder anomaly between INR {max_normal:.0f} and
INR {cut_all:.0f} would not be flagged by the z-score rule; the IQR rule flags {only_iqr} orders that it does not.
""")

# ---------------- Task 5: item-based collaborative filtering ----------------

inter = pd.read_csv("data/interactions.csv")
assert inter[["user_id", "restaurant_id", "rating"]].notna().all().all()
assert not inter.duplicated(["user_id", "restaurant_id"]).any()
n_users, n_items = int(inter["user_id"].nunique()), int(inter["restaurant_id"].nunique())
assert inter["restaurant_id"].min() == 1 and inter["restaurant_id"].max() == n_items
sparsity = 1 - len(inter) / (n_users * n_items)
per_user, per_item = len(inter) / n_users, len(inter) / n_items
print(f"ratings {len(inter)} | users {n_users} | restaurants {n_items} | sparsity {sparsity:.4f} "
      f"| ratings per user {per_user:.1f} | ratings per restaurant {per_item:.1f}")

user_ids = np.sort(inter["user_id"].unique())
u_index = {int(u): k for k, u in enumerate(user_ids)}


def to_matrix(df):
    R = np.zeros((len(user_ids), n_items))
    M = np.zeros((len(user_ids), n_items), dtype=bool)
    ui = df["user_id"].map(u_index).to_numpy()
    ii = df["restaurant_id"].to_numpy() - 1
    R[ui, ii] = df["rating"].to_numpy(dtype=float)
    M[ui, ii] = True
    return R, M


def fit_cf(df):
    """Similarities and user means learned from the given ratings only."""
    R, M = to_matrix(df)
    counts = M.sum(axis=1)
    user_mean = np.where(counts > 0, R.sum(axis=1) / np.maximum(counts, 1), np.nan)
    C = np.where(M, R - np.nan_to_num(user_mean)[:, None], 0.0)       # mean-centred; unrated entries count as 0
    norms = np.sqrt((C ** 2).sum(axis=0))
    denom = np.outer(norms, norms)
    S = np.divide(C.T @ C, denom, out=np.zeros((n_items, n_items)), where=denom > 0)   # item-item cosine
    np.fill_diagonal(S, 0.0)
    return dict(M=M, C=C, S=S, user_mean=user_mean, global_mean=float(df["rating"].mean()))


def predict(model, u_id, i_id, k=10):
    """Returns (predicted rating, rule used)."""
    row = u_index.get(int(u_id))
    if row is None or not model["M"][row].any():
        return model["global_mean"], "global mean (user has no training rating)"
    sims = model["S"][int(i_id) - 1]
    cand = np.where(model["M"][row] & (sims > 0))[0]                # rated by u and positively similar to i
    if len(cand) == 0:
        return float(model["user_mean"][row]), "user mean (no neighbour with positive similarity)"
    order = np.lexsort((cand, -np.round(sims[cand], 10)))[:k]        # highest similarity first, ties: smaller restaurant_id
    nb = cand[order]
    s = sims[nb]
    return float(model["user_mean"][row] + (s * model["C"][row, nb]).sum() / np.abs(s).sum()), "neighbours"


# fit on the 80 percent training ratings and score the 20 percent held-out ratings
train_r, test_r = train_test_split(inter, test_size=0.2, random_state=42)
m80 = fit_cf(train_r)
y_true = test_r["rating"].to_numpy(dtype=float)
rmse_global = float(np.sqrt(np.mean((y_true - m80["global_mean"]) ** 2)))
out = [predict(m80, u, i) for u, i in zip(test_r["user_id"], test_r["restaurant_id"])]
rmse_item = float(np.sqrt(np.mean((y_true - np.array([p for p, _ in out])) ** 2)))
kinds = pd.Series([("neighbours" if k == "neighbours" else k.split(" (")[0]) for _, k in out]).value_counts()
print(f"training ratings {len(train_r)} | held-out ratings {len(test_r)} | global training mean {m80['global_mean']:.4f}")
print(f"test RMSE: global-mean predictor {rmse_global:.4f} | item-based predictor {rmse_item:.4f} "
      f"| lower: {'item-based' if rmse_item < rmse_global else 'global mean'}")
print("prediction rule used for the held-out ratings:", kinds.to_dict())

# refit on all ratings and list the top 5 unrated restaurants for users 1, 2 and 3
m_all = fit_cf(inter)
top5 = {}
for u in (1, 2, 3):
    row = u_index[u]
    unrated = [i for i in range(1, n_items + 1) if not m_all["M"][row, i - 1]]
    scored = sorted(((round(predict(m_all, u, i)[0], 6), i) for i in unrated), key=lambda t: (-t[0], t[1]))[:5]
    top5[u] = scored
    n_rated = int(m_all["M"][row].sum())
    print(f"user {u} ({n_rated} ratings, mean {m_all['user_mean'][row]:.4f}): top 5 restaurants "
          f"{[i for _, i in scored]} | predicted ratings {[p for p, _ in scored]}")
    assert all(m_all["M"][row, i - 1] == False for _, i in scored)       # none of them is already rated

lists_md = ("| User | Ratings given | User mean | Rank 1 | Rank 2 | Rank 3 | Rank 4 | Rank 5 |\n|---|---|---|---|---|---|---|---|\n" + "\n".join(
    f"| {u} | {int(m_all['M'][u_index[u]].sum())} | {m_all['user_mean'][u_index[u]]:.4f} | " +
    " | ".join(f"restaurant {i} ({p:.4f})" for p, i in top5[u]) + " |" for u in (1, 2, 3)))

lower = "item-based" if rmse_item < rmse_global else "global-mean"
if rmse_item < rmse_global:
    reason = (f"With {sparsity:.1%} of the user-by-restaurant matrix empty, a typical user has only about {per_user:.1f} "
              f"ratings, far too few to compare users with each other reliably, but every restaurant has about "
              f"{per_item:.0f} ratings, so the similarity between two restaurants is estimated from many users. The item-based "
              f"predictor uses those similarities to adjust each user's own mean, which the global mean cannot do.")
else:
    reason = (f"With {sparsity:.1%} of the matrix empty, a typical user has only about {per_user:.1f} ratings, so for many "
              f"held-out ratings there is no useful neighbour and the predictor falls back to a user mean, which adds noise.")
rules_md = "\n".join(f"- {k}: {int(v)} held-out ratings" for k, v in kinds.items())

report.append(f"""## Task 5: Item-based collaborative filtering

**Sparsity.** `interactions.csv` has {len(inter)} ratings from {n_users} users on {n_items} restaurants. The matrix has
{n_users * n_items} cells, so its sparsity (share of empty cells) is 1 - {len(inter)} / {n_users * n_items} =
**{sparsity:.4f}**. A user has {per_user:.1f} ratings on average and a restaurant {per_item:.0f}.

**Method.**
1. 20 percent of the ratings were held out at random (seed 42): {len(train_r)} training ratings and {len(test_r)}
   held-out ratings. The similarities and the user means were fitted on the training ratings only, and that fit was
   used for both RMSE values.
2. Each user's training ratings were mean-centred with that user's training mean.
3. The similarity of two restaurants is the cosine similarity of their mean-centred columns, with an unrated entry
   counted as 0.
4. **Neighbour rule.** The prediction for user u and restaurant i takes the restaurants that u rated in training and
   that have a positive similarity to i, keeps the (at most) 10 with the highest similarity (ties broken by the
   smaller restaurant_id), and predicts u's mean plus the sum of similarity x u's centred rating divided by the sum of
   the absolute similarities. If u has no such neighbour, the prediction is u's mean; if u has no training rating at
   all, it is the global training mean ({m80['global_mean']:.4f}).

Rule used for the {len(test_r)} held-out ratings:

{rules_md}

**Test RMSE.**

| Predictor | RMSE |
|---|---|
| (i) Global mean of the training ratings | {rmse_global:.4f} |
| (ii) Item-based predictor | {rmse_item:.4f} |

The {lower} predictor is lower. {reason}

**Top 5 recommendations after refitting on all {len(inter)} ratings.** The held-out ratings now count as known, so
every restaurant a user has already rated is excluded from the list. Predictions are compared after rounding to 6
decimals, and ties are broken by the smaller restaurant_id; a user with few ratings gets many predictions equal to the
user's mean, so ties are expected and the tie-break rule decides the list.

{lists_md}
""")


# --- write report (keep this block at the bottom) ---
os.makedirs("reports", exist_ok=True)
with open("reports/partC_customer_intelligence.md", "w", encoding="utf-8") as f:
    f.write("\n".join(report))
print("Report updated.")