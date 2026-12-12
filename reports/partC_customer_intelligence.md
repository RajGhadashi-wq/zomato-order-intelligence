# Part C: Customer segmentation, anomaly detection and restaurant recommendation

## Task 1: Segmentation with K-Means

The four behavioural columns of `customers.csv` (`monthly_orders`, `avg_order_value_inr`, `promo_share`,
`late_night_share`) were standardised to mean 0 and standard deviation 1 over all 1800 customers, so that the
column with the largest scale (order value, in rupees) does not dominate the distances. K-Means was run with 10
initialisations (`n_init=10`) and seed 42 for K from 2 to 7.

- **Within-cluster sum of squares (WSS):** the sum of squared distances from every customer to its cluster centre.
  It always falls when K grows, so the elbow is the K after which the fall becomes small.
- **Dunn index**, computed from the definition: the smallest distance between two points of different clusters
  divided by the largest distance between two points of the same cluster. A higher value means clusters that are
  compact and well separated.

| K | Within-cluster sum of squares | Fall from previous K | Dunn index |
|---|---|---|---|
| 2 | 3587.0 | - | 0.1740 |
| 3 | 900.6 | 74.9% | 0.3342 |
| 4 | 811.8 | 9.9% | 0.0108 |
| 5 | 741.8 | 8.6% | 0.0138 |
| 6 | 702.1 | 5.3% | 0.0282 |
| 7 | 667.2 | 5.0% | 0.0282 |

**Choice of K.** Both columns of the table are used. The elbow criterion is the slowdown of the WSS: the fall
in WSS when going to K clusters divided by the fall when going on to K + 1 (a large value means the curve bends
sharply at K). The Dunn index measures how compact and well separated the clusters are. For K from 2 to 6 (K = 7
has no K + 1) the K values were ranked on each criterion, and the K with the smallest sum of ranks was chosen
(ties go to the smaller K).

| K | WSS | Fall into K | Fall out of K | Slowdown | Dunn index | Rank (elbow) | Rank (Dunn) | Rank sum |
|---|---|---|---|---|---|---|---|---|
| 2 | 3587.0 | 3613.0 | 2686.4 | 1.34 | 0.1740 | 3 | 2 | 5 |
| 3 | 900.6 | 2686.4 | 88.9 | 30.23 | 0.3342 | 1 | 1 | 2 |
| 4 | 811.8 | 88.9 | 70.0 | 1.27 | 0.0108 | 4 | 5 | 9 |
| 5 | 741.8 | 70.0 | 39.6 | 1.77 | 0.0138 | 2 | 4 | 6 |
| 6 | 702.1 | 39.6 | 34.9 | 1.13 | 0.0282 | 5 | 3 | 8 |

**Chosen K = 3.** The WSS falls by 2686.4 when going to 3 clusters but only by 88.9 when going
on to 4, a slowdown by a factor of 30.23; the Dunn index at K = 3 is 0.3342
(rank 1 of 5, the best value is 0.3342 at K = 3). Both criteria point to the same K.

## Task 2: Segment profiles and dimensionality reduction

K-Means with K = 3 (10 initialisations, seed 42) was fitted on the standardised features. The segments are numbered
from the largest to the smallest. The profile table gives the size and the mean of the **original, unscaled**
features of each segment, a business name and one concrete action.

| Segment | Business name | Customers (share) | Mean monthly orders | Mean order value (INR) | Mean promo share | Mean late-night share | Recommended action |
|---|---|---|---|---|---|---|---|
| 1 | Low-activity customers | 842 (46.8%) | 3.06 | 281 | 0.101 | 0.054 | Send a one-time free-delivery voucher for the next order to lift the order frequency of these below-average customers, and check whether their monthly orders rise afterwards. |
| 2 | Promo-driven frequent customers | 620 (34.4%) | 9.01 | 421 | 0.451 | 0.097 | Replace blanket promo codes with a loyalty reward (for example a free dessert after the fifth order of the month), so these promo-sensitive customers keep ordering while the discount cost per order falls. |
| 3 | Late-night big-basket customers | 338 (18.8%) | 5.08 | 647 | 0.150 | 0.402 | Guarantee rider capacity after 11 pm and promote a late-night menu and bundle from the kitchens that are open, because these customers order large baskets when supply is thin. |

The names and actions follow from how far each segment's centre lies from the overall mean, measured in standard
deviations of the whole customer base (a name uses the features that are more than 0.5 above the mean):

| Segment | monthly_orders | avg_order_value_inr | promo_share | late_night_share |
|---|---|---|---|---|
| 1 | -0.84 | -0.82 | -0.76 | -0.58 |
| 2 | +1.21 | +0.16 | +1.29 | -0.27 |
| 3 | -0.14 | +1.74 | -0.47 | +1.94 |

**PCA on the four standardised features**

| Component | Explained-variance ratio | Cumulative |
|---|---|---|
| PC1 | 0.5341 | 0.5341 |
| PC2 | 0.4046 | 0.9387 |
| PC3 | 0.0337 | 0.9724 |
| PC4 | 0.0276 | 1.0000 |
| Sum | 1.000000 | |

The explained-variance ratios sum to 1 (asserted to within 1e-6). **3** component(s) are needed to keep 95 percent
of the variance.

Coordinates of each cluster centroid in the plane of the first two principal components:

| Segment | PC1 | PC2 |
|---|---|---|
| 1 (Low-activity customers) | -1.511 | +0.040 |
| 2 (Promo-driven frequent customers) | +1.270 | -1.270 |
| 3 (Late-night big-basket customers) | +1.434 | +2.230 |

**Limitation of PCA for these data.** PCA compresses these data poorly: 3 of the 4 components are needed to keep 95 percent of the variance and a two-dimensional picture keeps only 93.9% of it (the largest absolute correlation between two features is 0.85). Each component is also a linear mixture of all four columns, so it is harder to explain to the business than the original features, and being linear, PCA cannot show curved or non-linear structure.
