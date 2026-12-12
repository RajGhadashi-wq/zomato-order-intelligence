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

**Limitation of PCA for these data.** Two components keep 93.9% of the variance, just short of the 95 percent target, so 3 components are needed to reach it; a two-dimensional picture therefore drops 6.1% of the variation, which could hide a difference between customers that lies only along the dropped directions (the largest absolute correlation between two features is 0.85). Each component is also a linear mixture of all four columns, so it is harder to explain to the business than the original features, and being linear, PCA cannot show curved or non-linear structure.

## Task 3: Anomaly detection, three methods

The three methods were run on the 11960 cleaned orders (training and test together, imputed versions, so the
isolation forest sees no missing values). The labels come from `anomaly_truth.csv`, which lists the 120 orders
into which an abnormal basket (25 to 39 items, INR 14,000 to 40,000) was injected; 120 of them are still
present after cleaning, and recall is computed against those. The truth file is used only to score the methods.

- **(a) Z-score rule:** a basket is flagged when its absolute z-score on `order_value_inr` exceeds 3, using the mean and
  the standard deviation of all orders. In rupees, this is a value above 9183.
- **(b) IQR rule:** a basket is flagged outside Q1 - 1.5 IQR and Q3 + 1.5 IQR, that is outside
  -584 to 2052 INR.
- **(c) Isolation forest:** `IsolationForest(contamination=0.01, random_state=42)` on `items`, `order_value_inr`,
  `distance_km`, `prep_time_min` and `rider_load`. The contamination sets how many orders are flagged: about 1 percent.

| Method | Orders flagged | True positives | Precision | Recall | F1 |
|---|---|---|---|---|---|
| (a) Z-score rule (|z| > 3) | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| (b) IQR rule (1.5 x IQR) | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| (c) Isolation forest (contamination 0.01) | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

The IQR rule flags 36 orders that the z-score rule does not flag.

## Task 4: Sensitivity and limits

**Contamination of the isolation forest.** The contamination is the share of orders that the forest is forced to flag,
so it directly sets the number of flagged orders (120 of 11960 orders, about
1.0%, are truly abnormal).

| Setting | Orders flagged | True positives | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Isolation forest, contamination 0.005 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| Isolation forest, contamination 0.01 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| Isolation forest, contamination 0.02 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

A contamination below the true share caps the recall (too few orders are flagged), and one above it caps the precision
(too many flags), so the value must be set from knowledge of the real anomaly rate.

**Method to deploy: (a) Z-score rule (|z| > 3).** In the table it reaches precision 1.0000, recall 1.0000 and
F1 1.0000 with 120 orders flagged; it has the highest F1 in the table, and it is the simplest rule to explain, although it carries the risks described below. The rule used to choose: the highest F1 in the table of
task 3, and if the z-score rule wins by 0.01 or less, the other method within that margin.

**When a z-score rule fails on data of this kind.** (1) Strong skew: in a long right tail, ordinary large values get
large z-scores and are flagged as false alarms, and the rule says nothing about the other side. (2) Masking: extreme
values inflate the mean and the standard deviation that the rule itself uses, which pushes the cut upwards so that
moderate anomalies slip through.

**Are these conditions present here?** Yes, both. The skewness of `order_value_inr` is 10.578 in the Part A
training set. The injected baskets raise the standard deviation from 432 to 2721 INR and move the
3-sigma cut from 2056 to 9183 INR, while the largest normal basket is INR 2738. Even
so, all 120 injected baskets (the smallest is INR 14264) lie above even the inflated cut of INR 9183, so the z-score rule still catches them here (it misses 0), because the injected baskets are extreme. A milder anomaly between INR 2738 and
INR 9183 would not be flagged by the z-score rule; the IQR rule flags 36 orders that it does not.

## Task 5: Item-based collaborative filtering

**Sparsity.** `interactions.csv` has 19694 ratings from 2996 users on 80 restaurants. The matrix has
239680 cells, so its sparsity (share of empty cells) is 1 - 19694 / 239680 =
**0.9178**. A user has 6.6 ratings on average and a restaurant 246.

**Method.**
1. 20 percent of the ratings were held out at random (seed 42): 15755 training ratings and 3939
   held-out ratings. The similarities and the user means were fitted on the training ratings only, and that fit was
   used for both RMSE values.
2. Each user's training ratings were mean-centred with that user's training mean.
3. The similarity of two restaurants is the cosine similarity of their mean-centred columns, with an unrated entry
   counted as 0.
4. **Neighbour rule.** The prediction for user u and restaurant i takes the restaurants that u rated in training and
   that have a positive similarity to i, keeps the (at most) 10 with the highest similarity (ties broken by the
   smaller restaurant_id), and predicts u's mean plus the sum of similarity x u's centred rating divided by the sum of
   the absolute similarities. If u has no such neighbour, the prediction is u's mean; if u has no training rating at
   all, it is the global training mean (2.9384).

Rule used for the 3939 held-out ratings:

- neighbours: 3356 held-out ratings
- user mean: 573 held-out ratings
- global mean: 10 held-out ratings

**Test RMSE.**

| Predictor | RMSE |
|---|---|
| (i) Global mean of the training ratings | 1.1751 |
| (ii) Item-based predictor | 1.0055 |

The item-based predictor is lower. With 91.8% of the user-by-restaurant matrix empty, a typical user has only about 6.6 ratings, far too few to compare users with each other reliably, but every restaurant has about 246 ratings, so the similarity between two restaurants is estimated from many users. The item-based predictor uses those similarities to adjust each user's own mean, which the global mean cannot do.

**Top 5 recommendations after refitting on all 19694 ratings.** The held-out ratings now count as known, so
every restaurant a user has already rated is excluded from the list. Predictions are compared after rounding to 6
decimals, and ties are broken by the smaller restaurant_id; a user with few ratings gets many predictions equal to the
user's mean, so ties are expected and the tie-break rule decides the list.

| User | Ratings given | User mean | Rank 1 | Rank 2 | Rank 3 | Rank 4 | Rank 5 |
|---|---|---|---|---|---|---|---|
| 1 | 7 | 2.1429 | restaurant 71 (2.4691) | restaurant 58 (2.3439) | restaurant 56 (2.2886) | restaurant 46 (2.2824) | restaurant 6 (2.2787) |
| 2 | 6 | 3.0000 | restaurant 42 (4.7815) | restaurant 68 (4.7236) | restaurant 10 (4.6988) | restaurant 8 (4.6801) | restaurant 59 (4.6446) |
| 3 | 3 | 2.6667 | restaurant 1 (4.0000) | restaurant 11 (4.0000) | restaurant 12 (4.0000) | restaurant 13 (4.0000) | restaurant 14 (4.0000) |
