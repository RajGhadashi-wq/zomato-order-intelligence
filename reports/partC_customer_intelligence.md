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
