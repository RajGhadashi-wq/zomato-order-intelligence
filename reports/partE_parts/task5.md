## Task 5: Drift detection

**Method** (`mlops/drift.py`). The reference is `data/train.csv` (9568 rows). For each of the six numeric inputs in use
(`items`, `order_value_inr`, `distance_km`, `prep_time_min`, `rider_load`, `promo_used`) the code computes the two-sample
Kolmogorov-Smirnov test and the Population Stability Index (PSI): 10 bins whose edges are the reference quantiles, 1e-4 added
to the share of an empty bin, and PSI = the sum over bins of (actual share - expected share) x ln(actual share / expected
share). Features with few distinct values have coinciding quantile edges; the duplicates are dropped and the number of bins
actually used is reported (`promo_used` collapses to a single bin, so its PSI is 0 by construction). Missing numeric values
are ignored. For the categorical weather the PSI is computed over four categories (clear, rain, heavy_rain and missing; a
missing value is its own category). All six numeric inputs and the weather are inputs of both models, so none is marked "not
a model feature". Status: PSI below 0.1 is no drift, 0.1 to 0.2 is monitor, above 0.2 is significant drift.

**Data sets.** (a) `data/test.csv` (2392 rows). (b) A shifted copy of the test set: `distance_km` increased by 4, and
rows of every other weather value (clear, rain and missing) relabelled `heavy_rain` at random (seed 42) until `heavy_rain`
makes up exactly 25 percent of the rows (598 of 2392): 184 rows were already `heavy_rain`
(7.7%), so 414 were relabelled.

| Weather category | Training set (reference) | Test set | Shifted test set |
|---|---|---|---|
| clear | 6566 (68.6%) | 1670 (69.8%) | 1353 (56.6%) |
| rain | 2053 (21.5%) | 492 (20.6%) | 400 (16.7%) |
| heavy_rain | 756 (7.9%) | 184 (7.7%) | 598 (25.0%) |
| missing | 193 (2.0%) | 46 (1.9%) | 41 (1.7%) |

**(a) Test set against the training set**

| Feature | Bins used | KS statistic | KS p-value | PSI | Status |
|---|---|---|---|---|---|
| items | 6 | 0.0080 | 1 | 0.0007 | no drift |
| order_value_inr | 10 | 0.0133 | 0.886 | 0.0017 | no drift |
| distance_km | 10 | 0.0142 | 0.847 | 0.0031 | no drift |
| prep_time_min | 10 | 0.0144 | 0.832 | 0.0030 | no drift |
| rider_load | 5 | 0.0048 | 1 | 0.0009 | no drift |
| promo_used | 1 | 0.0080 | 1 | 0.0000 | no drift |
| weather (clear, rain, heavy_rain, missing) | 4 | - | - | 0.0007 | no drift |

**(b) Shifted test set against the training set**

| Feature | Bins used | KS statistic | KS p-value | PSI | Status |
|---|---|---|---|---|---|
| items | 6 | 0.0080 | 1 | 0.0007 | no drift |
| order_value_inr | 10 | 0.0133 | 0.886 | 0.0017 | no drift |
| distance_km | 10 | 0.6178 | 3.41e-321 | 4.8945 | significant drift |
| prep_time_min | 10 | 0.0144 | 0.832 | 0.0030 | no drift |
| rider_load | 5 | 0.0048 | 1 | 0.0009 | no drift |
| promo_used | 1 | 0.0080 | 1 | 0.0000 | no drift |
| weather (clear, rain, heavy_rain, missing) | 4 | - | - | 0.2326 | significant drift |

**Reading the tables.** (a) Features with significant drift (PSI above 0.2): none; features to monitor
(0.1 to 0.2): none. The test set is a random split of the same data, so no real drift is expected, and a
KS p-value below 0.05 for an occasional feature is what chance alone produces when six features are tested.
(b) Significant drift (PSI above 0.2): ['distance_km', 'weather']. `distance_km` reaches a PSI of 4.89 (KS statistic
0.62) because a shift of 4 km moves most of the distribution out of the reference bins. With thousands
of rows the KS test calls even tiny differences significant, so the PSI, which measures the size of the shift, is the better
basis for a retraining decision.

**Retraining rule.** Retrain when any model input shows significant drift (PSI above 0.2) in two consecutive weekly checks,
or when the precision-recall AUC on newly labelled orders falls below twice the positive rate; a PSI between 0.1 and 0.2
only triggers a closer look and more frequent checks. A retrained model replaces the current one only after it passes the
release gates of task 3.
