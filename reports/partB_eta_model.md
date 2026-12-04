# Part B, Stage 1: delivery-time (ETA) regression model

## Task 1: Problem framing

- **Business question:** show customers a delivery time they can trust.
- **Target:** `delivery_time_min`, minutes from order to delivery.
- **Problem type:** supervised regression.
- **Success metric:** RMSE in minutes (it penalises large misses, which hurt trust most).
- **Baseline:** predict the training-set mean (53.917 min) for every order.
- **Baseline test RMSE:** 14.750 min (a reporting figure only, never used for any choice).
- **Success criterion:** the final model must reduce test RMSE by at least 30 percent relative to the
  baseline, that is to 10.325 min or lower.
- **Data:** `data/train.csv` (9568 rows) and `data/test.csv` (2392 rows) from Part A.
  Missing values are imputed inside the pipelines, so imputation is learned on training data only.

## Task 2: Features, pipeline and leakage register

`build_features(df, freq_counts)` in `src/features.py` is the first step of the saved pipeline. It
(a) joins `restaurants.csv` on `restaurant_id`, (b) extracts `hour` from `order_ts` and a peak-hour flag
(19 to 21 inclusive), (c) encodes the hour cyclically with sine and cosine, (d) frequency-encodes
`restaurant_id` using `freq_counts`, and (e) adds an interaction feature (`dist_x_rain`, distance times a
rain indicator) and a binned feature (`dist_bin`: 0-2, 2-5, 5-10, 10+ km).

`freq_counts` is a dictionary {restaurant_id: number of training orders} computed once from the training
set. The counts live inside the fitted step, so training and serving use the same numbers, and a
restaurant that was not in the training set gets 0.

A column transformer follows this step inside one scikit-learn pipeline: median imputation and scaling for
the numeric features, most-frequent imputation and one-hot encoding for the categorical features (unknown
categories ignored). Everything is fitted on training data only. The linear-family models use
`OneHotEncoder(drop="first")`; tree models keep the full one-hot encoding.

**Design matrix check (linear family):** the matrix has 31 columns, and the rank of the matrix
with an intercept column added is 32, which equals 31 + 1, so it has full column rank. The
tree-model matrix has 36 columns.

### Leakage register

| Column | Decision | Reason |
|---|---|---|
| order_id | excluded | identifier with no signal; a model could memorise it |
| customer_id | excluded | identifier; customer-level behaviour is not part of the ETA model |
| restaurant_id | replaced | not used raw; replaced by the training-set order count (`restaurant_freq`) and the merged restaurant attributes |
| order_ts | replaced | replaced by `hour`, its sine and cosine, and the peak-hour flag (19 to 21) |
| city | kept | known when the order is placed |
| items | kept | known when the order is placed |
| order_value_inr | kept | known at checkout |
| distance_km | kept | known when the order is placed |
| prep_time_min | kept | the estimate is shown after the restaurant accepts the order, when its preparation time is known |
| rider_load | kept | the estimate is shown after a rider is assigned, when the rider's current load is known |
| weather | kept | known when the order is placed |
| payment_mode | kept | chosen at checkout |
| promo_used | kept | known at checkout |
| delivery_time_min | target | the quantity being predicted |
| cancelled | excluded | an outcome, known only after the order ends; using it would be leakage |
| refund_issued | excluded | recorded after the outcome, and almost fully determined by `cancelled`; leakage |
| is_value_outlier | excluded | analysis flag created in Part A from order value, not an order-time input |

`prep_time_min` and `rider_load` are kept because the ETA is shown after the restaurant accepts the order
and a rider is assigned, so both values exist at that moment. The serving feature list in Part E follows
this register.

## Task 3: Linear regression and k-nearest neighbours

Both models are the full pipeline of task 2 (feature builder, imputation, scaling, one-hot encoding) plus the
regressor, evaluated with 5-fold cross-validation on the training set (shuffled, seed 42). The test set is
not used. The restaurant frequency counts are computed once on the whole training set, which the brief
accepts; they use no target values.

**Linear regression:** mean CV RMSE 4.7929 min (std 0.1463).

**k-nearest neighbours** (scaled features, odd k from 3 to 31):

| k | mean CV RMSE | std across folds |
|---|---|---|
| 3 | 7.7940 | 0.2339 |
| 5 | 7.3758 | 0.2303 |
| 7 | 7.1974 | 0.2474 |
| 9 | 7.0995 | 0.2328 |
| 11 | 7.0790 | 0.2272 |
| 13 | 7.0646 | 0.2009 |
| 15 | 7.0514 | 0.1970 |
| 17 | 7.0721 | 0.1994 |
| 19 | 7.0750 | 0.2125 |
| 21 | 7.0882 | 0.2088 |
| 23 | 7.1092 | 0.2224 |
| 25 | 7.1229 | 0.2255 |
| 27 | 7.1408 | 0.2293 |
| 29 | 7.1624 | 0.2301 |
| 31 | 7.1860 | 0.2295 |

Chosen k = 15, the value with the lowest mean cross-validated RMSE (7.0514 min).

**Three largest linear coefficients (by absolute value).** Numeric features are standardised, so their
coefficients are minutes per one standard deviation. A one-hot dummy coefficient is a difference from the
baseline category (baseline categories: {'weather': 'clear', 'payment_mode': 'card', 'city': 'Bengaluru', 'cuisine': 'Biryani', 'dist_bin': '0-2'}), not an absolute effect.

- `cat__weather_heavy_rain` = +14.076: orders with weather = heavy_rain are estimated 14.08 minutes longer than the baseline category (weather = clear), other features held fixed.
- `num__distance_km` = +11.474: numeric features are scaled, so one standard deviation more of `distance_km` changes the estimate by 11.47 minutes (longer), other features held fixed.
- `cat__weather_rain` = +6.014: orders with weather = rain are estimated 6.01 minutes longer than the baseline category (weather = clear), other features held fixed.

## Task 4: Regularisation

Penalty strengths were chosen by 5-fold cross-validation (the same folds as task 3) on the training set,
from a logarithmic grid: Ridge alpha 1e-3 to 1e3 (13 values), Lasso alpha 1e-4 to 1e1 (11 values), and
ElasticNet alpha 1e-4 to 1e1 (11 values) with l1_ratio 0.2, 0.5 and 0.8. The test set is not used.

| Model | Chosen strength | Mean CV RMSE | Std across folds |
|---|---|---|---|
| Ridge | {'alpha': 1.0} | 4.7929 | 0.1465 |
| Lasso | {'alpha': 0.01} | 4.7917 | 0.1476 |
| ElasticNet | {'alpha': 0.001, 'l1_ratio': 0.8} | 4.7925 | 0.1467 |

**Coefficients that Lasso sets exactly to zero:** 7 of 31. Ridge sets 0.

- `num__items`
- `num__price_tier`
- `num__hour_sin`
- `cat__payment_mode_cod`
- `cat__payment_mode_wallet`
- `cat__city_Mumbai`
- `cat__cuisine_Pizza`

A zeroed numeric feature is not used by the model. A zeroed dummy means that category is no different from
its baseline category.

**Why Lasso can reach exactly zero and Ridge cannot.** Lasso adds the sum of the absolute coefficient values
to the loss. That penalty has a sharp corner at zero, so the best solution can sit exactly on zero when a
feature adds little beyond the others. Ridge adds the sum of squared coefficients. Its pull gets weaker as a
coefficient gets smaller, so the coefficients shrink towards zero without ever reaching it.

## Task 5: Tree ensembles

The ETA validation split is the one fixed 80/20 random split of the training set (seed 42) defined in task 3
and reused by every run. The tree models use the full one-hot encoding. The test set is not used.

| Model | Setting | Result |
|---|---|---|
| Random forest | 200 trees, min_samples_leaf 5, out-of-bag scoring on the 80 percent part | OOB R-squared 0.8678; validation R-squared 0.8647; validation RMSE 5.2631 |
| XGBoost | learning rate 0.05, depth 4, early stopping (patience 30) on the validation split | best iteration 232; validation R-squared 0.8823; validation RMSE 4.9083 |

Cross-validated RMSE (5 folds, training set): random forest 5.2996 (std 0.1381), XGBoost
4.9283 (std 0.1487). Early stopping is used only for the single validation-split fit;
the cross-validated XGBoost uses a fixed 233 trees (best iteration + 1), because XGBoost raises an
error when early stopping runs inside cross-validation, where the folds carry no validation set.

**Top five random-forest features by impurity-based importance**

| Feature | Importance |
|---|---|
| num__distance_km | 0.6571 |
| num__prep_time_min | 0.1493 |
| num__dist_x_rain | 0.0586 |
| num__rider_load | 0.0271 |
| num__is_peak | 0.0228 |

**Top five random-forest features by permutation importance (validation split, 5 repeats)**

| Feature | Importance |
|---|---|
| num__distance_km | 1.0359 |
| num__prep_time_min | 0.2261 |
| num__dist_x_rain | 0.0915 |
| num__rider_load | 0.0410 |
| num__is_peak | 0.0399 |

The two rankings can disagree because impurity importance is computed on the training data from how much each
feature reduces split impurity, so it favours continuous features and splits credit among correlated ones,
while permutation importance measures how much held-out accuracy actually falls when a feature is shuffled.
