# Part B, Stage 2: cancellation-risk classifier

## Task 9: Framing and imbalance diagnostics

- **Event:** the order is cancelled before it is delivered. **Positive class:** `cancelled` = 1.
- **Why it matters:** predicting a cancellation at order time lets operations confirm shaky orders proactively.
- **Data:** the Part A split (`data/train.csv`, `data/test.csv`), with the Stage 1 preprocessing design.
- **Class counts, training set:** 8942 not cancelled, 626 cancelled (0.0654).
- **Class counts, test set:** 2235 not cancelled, 157 cancelled (0.0656).
- **Accuracy of a "never cancelled" dummy classifier (test set):** 0.9344.
- **Precision-recall AUC of a no-skill classifier:** 0.0656, equal to the positive rate.

Accuracy is a poor headline metric here because a model that never flags anything already scores
93.4% while catching no cancellation at all. ROC-AUC also flatters a rare class, because the very
large number of true negatives keeps the false positive rate low even when many flagged orders are wrong,
whereas the precision-recall AUC measures how well the rare positives are found and how clean the flags
are, so it is the preferred headline metric.

## Task 10: Leakage audit with evidence

A plain logistic regression was trained once with `refund_issued` and `delivery_time_min` added to the
features. Its ROC-AUC on the test set is **0.9978** (a reporting figure only). For comparison, the
same model without those two columns reaches a mean ROC-AUC of 0.7789 in 5-fold
cross-validation on the training set (std 0.0238).

**Why these columns cannot be used.** `refund_issued` is recorded after the order outcome: every cancelled
order gets a refund, so the column nearly spells out the label. `delivery_time_min` exists only after the
food has been delivered, and a cancelled order is never delivered, so it also reveals the label. Neither
value exists at order time, when the prediction has to be made, so the very high AUC is an illusion that would
vanish in production. Both columns are removed, and the leak-free feature set below is used for everything
that follows.

### Leakage register (cancellation model)

| Column | Decision | Reason |
|---|---|---|
| order_id | excluded | identifier with no signal; a model could memorise it |
| customer_id | excluded | identifier; customer-level behaviour is not part of this model |
| restaurant_id | replaced | replaced by the training-set order count and the merged restaurant attributes |
| order_ts | replaced | replaced by `hour`, its sine and cosine, and the peak-hour flag |
| city | kept | known when the order is placed |
| items | kept | known when the order is placed |
| order_value_inr | kept | known at checkout |
| distance_km | kept | known when the order is placed |
| prep_time_min | kept | same moment as the ETA: the risk flag is computed with the ETA, after the restaurant accepts the order |
| rider_load | kept | same moment as the ETA: known once a rider is assigned |
| weather | kept | known when the order is placed |
| payment_mode | kept | chosen at checkout |
| promo_used | kept | known at checkout |
| cancelled | target | the event being predicted |
| refund_issued | excluded | recorded after the order outcome; it is almost fully determined by the label, so it leaks it |
| delivery_time_min | excluded | measured only after delivery, and a cancelled order is never delivered, so it leaks the outcome (it was the ETA target in Stage 1) |
| is_value_outlier | excluded | analysis flag created in Part A, not an order-time input |

`prep_time_min` and `rider_load` are kept for the same reason as in Stage 1: the cancellation flag is computed
together with the ETA, when both values exist.

## Task 11: Logistic regression

The model is the Stage 1 preprocessing pipeline (feature builder, imputation, scaling, one-hot encoding with
`drop="first"`) followed by `LogisticRegression` with default settings (only `max_iter` is raised to 2000 so
the solver converges). The figures below are reporting figures on the test set at the default 0.5 threshold.
Nothing is chosen from them: the choice between approaches is made by cross-validation in task 12.

| Model | Precision | Recall | F1 | Orders flagged |
|---|---|---|---|---|
| Default logistic regression | 0.6364 | 0.0892 | 0.1564 | 22 |
| Class-weighted logistic regression | 0.1671 | 0.7452 | 0.2730 | 700 |

**Confusion matrix, default logistic regression**

| | Predicted not cancelled | Predicted cancelled |
|---|---|---|
| **Actually not cancelled** | 2227 (TN) | 8 (FP) |
| **Actually cancelled** | 143 (FN) | 14 (TP) |

**Confusion matrix, class-weighted logistic regression** (class weights inversely proportional to class
frequency, `class_weight="balanced"`)

| | Predicted not cancelled | Predicted cancelled |
|---|---|---|
| **Actually not cancelled** | 1652 (TN) | 583 (FP) |
| **Actually cancelled** | 40 (FN) | 117 (TP) |

**Hand check.** Precision = TP / (TP + FP), recall = TP / (TP + FN) and F1 = 2 x precision x recall /
(precision + recall) were computed in code from the confusion-matrix cells and asserted to equal the library
values (`precision_score`, `recall_score`, `f1_score`) to within 1e-12, for both models.

**Class prediction versus predicted probability.** The model outputs a probability of cancellation; the class
is only that probability cut at the threshold 0.5. A high-risk order can be given a probability well below
0.5 and still be predicted "not cancelled". The table shows the five test orders with the highest probability
under the default model.

| order_id | actual | default probability | default class | weighted probability | weighted class |
|---|---|---|---|---|---|
| 108498 | 1 | 0.8403 | 1 | 0.9888 | 1 |
| 108013 | 1 | 0.8218 | 1 | 0.9867 | 1 |
| 106784 | 1 | 0.7573 | 1 | 0.9775 | 1 |
| 107570 | 1 | 0.7221 | 1 | 0.9787 | 1 |
| 101676 | 0 | 0.6928 | 1 | 0.9764 | 1 |

Class weights make a missed cancellation cost more during training, so the weighted model flags
700 orders against 22 for the default model, and its probabilities are shifted upwards
(they are no longer calibrated estimates of the true cancellation rate).

## Task 12: Resampling inside the validation loop

Five approaches were compared with stratified 5-fold cross-validation on the training set (`shuffle=True`,
`random_state=42`, the same folds for every approach). The test set is not used. The metrics are means over
the five validation folds, at the default 0.5 threshold for precision, recall and F1.

| Approach | Precision | Recall | F1 | PR-AUC | PR-AUC std across folds | ROC-AUC |
|---|---|---|---|---|---|---|
| (a) Logistic regression, default | 0.5200 | 0.0559 | 0.1004 | 0.2597 | 0.0348 | 0.7789 |
| (b) Logistic regression, class weights | 0.1523 | 0.6806 | 0.2488 | 0.2512 | 0.0320 | 0.7767 |
| (c) Logistic regression + SMOTE | 0.1512 | 0.6822 | 0.2474 | 0.2493 | 0.0307 | 0.7740 |
| (d) Random forest, class weights | 0.2468 | 0.4027 | 0.3055 | 0.2464 | 0.0282 | 0.7683 |
| (e) XGBoost, scale_pos_weight | 0.1744 | 0.6023 | 0.2704 | 0.2564 | 0.0298 | 0.7718 |

- (a) logistic regression with default settings; (b) `class_weight="balanced"`; (c) SMOTE oversampling in an
  `imblearn.pipeline.Pipeline`; (d) a random forest (200 trees, min_samples_leaf 5) with balanced class weights;
  (e) XGBoost (300 trees, depth 3, learning rate 0.05) with `scale_pos_weight` = negative-to-positive ratio of
  the training labels (14.284). The forest and XGBoost settings are fixed and not tuned.
- **Oversampling runs only on training folds.** scikit-learn's own `Pipeline` rejects a sampler step, so
  approach (c) uses `imblearn.pipeline.Pipeline` with the steps feature builder, preprocessing, `SMOTE`, model.
  The sampler is applied only while fitting; the validation fold and the test set are never oversampled. In
  fold 1 the training part has {0: 7153, 1: 501} cases before SMOTE and {0: 7153, 1: 7153} after it, while the validation part
  keeps its original {0: 1789, 1: 125}.
- SMOTE interpolates between neighbours, so on one-hot columns it creates fractional dummy values; this is
  accepted here because the brief names SMOTE.

**Choice.** The best approach by mean cross-validated precision-recall AUC is **(a) Logistic regression, default**
(0.2597, std 0.0348). The runner-up is (e) XGBoost, scale_pos_weight
(0.2564). The gap between the two best means (0.0032) is no larger than one fold standard deviation (0.0348), so this is a near-tie: the ranking could change with a different split. The best approach is still chosen by the stated criterion.

The precision-recall AUC of a no-skill classifier is the positive rate, 0.0654, so every value above that is real
skill. Accuracy would not separate these approaches, which is why the table uses the precision-recall AUC.

## Task 13: Decision tree and pruning

Both trees use the Gini criterion, the full one-hot encoding and the same preprocessing pipeline as the other
models. The PR-AUC values on the test set are reporting figures only; the pruning settings were chosen by 5-fold
cross-validation on the training set (the same folds as task 12), never on the test set.

| Tree | Settings | Depth | Leaves | PR-AUC train | PR-AUC test | Train-test gap |
|---|---|---|---|---|---|---|
| Fully grown | no depth limit | 22 | 744 | 1.0000 | 0.0820 | 0.9180 |
| Pruned | {'max_depth': 4, 'min_samples_leaf': 50} | 4 | 14 | 0.2033 | 0.2071 | -0.0038 |

The no-skill PR-AUC is the positive rate, 0.0656. Pruning changed the train-test gap from 0.9180 to
-0.0038: the fully grown tree memorises the training orders (a train PR-AUC of 1.0000) and
does not carry that skill over to new orders, while the pruned tree keeps its two numbers close together.
The grid was max_depth in 2, 3, 4 and min_samples_leaf in 20, 50, 100, 200; the best setting reached a mean
cross-validated PR-AUC of 0.1771.

**Root node Gini impurity, by hand.** With a cancellation proportion of 0.065426 in the training set, the
impurity is 1 - ((1 - 0.065426)^2 + 0.065426^2) = 0.122292. The library reports 0.122292, and the
script asserts that the two agree to within 1e-9.

**Rules of the pruned tree** (depth at most 4). The numeric features are standardised inside the pipeline, so
the thresholds are in standard deviations from the training mean, not in original units.

```
|--- num__distance_km <= 1.52
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__order_value_inr <= 0.02
|   |   |   |--- num__rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  0.02
|   |   |   |--- num__rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- num__rider_load <= 1.78
|   |   |   |--- num__order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- num__rider_load >  1.78
|   |   |   |--- class: 0
|--- num__distance_km >  1.52
|   |--- num__rider_load <= 0.36
|   |   |--- cat__payment_mode_cod <= 0.50
|   |   |   |--- num__order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- cat__payment_mode_cod >  0.50
|   |   |   |--- class: 0
|   |--- num__rider_load >  0.36
|   |   |--- num__order_value_inr <= -0.16
|   |   |   |--- num__distance_km <= 2.19
|   |   |   |   |--- class: 0
|   |   |   |--- num__distance_km >  2.19
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  -0.16
|   |   |   |--- num__hour_cos <= -1.08
|   |   |   |   |--- class: 0
|   |   |   |--- num__hour_cos >  -1.08
|   |   |   |   |--- class: 0

```

## Task 14: Threshold chosen by business cost

**Costs.** A cancellation that is not flagged (false negative) costs INR 120, a wasted rider dispatch. A flag on an
order that would have been completed (false positive) costs INR 15, a proactive confirmation call. The expected
cost is (120 x false negatives + 15 x false positives) / number of orders, scaled to INR per 1,000 orders.

**Chosen model:** (a) Logistic regression, default, the approach chosen in task 12.

**Selection on training data only.** Out-of-fold predicted probabilities were produced on the training set with the
same 5-fold stratified cross-validation as task 12 (seed 42). Thresholds from 0.05 to 0.95 in steps of 0.01 (91
values) were swept, and the threshold with the lowest expected cost was selected. Ties go to the lowest threshold.
The test set played no part in the choice.

| Threshold | Expected cost (INR per 1,000 orders) |
|---|---|
| 0.05 | 6909 |
| 0.10 | 5738 |
| 0.12 (chosen) | 5719 |
| 0.15 | 5907 |
| 0.20 | 6232 |
| 0.25 | 6442 |
| 0.30 | 6663 |
| 0.35 | 6912 |
| 0.40 | 7179 |
| 0.45 | 7335 |
| 0.50 | 7469 |
| 0.55 | 7603 |
| 0.60 | 7734 |
| 0.65 | 7765 |
| 0.70 | 7795 |
| 0.75 | 7807 |
| 0.80 | 7815 |
| 0.85 | 7814 |
| 0.90 | 7851 |
| 0.95 | 7851 |

The selected threshold is **0.12**, with an out-of-fold cost of 5719 INR per 1,000 orders
(at 0.50 the out-of-fold cost is 7469). For a model whose probabilities are well calibrated, the
cost-minimising threshold is 15 / (15 + 120) = 0.111, because it pays to flag an order as soon as its
cancellation probability exceeds the cost ratio. The selected value is the practical version of that rule for
this model. The threshold is saved in `models/cancel_threshold.json`.

**Test set, fixed threshold (single evaluation).**

| Threshold | Cost (INR per 1,000 orders) | Precision | Recall | TN | FP | FN | TP | Orders flagged |
|---|---|---|---|---|---|---|---|---|
| Chosen threshold (0.12) | 5230 | 0.2478 | 0.5414 | 1977 | 258 | 72 | 85 | 343 |
| Default 0.5 (0.50) | 7224 | 0.6364 | 0.0892 | 2227 | 8 | 143 | 14 | 22 |

For reference on the test set: flagging nobody costs 7876 and flagging every order costs
14015 INR per 1,000 orders. The chosen threshold saves 1994 INR per 1,000 orders compared
with the default 0.5. At 0.5 the model flags almost nothing and so is hardly better than flagging nobody,
because a rare event seldom reaches a probability of 0.5; a lower threshold trades many cheap false alarms for
fewer expensive misses, which is what the cost ratio asks for.

## Task 15: Explanation with SHAP

**Model explained.** The tree-based candidate is the XGBoost model of task 12 (approach e: 300 trees, depth 3,
`scale_pos_weight` 14.284). It was not the best approach by cross-validated PR-AUC (the best was
(a) Logistic regression, default), so it was fitted again on the whole training set for this task. SHAP values come from
`shap.TreeExplainer` and are computed for the 2392 test orders. They are in log-odds units: a positive
value pushes the model's cancellation score up, a negative value pushes it down. Because of the class weighting,
the model's scores are inflated compared with the true cancellation rate, so they are reported as risk scores
and are not calibrated probabilities.

**Global importance: the five features with the highest mean absolute SHAP value (test set)**

| Rank | Feature | Mean absolute SHAP value |
|---|---|---|
| 1 | `num__rider_load` | 0.5020 |
| 2 | `num__distance_km` | 0.4832 |
| 3 | `num__order_value_inr` | 0.4631 |
| 4 | `cat__payment_mode_cod` | 0.4347 |
| 5 | `num__promo_used` | 0.2461 |

**Three test orders** (the highest predicted risk, one near the median, the lowest). For XGBoost the raw output
is the log-odds margin, not the probability, so the additivity check compares base value plus the sum of the
SHAP values with `predict(X, output_margin=True)`.

**Highest predicted risk: order 107570** (actual outcome: cancelled; risk score 0.9609)

- Base value 0.1201; sum of the SHAP values +3.0804; base value plus sum 3.2005; raw margin 3.2005; absolute difference 3.89e-07 (asserted below 1e-4).
- Top three contributions to the log-odds:
  - distance_km = 10.66: SHAP +0.9038
  - weather is heavy_rain: SHAP +0.8308
  - payment_mode is cod: SHAP +0.5950

> Order 107570 gets a risk score of 0.96 (an average order gets 0.53): it is pushed up by distance_km = 10.66 (+0.904); weather is heavy_rain (+0.831); payment_mode is cod (+0.595), and not held down by any of its three biggest factors.

**Near the median predicted risk: order 106103** (actual outcome: not cancelled; risk score 0.2634)

- Base value 0.1201; sum of the SHAP values -1.1486; base value plus sum -1.0285; raw margin -1.0285; absolute difference 5.32e-07 (asserted below 1e-4).
- Top three contributions to the log-odds:
  - payment_mode is not cod: SHAP -0.4391
  - order_value_inr = 595.00: SHAP -0.3527
  - promo_used = 1.00: SHAP -0.3300

> Order 106103 gets a risk score of 0.26 (an average order gets 0.53): it is not pushed up by any of its three biggest factors, and held down by payment_mode is not cod (-0.439); order_value_inr = 595.00 (-0.353); promo_used = 1.00 (-0.330).

**Lowest predicted risk: order 104882** (actual outcome: not cancelled; risk score 0.0083)

- Base value 0.1201; sum of the SHAP values -4.9056; base value plus sum -4.7854; raw margin -4.7854; absolute difference 1.41e-06 (asserted below 1e-4).
- Top three contributions to the log-odds:
  - distance_km = 0.40: SHAP -1.5263
  - rider_load = 0.00: SHAP -1.2369
  - order_value_inr = 426.00: SHAP -0.9893

> Order 104882 gets a risk score of 0.01 (an average order gets 0.53): it is not pushed up by any of its three biggest factors, and held down by distance_km = 0.40 (-1.526); rider_load = 0.00 (-1.237); order_value_inr = 426.00 (-0.989).


## Task 16: Saved pipeline and threshold

The final cancellation pipeline is the approach chosen in task 12 ((a) Logistic regression, default), fitted on the whole training
set: the feature builder, imputation, scaling, one-hot encoding with `drop="first"`, and the model. It is saved
with `joblib.dump(final_cancel, "models/cancel_pipeline.joblib", compress=3)`.

| Item | Value |
|---|---|
| Pipeline file | `models/cancel_pipeline.joblib` |
| Size | 0.003 MB (limit 25 MB) |
| SHA-256 | `1cd31d65028b7cfc8c3c7f9e62e7197052d1b1cd5ef24257ead8fbdc27dc221d` |
| Steps | build_features, prep, model |
| First step | `build_features`, wrapped in `FunctionTransformer(build_features, kw_args={"freq_counts": ...})`, as in Stage 1 task 2 |
| Threshold file | `models/cancel_threshold.json` |
| Saved threshold | 0.12 (chosen on training out-of-fold probabilities by expected cost) |

The saved file was loaded again and predicted five test rows with no missing value; its probabilities equal those
of the in-memory pipeline to within 1e-9. The reloaded pipeline with the saved threshold also reproduces the task 14
test result exactly (5230 INR per 1,000 orders).

**Final model on the test set** (reporting figures; nothing was chosen from them)

| Metric | Value |
|---|---|
| Precision-recall AUC | 0.3272 (no-skill value 0.0656; twice the positive rate is 0.1313) |
| ROC-AUC | 0.8086 |
| Cost at the saved threshold 0.12 | 5230 INR per 1,000 orders (flag nobody: 7876; default 0.5: 7224) |
| Precision and recall at the saved threshold | 0.2478 and 0.5414 |
| Orders flagged | 343 of 2392 |

The precision-recall AUC is at least twice the positive rate. The serving feature
list in Part E follows the leakage register of task 10.

A model file is a pickle and can run arbitrary code when loaded, so a model file from an untrusted source must
never be loaded.
