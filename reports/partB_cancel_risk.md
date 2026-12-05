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
