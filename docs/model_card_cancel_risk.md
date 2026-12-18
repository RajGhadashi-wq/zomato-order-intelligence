# Model card: cancellation-risk model

## Intended use
Flag orders at order time that are likely to be cancelled, so that operations can send a proactive confirmation message or,
for the highest-risk orders, make a human support call. Out of scope: refusing service, blocking payment methods, penalising a
customer, or any fully automated decision about a person.

## Training data
The same synthetic orders as the ETA model: 9568 training orders (626 cancelled, a positive rate
of 0.065) and 2392 test orders (157 cancelled). The columns `refund_issued` and
`delivery_time_min` are excluded because they exist only after the outcome (a model that used them reached a ROC-AUC of 0.998 on
the test set, against 0.78 without them).

## Model
`LogisticRegression` with default settings inside a scikit-learn pipeline that starts with `build_features`, saved as
`models/cancel_pipeline.joblib`, with the decision threshold 0.12 in `models/cancel_threshold.json`. The threshold was
chosen by expected cost (a missed cancellation costs INR 120, an unnecessary confirmation INR 15) on
out-of-fold training predictions. A neural network was tried and was practically tied, so the simpler model is served.

## Metrics (test set, single evaluation)
Precision-recall AUC 0.3272 (a no-skill model scores 0.0656), ROC-AUC 0.8086. At the threshold 0.12:
343 of 2392 orders are flagged, precision 0.248, recall 0.541, expected cost INR 5230 per 1,000 orders.

| City | Orders | Cancelled | Actual rate | Selection rate | True-positive rate (95% interval) | False-positive rate | Precision |
|---|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.064 | 0.147 | 0.455 (0.30 to 0.62) | 0.126 | 0.197 |
| Delhi | 450 | 25 | 0.056 | 0.118 | 0.480 (0.30 to 0.67) | 0.096 | 0.226 |
| Hyderabad | 426 | 29 | 0.068 | 0.138 | 0.655 (0.47 to 0.80) | 0.101 | 0.322 |
| Mumbai | 525 | 29 | 0.055 | 0.179 | 0.621 (0.44 to 0.77) | 0.153 | 0.191 |
| Pune | 473 | 41 | 0.087 | 0.129 | 0.512 (0.36 to 0.66) | 0.093 | 0.344 |

## Limitations
The signal is weak: about 75% of flagged orders would not have been cancelled, so the action on a flag must be cheap
and reversible. The default probabilities are only meaningful near the training cancellation rate and must be re-checked after
drift. The test set holds only 157 cancellations (25 to 41 per city), so every figure above is rough.

## Ethical considerations
The model uses `city` and `payment_mode`, so a customer could be treated differently because of where they live or how they pay.
The fairness table above is the monitoring tool: the selection-rate ratio between cities is 0.66
(below the 0.80 limit). A flag must never lead to automatic cancellation, and the highest-risk
band goes to a human, who can override it.
