"""Task 6: fairness by city, privacy classification, model cards, decision records and the human-oversight policy.
Run from the repository root: PYTHONPATH=. python scripts/partE_responsible_ai.py"""
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

os.makedirs("docs", exist_ok=True)
os.makedirs("reports/partE_parts", exist_ok=True)
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
eta_pipe = joblib.load("models/eta_pipeline.joblib")
cancel_pipe = joblib.load("models/cancel_pipeline.joblib")
with open("models/cancel_threshold.json", encoding="utf-8") as f:
    THR = float(json.load(f)["threshold"])
COST_FN, COST_FP = 120.0, 15.0
HUMAN_CALL_COST_INR = 60.0     # ASSUMPTION (not given in the brief): replace it with the real cost of one support call
CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"]
assert set(test["city"].unique()) == set(CITIES)

y = test["cancelled"].to_numpy(dtype=int)
proba = cancel_pipe.predict_proba(test.drop(columns=["cancelled"]))[:, 1]
flag = (proba >= THR).astype(int)
N = len(test)


def md_table(header, rows):
    return ("| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n" +
            "\n".join("| " + " | ".join(str(c) for c in r) + " |" for r in rows))


def wilson(k, n, z=1.96):
    """95 percent Wilson interval for a proportion k / n."""
    if n == 0:
        return float("nan"), float("nan")
    p, d = k / n, 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(centre - half), float(centre + half)


# ======================= (i) fairness by city =======================
fair = []
for c in CITIES:
    m = (test["city"] == c).to_numpy()
    n, pos, fl = int(m.sum()), int(y[m].sum()), int(flag[m].sum())
    tp = int((flag[m] * y[m]).sum())
    fp = fl - tp
    tn = n - pos - fp
    lo, hi = wilson(tp, pos)
    fair.append(dict(city=c, n=n, pos=pos, base=pos / n, fl=fl, sel=fl / n, tpr=tp / pos, lo=lo, hi=hi,
                     fpr=fp / (fp + tn), prec=(tp / fl if fl else float("nan"))))
assert sum(r["n"] for r in fair) == N
sels, tprs = [r["sel"] for r in fair], [r["tpr"] for r in fair]
dp_diff, eo_diff, ratio = max(sels) - min(sels), max(tprs) - min(tprs), min(sels) / max(sels)
top_c, low_c = max(fair, key=lambda r: r["sel"]), min(fair, key=lambda r: r["sel"])
common = max(r["lo"] for r in fair) <= min(r["hi"] for r in fair)
pos_min, pos_max = min(r["pos"] for r in fair), max(r["pos"] for r in fair)
w_min, w_max = min(r["hi"] - r["lo"] for r in fair), max(r["hi"] - r["lo"] for r in fair)
for r in fair:
    print(f"{r['city']:10s} n {r['n']} | cancelled {r['pos']} | selection {r['sel']:.3f} | TPR {r['tpr']:.3f} "
          f"({r['lo']:.2f} to {r['hi']:.2f}) | FPR {r['fpr']:.3f} | precision {r['prec']:.3f}")
print(f"demographic-parity difference {dp_diff:.3f} | equal-opportunity difference {eo_diff:.3f} | selection-rate ratio {ratio:.3f} "
      f"({'FLAGGED, below 0.80' if ratio < 0.8 else 'not flagged'})")

fair_md = md_table(["City", "Orders", "Cancelled", "Actual rate", "Selection rate", "True-positive rate (95% interval)",
                    "False-positive rate", "Precision"],
                   [[r["city"], r["n"], r["pos"], f"{r['base']:.3f}", f"{r['sel']:.3f}",
                     f"{r['tpr']:.3f} ({r['lo']:.2f} to {r['hi']:.2f})", f"{r['fpr']:.3f}", f"{r['prec']:.3f}"] for r in fair])
ratio_text = (f"The ratio is below 0.80, so the model is flagged by this rule" if ratio < 0.8
              else "The ratio is at least 0.80, so the model is not flagged by this rule")
overlap_text = ("The five true-positive-rate intervals share a common range, so the data do not show that the model "
                "detects cancellations better in one city than in another." if common else
                "At least two true-positive-rate intervals do not overlap, so a real difference between cities is possible "
                "and should be investigated.")

# ======================= (ii) privacy =======================
NI, QI, DI = "non-identifying", "quasi-identifier", "direct identifier"
CLASSES = {
    "orders.csv": {
        "order_id": (DI, "unique reference of one order; with the order system it leads to one customer"),
        "customer_id": (DI, "stable key that points to one person"),
        "restaurant_id": (NI, "identifies a business, not a person"),
        "order_ts": (QI, "exact order time; with city and distance it can single out an order"),
        "city": (QI, "coarse location of the customer"),
        "items": (NI, "basket size; only extreme baskets are unusual"),
        "order_value_inr": (QI, "unusual basket values can single out an order"),
        "distance_km": (QI, "a precise distance to the restaurant narrows down the delivery address"),
        "prep_time_min": (NI, "kitchen operations measure"),
        "rider_load": (NI, "rider operations measure"),
        "weather": (NI, "public condition"),
        "payment_mode": (NI, "four common categories"),
        "promo_used": (NI, "binary flag"),
        "delivery_time_min": (NI, "service outcome"),
        "cancelled": (NI, "service outcome"),
        "refund_issued": (NI, "service outcome"),
    },
    "restaurants.csv": {
        "restaurant_id": (NI, "identifies a business, not a person"),
        "cuisine": (NI, "business attribute"), "rating": (NI, "business attribute"),
        "avg_prep_min": (NI, "business attribute"), "price_tier": (NI, "business attribute"),
    },
    "customers.csv": {
        "customer_id": (DI, "stable key that points to one person"),
        "city": (QI, "coarse location of the customer"),
        "monthly_orders": (QI, "behavioural profile; precise values combined with city can single out a customer"),
        "avg_order_value_inr": (QI, "behavioural profile; precise values combined with city can single out a customer"),
        "promo_share": (QI, "behavioural profile; precise values combined with city can single out a customer"),
        "late_night_share": (QI, "behavioural profile that also says something private about a person's habits"),
    },
    "interactions.csv": {
        "user_id": (DI, "panel id of one person; it is not the customer_id of customers.csv but is still a stable key"),
        "restaurant_id": (NI, "identifies a business, not a person"),
        "rating": (QI, "the set of restaurants a user rated and how is a known re-identification fingerprint"),
    },
    "tickets.csv": {
        "ticket_id": (DI, "unique reference of one complaint"),
        "text": (DI, "free text can contain names, phone numbers or addresses; treated as a direct identifier and screened"),
        "category": (NI, "one of six complaint types"),
    },
    "anomaly_truth.csv": {"order_id": (DI, "unique reference of one order")},
    "help_center.json": {"doc_id": (NI, "policy reference"), "text": (NI, "public policy text")},
    "golden_set.json": {"question": (NI, "synthetic test question; real customer questions could contain personal details"),
                        "expected_doc_id": (NI, "policy reference")},
}
priv_rows = []
for fname, cols in CLASSES.items():
    if fname.endswith(".csv"):
        actual = list(pd.read_csv(f"data/{fname}", nrows=0).columns)
    else:
        with open(f"data/{fname}", encoding="utf-8") as f:
            actual = list(json.load(f)[0].keys())
    assert set(actual) == set(cols), (fname, sorted(set(actual) ^ set(cols)))        # every column and key is classified
    priv_rows += [[fname, c, cols[c][0], cols[c][1]] for c in actual]
n_by_class = pd.Series([r[2] for r in priv_rows]).value_counts().to_dict()
print(f"privacy table: {len(priv_rows)} columns and keys in {len(CLASSES)} files -> {n_by_class}")
priv_md = md_table(["File", "Column or key", "Class", "Reason"], priv_rows)

# ======================= (iii) model cards and decisions =======================
eta_pred = eta_pipe.predict(test)
ye = test["delivery_time_min"].to_numpy(dtype=float)
rm = lambda a, p: float(np.sqrt(np.mean((a - p) ** 2)))
eta_rmse, eta_mae = rm(ye, eta_pred), float(np.mean(np.abs(ye - eta_pred)))
eta_r2 = float(1 - np.sum((ye - eta_pred) ** 2) / np.sum((ye - ye.mean()) ** 2))
eta_base = rm(ye, np.full_like(ye, train["delivery_time_min"].mean()))
band = (pd.cut(test["distance_km"], bins=[0, 2, 5, np.inf], right=False,
               labels=["short (under 2 km)", "medium (2 to under 5 km)", "long (5 km or more)"])
        .astype(object).fillna("distance missing"))
eta_seg = [[f"city {c}", int(m.sum()), f"{rm(ye[m], eta_pred[m]):.3f}"]
           for c in CITIES for m in [(test["city"] == c).to_numpy()]]
eta_seg += [[f"distance: {b}", int(m.sum()), f"{rm(ye[m], eta_pred[m]):.3f}"]
            for b in ["short (under 2 km)", "medium (2 to under 5 km)", "long (5 km or more)", "distance missing"]
            for m in [(band == b).to_numpy()] if m.sum() > 0]
eta_est, cancel_est = eta_pipe.steps[-1][1], cancel_pipe.steps[-1][1]
eta_desc = f"{type(eta_est).__name__} (alpha {getattr(eta_est, 'alpha', 'n/a')})"
cancel_desc = type(cancel_est).__name__
c_pr, c_roc = float(average_precision_score(y, proba)), float(roc_auc_score(y, proba))
tp_all, fl_all, pos_all = int((flag * y).sum()), int(flag.sum()), int(y.sum())
prec, rec = tp_all / fl_all, tp_all / pos_all
cost1000 = 1000 * (COST_FN * (pos_all - tp_all) + COST_FP * (fl_all - tp_all)) / N
print(f"ETA test RMSE {eta_rmse:.3f} (baseline {eta_base:.3f}) | cancel PR-AUC {c_pr:.4f} | precision {prec:.4f} recall {rec:.4f} | cost {cost1000:.0f}")

with open("docs/model_card_eta.md", "w", encoding="utf-8") as f:
    f.write(f"""# Model card: delivery-time (ETA) model

## Intended use
Show a customer a delivery-time estimate in minutes, once the restaurant has accepted the order and a rider is assigned.
Intended users: the customer-facing app and operations dashboards. Out of scope: judging, ranking or penalising individual
riders or restaurants, and any use on data that is not like the training data (other countries, other seasons).

## Training data
Synthetic orders generated by `data/generate_data.py` (seed 2026), January to April 2026, five cities. After cleaning and the
stratified 80/20 split: {len(train)} training orders and {len(test)} test orders. Features known at estimate time:
distance, preparation time, rider load, items, order value, weather, payment mode, promo flag, city, hour of day (cyclic and
peak-hour flag), the restaurant's attributes and a frequency count of its training orders. The leakage register in
`reports/partB_eta_model.md` lists the excluded columns (identifiers and the outcomes `cancelled` and `refund_issued`).

## Model
`{eta_desc}` inside a scikit-learn pipeline that starts with `build_features` (the same function in training and serving),
saved as `models/eta_pipeline.joblib`. It was chosen by the lowest cross-validated RMSE on the training set, which was a
near-tie between the linear models; the neural and tree models were not better.

## Metrics (test set, single evaluation)
Overall: RMSE {eta_rmse:.3f} min, MAE {eta_mae:.3f} min, R-squared {eta_r2:.3f}. The baseline (always predict the training
mean) has an RMSE of {eta_base:.3f} min, so the model reduces the error by {1 - eta_rmse / eta_base:.1%}.

{md_table(["Segment", "Orders", "RMSE (min)"], eta_seg)}

## Limitations
The data is synthetic, so the figures say nothing about real traffic, roads or rider behaviour. Error grows with distance, and
orders without a distance are estimated badly (the API therefore requires `distance_km`). The model cannot see events such as
accidents or strikes, and it must be re-checked when weather, rider supply or the restaurant mix changes (see the drift rule).

## Ethical considerations
A wrong estimate can cost a customer time or make them cancel, so the estimate should be shown as a range rather than a
promise. Estimates must not be used to set rider targets or penalties, because their error is largest for long distances and
bad weather, where riders have the least control. Errors are reported per city and distance band above, and should be
reviewed with every retraining.
""")

with open("docs/model_card_cancel_risk.md", "w", encoding="utf-8") as f:
    f.write(f"""# Model card: cancellation-risk model

## Intended use
Flag orders at order time that are likely to be cancelled, so that operations can send a proactive confirmation message or,
for the highest-risk orders, make a human support call. Out of scope: refusing service, blocking payment methods, penalising a
customer, or any fully automated decision about a person.

## Training data
The same synthetic orders as the ETA model: {len(train)} training orders ({int(train['cancelled'].sum())} cancelled, a positive rate
of {train['cancelled'].mean():.3f}) and {len(test)} test orders ({pos_all} cancelled). The columns `refund_issued` and
`delivery_time_min` are excluded because they exist only after the outcome (a model that used them reached a ROC-AUC of 0.998 on
the test set, against 0.78 without them).

## Model
`{cancel_desc}` with default settings inside a scikit-learn pipeline that starts with `build_features`, saved as
`models/cancel_pipeline.joblib`, with the decision threshold {THR:.2f} in `models/cancel_threshold.json`. The threshold was
chosen by expected cost (a missed cancellation costs INR {COST_FN:.0f}, an unnecessary confirmation INR {COST_FP:.0f}) on
out-of-fold training predictions. A neural network was tried and was practically tied, so the simpler model is served.

## Metrics (test set, single evaluation)
Precision-recall AUC {c_pr:.4f} (a no-skill model scores {y.mean():.4f}), ROC-AUC {c_roc:.4f}. At the threshold {THR:.2f}:
{fl_all} of {N} orders are flagged, precision {prec:.3f}, recall {rec:.3f}, expected cost INR {cost1000:.0f} per 1,000 orders.

{fair_md}

## Limitations
The signal is weak: about {1 - prec:.0%} of flagged orders would not have been cancelled, so the action on a flag must be cheap
and reversible. The default probabilities are only meaningful near the training cancellation rate and must be re-checked after
drift. The test set holds only {pos_all} cancellations ({pos_min} to {pos_max} per city), so every figure above is rough.

## Ethical considerations
The model uses `city` and `payment_mode`, so a customer could be treated differently because of where they live or how they pay.
The fairness table above is the monitoring tool: the selection-rate ratio between cities is {ratio:.2f}
({'below' if ratio < 0.8 else 'not below'} the 0.80 limit). A flag must never lead to automatic cancellation, and the highest-risk
band goes to a human, who can override it.
""")

with open("docs/decisions.md", "w", encoding="utf-8") as f:
    f.write(f"""# Decision records and risk register

## DR-1: Serve the logistic regression, not the neural network, for cancellation risk
- **Context:** on the test set the network reached a cost of INR 5,318 per 1,000 orders and the logistic regression INR 5,230,
  a 1.7 percent difference that is within the noise of 157 test cancellations (decision rule: below 5 percent is a tie).
- **Decision:** serve the logistic regression.
- **Consequence:** no PyTorch at serving time, a 0.003 MB model that can be read coefficient by coefficient, and a threshold
  fitted on all training orders; we give up a possible small gain if the network were tuned further.

## DR-2: Choose the decision threshold by cost, not 0.5
- **Context:** at 0.5 the model flags 22 of 2,392 test orders and costs INR 7,224 per 1,000 orders, hardly better than
  flagging nobody (INR 7,876), because a rare event seldom reaches a probability of 0.5.
- **Decision:** use the threshold {THR:.2f}, the cheapest on training out-of-fold predictions under the 120 / 15 cost rule.
- **Consequence:** cost INR {cost1000:.0f} per 1,000 orders and recall {rec:.2f}, but only {prec:.0%} of the flags are real
  cancellations, so the action on a flag must be cheap; the threshold must be re-derived if the costs or the cancellation rate change.

## DR-3: Require every input, including distance_km, in the API
- **Context:** in Stage 1 the 91 test orders without a distance had an RMSE of 13.8 minutes, almost as bad as the baseline.
- **Decision:** the API validates every field with Pydantic, accepts no missing weather or distance, and returns 422 otherwise.
- **Consequence:** clients must send a distance (or fall back to a message of their own); the model is never asked for an
  estimate it handles badly.

## DR-4: Load the support assistant's models lazily
- **Context:** the first `/support/ask` call took about 35 seconds because the embedding model, the cross-encoder and the
  language model were loaded on demand, while the prediction endpoints load their pipelines at start-up.
- **Decision:** keep lazy loading, so that the service starts quickly and `/health` answers at once, and warm the assistant up
  with one call after each deployment.
- **Consequence:** the first real customer request after a restart would be slow if the warm-up were forgotten; a start-up
  warm-up would remove that at the price of a slower start and more memory.

## DR-5: Use a small local language model behind guardrails
- **Context:** the assistant must run on free local resources. A 0.5-billion-parameter model sometimes ignores "say you do not
  know" for near-domain questions (it invented a procedure for rider sign-up in testing).
- **Decision:** guard it with an input check, a similarity threshold, a harmful-content policy and an output guard, and measure
  it with an evaluation that traces failures to their stage.
- **Consequence:** far-domain questions are refused, but near-domain questions can still reach the model; support answers need
  human review before they are used on customers.

## Risk register
{md_table(["Risk", "Likelihood", "Impact", "Mitigation"], [
    ["Input drift (longer distances, more heavy rain)", "Medium", "High: wrong estimates and flags", "Weekly PSI check and the retraining rule; the release gates block a worse model"],
    ["Assistant invents a policy for a near-domain question", "Medium", "High: a customer acts on a rule that does not exist", "Prompt instruction, similarity guard, evaluation, human review of answers"],
    ["Most flags are false alarms", "High", "Medium: wasted messages and calls", "Cheap action for band 2; human calls only for band 3"],
    ["Different selection rates between cities", "Medium", "Medium: unequal treatment", "Fairness table on every release; per-city monitoring"],
    ["A model file from an untrusted source is loaded", "Low", "High: pickles can run code", "Load models only from the repository; SHA-256 hashes are recorded in the reports"],
    ["Synthetic data does not match real behaviour", "High", "High: the figures may not transfer", "Re-validate on real data before any real use"],
])}
""")

# ======================= (iv) human oversight bands =======================
oof = cross_val_predict(clone(cancel_pipe), train.drop(columns=["cancelled"]), train["cancelled"],
                        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42), method="predict_proba")[:, 1]
ytr = train["cancelled"].to_numpy(dtype=int)
t_high, high_prec, high_n = None, None, None
for t in np.round(np.arange(0.05, 0.9501, 0.01), 2):
    if t <= THR:
        continue
    m = oof >= t
    if m.sum() >= 30 and ytr[m].mean() >= 0.5:
        t_high, high_prec, high_n = float(t), float(ytr[m].mean()), int(m.sum())
        break
if t_high is None:
    t_high = 0.50
print(f"band thresholds: low {THR:.2f} (cost-optimal) | high {t_high:.2f}"
      + (f" (first threshold with out-of-fold precision {high_prec:.2f} on {high_n} training orders)" if high_prec else " (default 0.50: no threshold reached a precision of 0.5)"))
masks = [proba < THR, (proba >= THR) & (proba < t_high), proba >= t_high]
labels = ["1", "2", "3"]
ranges = [f"below {THR:.2f}", f"{THR:.2f} to below {t_high:.2f}", f"{t_high:.2f} and above"]
actions = ["No action", "Proactive confirmation message", "Human support call"]
unit_cost = [0.0, COST_FP, HUMAN_CALL_COST_INR]
assert abs(sum(1000 * m.mean() for m in masks) - 1000) < 1e-6
over_rows, act_cost, canc_cost = [], [], []
for k in range(3):
    m = masks[k]
    per1000 = 1000 * m.mean()
    cancels1000 = 1000 * (m & (y == 1)).mean()
    rate = float(y[m].mean()) if m.any() else float("nan")
    act_cost.append(per1000 * unit_cost[k])
    canc_cost.append(cancels1000 * COST_FN)
    over_rows.append([labels[k], ranges[k], actions[k], f"{per1000:.0f}", f"{rate:.3f}", f"{act_cost[k]:.0f}",
                      f"{cancels1000:.1f}", f"{canc_cost[k]:.0f}"])
    print(f"band {labels[k]} {ranges[k]}: {per1000:.0f} orders per 1,000 | cancellation rate {rate:.3f} | action cost {act_cost[k]:.0f}")
act_total, risk_total = act_cost[1] + act_cost[2], canc_cost[1] + canc_cost[2]
breakeven = act_total / risk_total
over_md = md_table(["Band", "Cancellation probability", "Action", "Orders per 1,000", "Actual cancellation rate in the band",
                    "Action cost per 1,000 orders (INR)", "Cancelled orders per 1,000", "Cost of those cancellations if nobody acts (INR per 1,000 orders)"],
                   over_rows)
print(f"break-even: the actions pay off if they prevent at least {breakeven:.0%} of the cancellations in bands 2 and 3")

with open("reports/partE_parts/task6.md", "w", encoding="utf-8") as f:
    f.write(f"""## Task 6: Responsible AI

### (i) Fairness by city (cancellation-risk model, test set, threshold {THR:.2f})

{fair_md}

- **Demographic-parity difference** (largest minus smallest selection rate): **{dp_diff:.3f}** ({top_c['city']} {top_c['sel']:.3f}
  against {low_c['city']} {low_c['sel']:.3f}).
- **Equal-opportunity difference** (largest minus smallest true-positive rate): **{eo_diff:.3f}**.
- **Selection-rate ratio** (lowest selection rate divided by the highest): **{ratio:.3f}**. {ratio_text} (the limit is 0.80).

**Interpretation.** The selection rates follow the actual cancellation rates only loosely, and a difference in selection rate is not
unfair in itself, because the cities differ in distance, rider load and payment mix; the table therefore shows the actual rate
next to it. Each city has only {pos_min} to {pos_max} cancelled orders in the test set, so a true-positive rate rests on about
{pos_min} events and its 95 percent interval is {w_min:.2f} to {w_max:.2f} wide. {overlap_text} The differences above are therefore
a reason to keep watching, not a proof of bias, and the same table should be rerun on every release.

**Mitigation and its trade-off.** One mitigation is to choose a separate threshold for each city, on training out-of-fold
predictions, so that the selection rates (or true-positive rates) are equal. The trade-off: the total expected cost rises
because some cities get thresholds away from their cost-optimal value, more false alarms fall on some customers, each threshold
is estimated from only about {int(train['cancelled'].sum() / len(CITIES))} training cancellations per city and is noisy, and treating customers
differently by location can itself be unacceptable. A milder alternative is to keep one threshold and act only when the ratio
falls below 0.80 in the weekly check.

### (ii) Privacy

Every column of the six generated CSV files and every key of the two JSON files is classified below (the script asserts that no
column or key is missing; `train.csv`, `test.csv` and their imputed copies contain the columns of `orders.csv` plus the derived
flag `is_value_outlier`, and are classified the same way). A **direct identifier** points to one person or one order on its own,
a **quasi-identifier** can single a person out in combination with other columns, and **non-identifying** columns do not.
({n_by_class.get(DI, 0)} direct identifiers, {n_by_class.get(QI, 0)} quasi-identifiers, {n_by_class.get(NI, 0)} non-identifying.)

{priv_md}

**Pseudonymisation versus anonymisation.** Pseudonymisation replaces a direct identifier with a stable token (for example a keyed
hash), so records can still be linked, but whoever holds the key or other data can reverse or re-link them; anonymisation removes
or generalises identifiers so that no individual can be re-identified by any reasonably likely means, and it cannot be undone.

**Prediction logs.** They should store **no identifiers at all**: monitoring needs only the endpoint, model version, prediction,
confidence and latency, and that is all the logs of task 4 contain (no customer_id, order_id, request body or message text). If
linking a logged prediction to an order is ever needed for debugging, store a pseudonym (a keyed hash of the order id, with the key
kept outside the log) and delete it after a short retention period; fully anonymous logs are not possible when the order id is kept.

### (iii) Documentation

`docs/model_card_eta.md` and `docs/model_card_cancel_risk.md` give the intended use, training data, metrics overall and by segment,
limitations and ethical considerations of each model. `docs/decisions.md` holds five decision records (context, decision,
consequence) and a risk register of six risks.

### (iv) Human oversight

The cancel-risk probability is split into three bands. The lower threshold is the cost-optimal threshold {THR:.2f} of the Stage 2
cost sweep. The upper threshold {t_high:.2f} is the first threshold above it at which at least half of the flagged training orders
(out-of-fold, at least 30 orders) were really cancelled{'' if high_prec else ' (no threshold reached that; 0.50 is used)'}: above it a flag is more likely right
than wrong, which justifies a more expensive human call. Volumes are per 1,000 orders of the test set.

{over_md}

The unit costs are INR {COST_FP:.0f} per confirmation message (the false-positive cost of the brief) and **INR {HUMAN_CALL_COST_INR:.0f} per
human support call, which is an assumption** that should be replaced by the real cost. **Cost implication:** the two actions cost
INR {act_total:.0f} per 1,000 orders, while the cancellations in bands 2 and 3 would cost INR {risk_total:.0f} per 1,000 orders if
nobody acted, so the policy pays off if the actions prevent at least {breakeven:.0%} of those cancellations. Humans stay in the loop
for band 3 only: an agent reviews the order, can override the flag, and no flag ever cancels an order automatically; the weekly
fairness table and the drift check are reviewed by a person.
""")
print("wrote docs/model_card_eta.md, docs/model_card_cancel_risk.md, docs/decisions.md and reports/partE_parts/task6.md")