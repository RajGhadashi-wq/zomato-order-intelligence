import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.features import build_features, make_steps, NUMERIC, CATEGORICAL


TARGET = "cancelled"
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
X_train, y_train = train.drop(columns=[TARGET]), train[TARGET]
X_test, y_test = test.drop(columns=[TARGET]), test[TARGET]
freq_counts = train["restaurant_id"].value_counts().to_dict()   # training set only
report = []

# ---------------- Task 9: framing and imbalance diagnostics ----------------
n_tr, pos_tr = len(train), int(y_train.sum())
n_te, pos_te = len(test), int(y_test.sum())
print(f"train: {n_tr} orders, {pos_tr} cancelled ({pos_tr / n_tr:.4f})")
print(f"test:  {n_te} orders, {pos_te} cancelled ({pos_te / n_te:.4f})")

dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)    # always "not cancelled"
dummy_acc = float(accuracy_score(y_test, dummy.predict(X_test)))
noskill_pr = float(y_test.mean())                                          # no-skill PR AUC = positive rate
noskill_check = float(average_precision_score(y_test, np.zeros(len(y_test))))
print(f"'never cancelled' dummy accuracy on test: {dummy_acc:.4f}")
print(f"no-skill precision-recall AUC (positive rate): {noskill_pr:.4f} | check with constant scores: {noskill_check:.4f}")

report.append(f"""# Part B, Stage 2: cancellation-risk classifier

## Task 9: Framing and imbalance diagnostics

- **Event:** the order is cancelled before it is delivered. **Positive class:** `cancelled` = 1.
- **Why it matters:** predicting a cancellation at order time lets operations confirm shaky orders proactively.
- **Data:** the Part A split (`data/train.csv`, `data/test.csv`), with the Stage 1 preprocessing design.
- **Class counts, training set:** {n_tr - pos_tr} not cancelled, {pos_tr} cancelled ({pos_tr / n_tr:.4f}).
- **Class counts, test set:** {n_te - pos_te} not cancelled, {pos_te} cancelled ({pos_te / n_te:.4f}).
- **Accuracy of a "never cancelled" dummy classifier (test set):** {dummy_acc:.4f}.
- **Precision-recall AUC of a no-skill classifier:** {noskill_pr:.4f}, equal to the positive rate.

Accuracy is a poor headline metric here because a model that never flags anything already scores
{dummy_acc:.1%} while catching no cancellation at all. ROC-AUC also flatters a rare class, because the very
large number of true negatives keeps the false positive rate low even when many flagged orders are wrong,
whereas the precision-recall AUC measures how well the rare positives are found and how clean the flags
are, so it is the preferred headline metric.
""")

# ---------------- Task 10: leakage audit with evidence ----------------
LEAKY = ["refund_issued", "delivery_time_min"]


def leaky_pipeline():
    num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                    ("oh", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False))])
    pre = ColumnTransformer([("num", num, NUMERIC + LEAKY), ("cat", cat, CATEGORICAL)])
    return Pipeline([("build_features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
                     ("prep", pre), ("model", LogisticRegression(max_iter=2000))])


leaky = leaky_pipeline().fit(X_train, y_train)
leaky_auc = float(roc_auc_score(y_test, leaky.predict_proba(X_test)[:, 1]))
print(f"LEAKY logistic regression (with refund_issued and delivery_time_min): test ROC-AUC {leaky_auc:.4f}")

clean_pipe = Pipeline(make_steps(freq_counts, drop_first=True) + [("model", LogisticRegression(max_iter=2000))])
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
clean_cv = cross_val_score(clean_pipe, X_train, y_train, cv=skf, scoring="roc_auc")
print(f"leak-free logistic regression: 5-fold CV ROC-AUC {clean_cv.mean():.4f} (std {clean_cv.std():.4f})")

register = [
    ("order_id", "excluded", "identifier with no signal; a model could memorise it"),
    ("customer_id", "excluded", "identifier; customer-level behaviour is not part of this model"),
    ("restaurant_id", "replaced", "replaced by the training-set order count and the merged restaurant attributes"),
    ("order_ts", "replaced", "replaced by `hour`, its sine and cosine, and the peak-hour flag"),
    ("city", "kept", "known when the order is placed"),
    ("items", "kept", "known when the order is placed"),
    ("order_value_inr", "kept", "known at checkout"),
    ("distance_km", "kept", "known when the order is placed"),
    ("prep_time_min", "kept", "same moment as the ETA: the risk flag is computed with the ETA, after the restaurant accepts the order"),
    ("rider_load", "kept", "same moment as the ETA: known once a rider is assigned"),
    ("weather", "kept", "known when the order is placed"),
    ("payment_mode", "kept", "chosen at checkout"),
    ("promo_used", "kept", "known at checkout"),
    ("cancelled", "target", "the event being predicted"),
    ("refund_issued", "excluded", "recorded after the order outcome; it is almost fully determined by the label, so it leaks it"),
    ("delivery_time_min", "excluded", "measured only after delivery, and a cancelled order is never delivered, so it leaks the outcome (it was the ETA target in Stage 1)"),
    ("is_value_outlier", "excluded", "analysis flag created in Part A, not an order-time input"),
]
reg_md = "| Column | Decision | Reason |\n|---|---|---|\n" + "\n".join(f"| {c} | {d} | {r} |" for c, d, r in register)

report.append(f"""## Task 10: Leakage audit with evidence

A plain logistic regression was trained once with `refund_issued` and `delivery_time_min` added to the
features. Its ROC-AUC on the test set is **{leaky_auc:.4f}** (a reporting figure only). For comparison, the
same model without those two columns reaches a mean ROC-AUC of {clean_cv.mean():.4f} in 5-fold
cross-validation on the training set (std {clean_cv.std():.4f}).

**Why these columns cannot be used.** `refund_issued` is recorded after the order outcome: every cancelled
order gets a refund, so the column nearly spells out the label. `delivery_time_min` exists only after the
food has been delivered, and a cancelled order is never delivered, so it also reveals the label. Neither
value exists at order time, when the prediction has to be made, so the very high AUC is an illusion that would
vanish in production. Both columns are removed, and the leak-free feature set below is used for everything
that follows.

### Leakage register (cancellation model)

{reg_md}

`prep_time_min` and `rider_load` are kept for the same reason as in Stage 1: the cancellation flag is computed
together with the ETA, when both values exist.
""")

# ---------------- Task 11: logistic regression ----------------



def make_lr(**kw):
    return Pipeline(make_steps(freq_counts, drop_first=True)
                    + [("model", LogisticRegression(max_iter=2000, **kw))])


def evaluate_lr(model, X, y, threshold=0.5):
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    assert (model.predict(X) == pred).all(), "predict() disagrees with a 0.5 cut on predict_proba()"
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, pred).ravel())
    return proba, pred, (tn, fp, fn, tp)


def by_hand(tn, fp, fn, tp):
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


lr_default = make_lr().fit(X_train, y_train)
lr_weighted = make_lr(class_weight="balanced").fit(X_train, y_train)   # weights inversely proportional to class frequency

results = {}
for name, model in [("default", lr_default), ("class-weighted", lr_weighted)]:
    proba, pred, (tn, fp, fn, tp) = evaluate_lr(model, X_test, y_test)
    p_h, r_h, f_h = by_hand(tn, fp, fn, tp)
    p_l = float(precision_score(y_test, pred, zero_division=0))
    r_l = float(recall_score(y_test, pred))
    f_l = float(f1_score(y_test, pred, zero_division=0))
    assert abs(p_h - p_l) < 1e-12 and abs(r_h - r_l) < 1e-12 and abs(f_h - f_l) < 1e-12, "hand-computed metrics differ from the library"
    results[name] = dict(proba=proba, pred=pred, cm=(tn, fp, fn, tp), precision=p_h, recall=r_h, f1=f_h, flagged=int(pred.sum()))
    print(f"{name}: TN {tn} FP {fp} FN {fn} TP {tp} | precision {p_h:.4f} recall {r_h:.4f} F1 {f_h:.4f} | flagged {int(pred.sum())}")
print("hand-computed precision, recall and F1 equal the library values (assertions passed)")

# five test orders: the five highest predicted probabilities of the default model
order5 = np.argsort(-results["default"]["proba"])[:5]
five = pd.DataFrame({
    "order_id": test["order_id"].to_numpy()[order5],
    "actual": y_test.to_numpy()[order5],
    "default_probability": results["default"]["proba"][order5].round(4),
    "default_class": results["default"]["pred"][order5],
    "weighted_probability": results["class-weighted"]["proba"][order5].round(4),
    "weighted_class": results["class-weighted"]["pred"][order5],
})
print(five.to_string(index=False))

d, w = results["default"], results["class-weighted"]
metric_md = ("| Model | Precision | Recall | F1 | Orders flagged |\n|---|---|---|---|---|\n"
             f"| Default logistic regression | {d['precision']:.4f} | {d['recall']:.4f} | {d['f1']:.4f} | {d['flagged']} |\n"
             f"| Class-weighted logistic regression | {w['precision']:.4f} | {w['recall']:.4f} | {w['f1']:.4f} | {w['flagged']} |")


def cm_md(cm):
    tn, fp, fn, tp = cm
    return ("| | Predicted not cancelled | Predicted cancelled |\n|---|---|---|\n"
            f"| **Actually not cancelled** | {tn} (TN) | {fp} (FP) |\n"
            f"| **Actually cancelled** | {fn} (FN) | {tp} (TP) |")


five_md = "| order_id | actual | default probability | default class | weighted probability | weighted class |\n|---|---|---|---|---|---|\n" + "\n".join(
    f"| {r.order_id} | {r.actual} | {r.default_probability} | {r.default_class} | {r.weighted_probability} | {r.weighted_class} |"
    for r in five.itertuples())

report.append(f"""## Task 11: Logistic regression

The model is the Stage 1 preprocessing pipeline (feature builder, imputation, scaling, one-hot encoding with
`drop="first"`) followed by `LogisticRegression` with default settings (only `max_iter` is raised to 2000 so
the solver converges). The figures below are reporting figures on the test set at the default 0.5 threshold.
Nothing is chosen from them: the choice between approaches is made by cross-validation in task 12.

{metric_md}

**Confusion matrix, default logistic regression**

{cm_md(d['cm'])}

**Confusion matrix, class-weighted logistic regression** (class weights inversely proportional to class
frequency, `class_weight="balanced"`)

{cm_md(w['cm'])}

**Hand check.** Precision = TP / (TP + FP), recall = TP / (TP + FN) and F1 = 2 x precision x recall /
(precision + recall) were computed in code from the confusion-matrix cells and asserted to equal the library
values (`precision_score`, `recall_score`, `f1_score`) to within 1e-12, for both models.

**Class prediction versus predicted probability.** The model outputs a probability of cancellation; the class
is only that probability cut at the threshold 0.5. A high-risk order can be given a probability well below
0.5 and still be predicted "not cancelled". The table shows the five test orders with the highest probability
under the default model.

{five_md}

Class weights make a missed cancellation cost more during training, so the weighted model flags
{w['flagged']} orders against {d['flagged']} for the default model, and its probabilities are shifted upwards
(they are no longer calibrated estimates of the true cancellation rate).
""")
# --- write report (keep this block at the bottom) ---
with open("reports/partB_cancel_risk.md", "w", encoding="utf-8") as f:
    f.write("\n".join(report))
print("Report updated.")