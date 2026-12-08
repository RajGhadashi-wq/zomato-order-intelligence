import joblib
import json
import os
import shap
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
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import make_scorer
from sklearn.model_selection import cross_validate, GridSearchCV, cross_val_predict
from xgboost import XGBClassifier
from sklearn.tree import DecisionTreeClassifier, export_text
from src.experiment_log import file_sha256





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

# ---------------- Task 12: imbalance approaches inside cross-validation ----------------


skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)    # the same folds for every approach
scoring = {
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": "recall",
    "f1": make_scorer(f1_score, zero_division=0),
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
}
neg_pos = float((y_train == 0).sum() / (y_train == 1).sum())        # negative-to-positive ratio, training labels
print(f"negative-to-positive ratio (scale_pos_weight): {neg_pos:.3f}")

approaches = {
    "(a) Logistic regression, default": ImbPipeline(
        make_steps(freq_counts, True) + [("model", LogisticRegression(max_iter=2000))]),
    "(b) Logistic regression, class weights": ImbPipeline(
        make_steps(freq_counts, True) + [("model", LogisticRegression(max_iter=2000, class_weight="balanced"))]),
    "(c) Logistic regression + SMOTE": ImbPipeline(
        make_steps(freq_counts, True) + [("smote", SMOTE(random_state=42)),
                                         ("model", LogisticRegression(max_iter=2000))]),
    "(d) Random forest, class weights": ImbPipeline(
        make_steps(freq_counts, False) + [("model", RandomForestClassifier(
            n_estimators=200, min_samples_leaf=5, class_weight="balanced", n_jobs=-1, random_state=42))]),
    "(e) XGBoost, scale_pos_weight": ImbPipeline(
        make_steps(freq_counts, False) + [("model", XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=neg_pos, eval_metric="logloss", random_state=42, n_jobs=-1))]),
}
print("SMOTE pipeline steps:", [name for name, _ in approaches["(c) Logistic regression + SMOTE"].steps])

# proof that oversampling touches only the training part of a fold
tr_i, va_i = next(iter(skf.split(X_train, y_train)))
fold_pre = Pipeline(make_steps(freq_counts, True))
Xf = np.asarray(fold_pre.fit_transform(X_train.iloc[tr_i]))
_, y_res = SMOTE(random_state=42).fit_resample(Xf, y_train.iloc[tr_i])
before = {int(k): int(v) for k, v in y_train.iloc[tr_i].value_counts().sort_index().items()}
after = {int(k): int(v) for k, v in pd.Series(y_res).value_counts().sort_index().items()}
val_counts = {int(k): int(v) for k, v in y_train.iloc[va_i].value_counts().sort_index().items()}
print("fold 1 training part before SMOTE:", before, "| after SMOTE:", after,
      "| validation part (never oversampled):", val_counts)

rows = {}
for name, pipe in approaches.items():
    cvr = cross_validate(pipe, X_train, y_train, cv=skf, scoring=scoring)
    rows[name] = {m: float(cvr[f"test_{m}"].mean()) for m in scoring}
    rows[name]["pr_auc_std"] = float(cvr["test_pr_auc"].std())
    print(f"{name}: precision {rows[name]['precision']:.4f} recall {rows[name]['recall']:.4f} "
          f"F1 {rows[name]['f1']:.4f} PR-AUC {rows[name]['pr_auc']:.4f} "
          f"(std {rows[name]['pr_auc_std']:.4f}) ROC-AUC {rows[name]['roc_auc']:.4f}")

ranked = sorted(rows, key=lambda n: rows[n]["pr_auc"], reverse=True)
best_name, second_name = ranked[0], ranked[1]
gap = rows[best_name]["pr_auc"] - rows[second_name]["pr_auc"]
fold_std = rows[best_name]["pr_auc_std"]
near_tie = gap <= fold_std
print(f"best by mean PR-AUC: {best_name} | runner-up: {second_name} | gap {gap:.4f} | fold std {fold_std:.4f}")
print("near-tie:", near_tie)

cmp_md = ("| Approach | Precision | Recall | F1 | PR-AUC | PR-AUC std across folds | ROC-AUC |\n"
          "|---|---|---|---|---|---|---|\n" + "\n".join(
              f"| {n} | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} | {r['pr_auc']:.4f} | "
              f"{r['pr_auc_std']:.4f} | {r['roc_auc']:.4f} |" for n, r in rows.items()))
tie_text = (f"The gap between the two best means ({gap:.4f}) is no larger than one fold standard deviation "
            f"({fold_std:.4f}), so this is a near-tie: the ranking could change with a different split. "
            "The best approach is still chosen by the stated criterion." if near_tie else
            f"The best mean leads the runner-up by {gap:.4f}, more than one fold standard deviation ({fold_std:.4f}).")

report.append(f"""## Task 12: Resampling inside the validation loop

Five approaches were compared with stratified 5-fold cross-validation on the training set (`shuffle=True`,
`random_state=42`, the same folds for every approach). The test set is not used. The metrics are means over
the five validation folds, at the default 0.5 threshold for precision, recall and F1.

{cmp_md}

- (a) logistic regression with default settings; (b) `class_weight="balanced"`; (c) SMOTE oversampling in an
  `imblearn.pipeline.Pipeline`; (d) a random forest (200 trees, min_samples_leaf 5) with balanced class weights;
  (e) XGBoost (300 trees, depth 3, learning rate 0.05) with `scale_pos_weight` = negative-to-positive ratio of
  the training labels ({neg_pos:.3f}). The forest and XGBoost settings are fixed and not tuned.
- **Oversampling runs only on training folds.** scikit-learn's own `Pipeline` rejects a sampler step, so
  approach (c) uses `imblearn.pipeline.Pipeline` with the steps feature builder, preprocessing, `SMOTE`, model.
  The sampler is applied only while fitting; the validation fold and the test set are never oversampled. In
  fold 1 the training part has {before} cases before SMOTE and {after} after it, while the validation part
  keeps its original {val_counts}.
- SMOTE interpolates between neighbours, so on one-hot columns it creates fractional dummy values; this is
  accepted here because the brief names SMOTE.

**Choice.** The best approach by mean cross-validated precision-recall AUC is **{best_name}**
({rows[best_name]['pr_auc']:.4f}, std {fold_std:.4f}). The runner-up is {second_name}
({rows[second_name]['pr_auc']:.4f}). {tie_text}

The precision-recall AUC of a no-skill classifier is the positive rate, 0.0654, so every value above that is real
skill. Accuracy would not separate these approaches, which is why the table uses the precision-recall AUC.
""")


# ---------------- Task 13: decision tree and pruning ----------------



def tree_pipe(**kw):
    return Pipeline(make_steps(freq_counts, False)
                    + [("model", DecisionTreeClassifier(criterion="gini", random_state=42, **kw))])


def pr_auc_of(model, X, y):
    return float(average_precision_score(y, model.predict_proba(X)[:, 1]))


# (a) fully grown tree: Gini criterion, no depth limit
full_tree = tree_pipe().fit(X_train, y_train)
full_train = pr_auc_of(full_tree, X_train, y_train)
full_test = pr_auc_of(full_tree, X_test, y_test)
full_depth = int(full_tree.named_steps["model"].get_depth())
full_leaves = int(full_tree.named_steps["model"].get_n_leaves())
print(f"full tree: depth {full_depth}, leaves {full_leaves} | PR-AUC train {full_train:.4f} test {full_test:.4f}")

# Gini impurity of the root node, by hand: 1 minus the sum of squared class proportions
p1 = float(y_train.mean())
gini_hand = 1 - ((1 - p1) ** 2 + p1 ** 2)
gini_lib = float(full_tree.named_steps["model"].tree_.impurity[0])
assert abs(gini_hand - gini_lib) < 1e-9, "hand-computed root Gini differs from the library"
print(f"root Gini by hand {gini_hand:.6f} | library {gini_lib:.6f} (equal within 1e-9)")

# (b) pruned tree: depth and leaf size chosen by 5-fold CV on the training set (same folds as task 12)
grid = {"model__max_depth": [2, 3, 4], "model__min_samples_leaf": [20, 50, 100, 200]}
gs = GridSearchCV(tree_pipe(), grid, cv=skf, scoring="average_precision")
gs.fit(X_train, y_train)                      # refit on the whole training set
pruned = gs.best_estimator_
pruned_params = {k.replace("model__", ""): int(v) for k, v in gs.best_params_.items()}
pr_train = pr_auc_of(pruned, X_train, y_train)
pr_test = pr_auc_of(pruned, X_test, y_test)
pr_depth = int(pruned.named_steps["model"].get_depth())
pr_leaves = int(pruned.named_steps["model"].get_n_leaves())
assert pr_depth <= 4
print(f"pruned tree {pruned_params}: depth {pr_depth}, leaves {pr_leaves} | CV PR-AUC {gs.best_score_:.4f}")
print(f"pruned tree PR-AUC train {pr_train:.4f} test {pr_test:.4f}")

gap_full = full_train - full_test
gap_pruned = pr_train - pr_test
print(f"train-test gap: full tree {gap_full:.4f} -> pruned tree {gap_pruned:.4f}")

feature_names = list(pruned.named_steps["prep"].get_feature_names_out())
rules = export_text(pruned.named_steps["model"], feature_names=feature_names, max_depth=4)
print(rules)

report.append(f"""## Task 13: Decision tree and pruning

Both trees use the Gini criterion, the full one-hot encoding and the same preprocessing pipeline as the other
models. The PR-AUC values on the test set are reporting figures only; the pruning settings were chosen by 5-fold
cross-validation on the training set (the same folds as task 12), never on the test set.

| Tree | Settings | Depth | Leaves | PR-AUC train | PR-AUC test | Train-test gap |
|---|---|---|---|---|---|---|
| Fully grown | no depth limit | {full_depth} | {full_leaves} | {full_train:.4f} | {full_test:.4f} | {gap_full:.4f} |
| Pruned | {pruned_params} | {pr_depth} | {pr_leaves} | {pr_train:.4f} | {pr_test:.4f} | {gap_pruned:.4f} |

The no-skill PR-AUC is the positive rate, 0.0656. Pruning changed the train-test gap from {gap_full:.4f} to
{gap_pruned:.4f}: the fully grown tree memorises the training orders (a train PR-AUC of {full_train:.4f}) and
does not carry that skill over to new orders, while the pruned tree keeps its two numbers close together.
The grid was max_depth in 2, 3, 4 and min_samples_leaf in 20, 50, 100, 200; the best setting reached a mean
cross-validated PR-AUC of {gs.best_score_:.4f}.

**Root node Gini impurity, by hand.** With a cancellation proportion of {p1:.6f} in the training set, the
impurity is 1 - ((1 - {p1:.6f})^2 + {p1:.6f}^2) = {gini_hand:.6f}. The library reports {gini_lib:.6f}, and the
script asserts that the two agree to within 1e-9.

**Rules of the pruned tree** (depth at most 4). The numeric features are standardised inside the pipeline, so
the thresholds are in standard deviations from the training mean, not in original units.
""")
report.append("```\n" + rules + "\n```\n")

# ---------------- Task 14: threshold chosen by business cost ----------------


COST_FN, COST_FP = 120.0, 15.0     # INR: a missed cancellation, an unnecessary confirmation call
chosen_pipe = approaches[best_name]    # the approach chosen in task 12
print("chosen model for the threshold:", best_name)


def cost_per_1000(y_true, proba, threshold):
    """Expected cost in INR per 1,000 orders, plus the confusion-matrix cells."""
    y = np.asarray(y_true)
    pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, pred, labels=[0, 1]).ravel())
    cost = 1000.0 * (COST_FN * fn + COST_FP * fp) / len(y)
    return cost, (tn, fp, fn, tp)


# out-of-fold probabilities on the training set (the same folds as task 12)
oof = cross_val_predict(chosen_pipe, X_train, y_train, cv=skf, method="predict_proba")[:, 1]
thresholds = np.round(np.arange(0.05, 0.9501, 0.01), 2)
assert len(thresholds) == 91 and thresholds[0] == 0.05 and thresholds[-1] == 0.95
sweep = [(float(t), cost_per_1000(y_train, oof, t)[0]) for t in thresholds]
t_star, cost_star = min(sweep, key=lambda r: r[1])      # ties: the lowest threshold wins
cost_by_t = {round(t, 2): c for t, c in sweep}
theory = COST_FP / (COST_FP + COST_FN)
print(f"out-of-fold sweep 0.05 to 0.95: best threshold {t_star:.2f} | cost {cost_star:.0f} INR per 1,000 orders")
print(f"out-of-fold cost at 0.50: {cost_by_t[0.5]:.0f} | theoretical threshold for a calibrated model: {theory:.3f}")

# apply the fixed threshold to the test set (once) and compare with 0.5
chosen_pipe.fit(X_train, y_train)
test_proba = chosen_pipe.predict_proba(X_test)[:, 1]
res = {}
for label, t in [("Chosen threshold", t_star), ("Default 0.5", 0.5)]:
    c, (tn, fp, fn, tp) = cost_per_1000(y_test, test_proba, t)
    res[label] = dict(t=t, cost=c, cm=(tn, fp, fn, tp), flagged=tp + fp,
                      precision=(tp / (tp + fp) if (tp + fp) else 0.0), recall=tp / (tp + fn))
    print(f"test, {label} ({t:.2f}): cost {c:.0f} | precision {res[label]['precision']:.4f} "
          f"recall {res[label]['recall']:.4f} | TN {tn} FP {fp} FN {fn} TP {tp} | flagged {tp + fp}")
nothing_cost = cost_per_1000(y_test, test_proba, 1.01)[0]     # flag nobody
flag_all_cost = cost_per_1000(y_test, test_proba, 0.0)[0]     # flag everybody
print(f"test, flag nobody: {nothing_cost:.0f} | flag everybody: {flag_all_cost:.0f} (INR per 1,000 orders)")

os.makedirs("models", exist_ok=True)
with open("models/cancel_threshold.json", "w", encoding="utf-8") as f:
    json.dump({"threshold": t_star, "cost_false_negative_inr": 120, "cost_false_positive_inr": 15,
               "chosen_model": best_name,
               "selected_on": "training out-of-fold probabilities, 5-fold, seed 42"}, f, indent=2)
with open("models/cancel_threshold.json", encoding="utf-8") as f:
    assert json.load(f)["threshold"] == t_star
print("saved models/cancel_threshold.json")

show = sorted(set([round(float(x), 2) for x in np.arange(0.05, 0.9501, 0.05)] + [round(t_star, 2)]))
sweep_md = "| Threshold | Expected cost (INR per 1,000 orders) |\n|---|---|\n" + "\n".join(
    f"| {t:.2f}{' (chosen)' if abs(t - t_star) < 1e-9 else ''} | {cost_by_t[t]:.0f} |" for t in show)
test_md = ("| Threshold | Cost (INR per 1,000 orders) | Precision | Recall | TN | FP | FN | TP | Orders flagged |\n"
           "|---|---|---|---|---|---|---|---|---|\n" + "\n".join(
               f"| {lab} ({r['t']:.2f}) | {r['cost']:.0f} | {r['precision']:.4f} | {r['recall']:.4f} | "
               f"{r['cm'][0]} | {r['cm'][1]} | {r['cm'][2]} | {r['cm'][3]} | {r['flagged']} |"
               for lab, r in res.items()))
saving = res["Default 0.5"]["cost"] - res["Chosen threshold"]["cost"]

report.append(f"""## Task 14: Threshold chosen by business cost

**Costs.** A cancellation that is not flagged (false negative) costs INR 120, a wasted rider dispatch. A flag on an
order that would have been completed (false positive) costs INR 15, a proactive confirmation call. The expected
cost is (120 x false negatives + 15 x false positives) / number of orders, scaled to INR per 1,000 orders.

**Chosen model:** {best_name}, the approach chosen in task 12.

**Selection on training data only.** Out-of-fold predicted probabilities were produced on the training set with the
same 5-fold stratified cross-validation as task 12 (seed 42). Thresholds from 0.05 to 0.95 in steps of 0.01 (91
values) were swept, and the threshold with the lowest expected cost was selected. Ties go to the lowest threshold.
The test set played no part in the choice.

{sweep_md}

The selected threshold is **{t_star:.2f}**, with an out-of-fold cost of {cost_star:.0f} INR per 1,000 orders
(at 0.50 the out-of-fold cost is {cost_by_t[0.5]:.0f}). For a model whose probabilities are well calibrated, the
cost-minimising threshold is 15 / (15 + 120) = {theory:.3f}, because it pays to flag an order as soon as its
cancellation probability exceeds the cost ratio. The selected value is the practical version of that rule for
this model. The threshold is saved in `models/cancel_threshold.json`.

**Test set, fixed threshold (single evaluation).**

{test_md}

For reference on the test set: flagging nobody costs {nothing_cost:.0f} and flagging every order costs
{flag_all_cost:.0f} INR per 1,000 orders. The chosen threshold saves {saving:.0f} INR per 1,000 orders compared
with the default 0.5. At 0.5 the model flags almost nothing and so is hardly better than flagging nobody,
because a rare event seldom reaches a probability of 0.5; a lower threshold trades many cheap false alarms for
fewer expensive misses, which is what the cost ratio asks for.
""")

# ---------------- Task 15: SHAP explanations ----------------


# the tree-based model among the candidates: approach (e), XGBoost, fitted on the whole training set
xgb_pipe = approaches["(e) XGBoost, scale_pos_weight"]
xgb_pipe.fit(X_train, y_train)
xgb_model = xgb_pipe.named_steps["model"]
built = xgb_pipe.named_steps["build_features"].transform(X_test)          # feature table before encoding
Xt_test = np.asarray(xgb_pipe.named_steps["prep"].transform(built), dtype=float)
feat_names = list(xgb_pipe.named_steps["prep"].get_feature_names_out())

explainer = shap.TreeExplainer(xgb_model)
sv = explainer.shap_values(Xt_test, check_additivity=False)     # we assert additivity ourselves below
if isinstance(sv, list):
    sv = sv[-1]
sv = np.asarray(sv, dtype=float)
assert sv.shape == (len(X_test), len(feat_names)), sv.shape
base_value = float(np.ravel(explainer.expected_value)[-1])
margin = np.asarray(xgb_model.predict(Xt_test, output_margin=True), dtype=float)   # raw log-odds output
risk = xgb_model.predict_proba(Xt_test)[:, 1]


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


# global importance: mean absolute SHAP value over the test set
mean_abs = pd.Series(np.abs(sv).mean(axis=0), index=feat_names).sort_values(ascending=False)
top5_shap = mean_abs.head(5)
print("SHAP global importance, top 5 (mean absolute SHAP, log-odds units, test set):")
print(top5_shap.round(4))
print(f"base value (log-odds) {base_value:.4f} = average risk score {sigmoid(base_value):.4f}")


def describe(name, i):
    """Readable description of a feature for one test order, using the value before encoding."""
    if name.startswith("num__"):
        col = name[5:]
        v = built.iloc[i][col]
        return f"{col} = " + ("missing (imputed)" if pd.isna(v) else f"{float(v):.2f}")
    for c in CATEGORICAL:
        prefix = f"cat__{c}_"
        if name.startswith(prefix):
            level = name[len(prefix):]
            return f"{c} {'is' if built.iloc[i][c] == level else 'is not'} {level}"
    return name


med = float(np.median(risk))
picks = [("Highest predicted risk", int(np.argmax(risk))),
         ("Near the median predicted risk", int(np.argmin(np.abs(risk - med)))),
         ("Lowest predicted risk", int(np.argmin(risk)))]

order_md, sentences = [], []
for label, i in picks:
    oid = int(test["order_id"].iloc[i])
    actual = int(y_test.iloc[i])
    total = base_value + float(sv[i].sum())
    diff = abs(total - float(margin[i]))
    assert diff < 1e-4, f"SHAP additivity failed for order {oid}: difference {diff}"
    idx = np.argsort(-np.abs(sv[i]))[:3]
    contribs = [(feat_names[j], float(sv[i, j])) for j in idx]
    print(f"{label}: order {oid} (actual {actual}) | risk score {risk[i]:.4f} | margin {margin[i]:.4f} | "
          f"base {base_value:.4f} + sum of SHAP {sv[i].sum():.4f} = {total:.4f} | difference {diff:.2e}")
    for n, c in contribs:
        print(f"    {c:+.4f}  {describe(n, i)}")

    ups = [f"{describe(n, i)} ({c:+.3f})" for n, c in contribs if c > 0]
    downs = [f"{describe(n, i)} ({c:+.3f})" for n, c in contribs if c < 0]
    up_part = "pushed up by " + "; ".join(ups) if ups else "not pushed up by any of its three biggest factors"
    down_part = "held down by " + "; ".join(downs) if downs else "not held down by any of its three biggest factors"
    sentence = (f"Order {oid} gets a risk score of {risk[i]:.2f} (an average order gets {sigmoid(base_value):.2f}): "
                f"it is {up_part}, and {down_part}.")
    sentences.append(sentence)
    contrib_md = "\n".join(f"  - {describe(n, i)}: SHAP {c:+.4f}" for n, c in contribs)
    order_md.append(
        f"**{label}: order {oid}** (actual outcome: {'cancelled' if actual == 1 else 'not cancelled'}; "
        f"risk score {risk[i]:.4f})\n\n"
        f"- Base value {base_value:.4f}; sum of the SHAP values {sv[i].sum():+.4f}; base value plus sum "
        f"{total:.4f}; raw margin {margin[i]:.4f}; absolute difference {diff:.2e} (asserted below 1e-4).\n"
        f"- Top three contributions to the log-odds:\n{contrib_md}\n\n"
        f"> {sentence}\n")

top5_md = "| Rank | Feature | Mean absolute SHAP value |\n|---|---|---|\n" + "\n".join(
    f"| {r} | `{n}` | {v:.4f} |" for r, (n, v) in enumerate(top5_shap.items(), start=1))

report.append(f"""## Task 15: Explanation with SHAP

**Model explained.** The tree-based candidate is the XGBoost model of task 12 (approach e: 300 trees, depth 3,
`scale_pos_weight` {neg_pos:.3f}). It was not the best approach by cross-validated PR-AUC (the best was
{best_name}), so it was fitted again on the whole training set for this task. SHAP values come from
`shap.TreeExplainer` and are computed for the {len(X_test)} test orders. They are in log-odds units: a positive
value pushes the model's cancellation score up, a negative value pushes it down. Because of the class weighting,
the model's scores are inflated compared with the true cancellation rate, so they are reported as risk scores
and are not calibrated probabilities.

**Global importance: the five features with the highest mean absolute SHAP value (test set)**

{top5_md}

**Three test orders** (the highest predicted risk, one near the median, the lowest). For XGBoost the raw output
is the log-odds margin, not the probability, so the additivity check compares base value plus the sum of the
SHAP values with `predict(X, output_margin=True)`.

{chr(10).join(order_md)}
""")

# ---------------- Task 16: save the final cancellation pipeline ----------------


# The chosen approach (task 12) was fitted on the whole training set in task 14. A sampler step (if SMOTE had
# been chosen) only acts during fit, so it is left out of the saved pipeline.
final_cancel = Pipeline([(n, s) for n, s in chosen_pipe.steps if n != "smote"])
assert final_cancel.steps[0][0] == "build_features" and final_cancel.steps[0][1].func is build_features

CANCEL_PATH = "models/cancel_pipeline.joblib"
joblib.dump(final_cancel, CANCEL_PATH, compress=3)
cancel_size_mb = os.path.getsize(CANCEL_PATH) / (1024 * 1024)
cancel_hash = file_sha256(CANCEL_PATH)
assert cancel_size_mb < 25, "model file is 25 MB or larger"
print(f"saved {CANCEL_PATH} | size {cancel_size_mb:.3f} MB | SHA-256 {cancel_hash}")

# reload the saved file and check it against the in-memory pipeline on five test rows with no missing value
loaded = joblib.load(CANCEL_PATH)
with open("models/cancel_threshold.json", encoding="utf-8") as f:
    thr = float(json.load(f)["threshold"])
five_rows = test.dropna().head(5)
p_loaded = loaded.predict_proba(five_rows.drop(columns=[TARGET]))[:, 1]
p_orig = chosen_pipe.predict_proba(five_rows.drop(columns=[TARGET]))[:, 1]
assert np.allclose(p_loaded, p_orig, atol=1e-9) and not np.isnan(p_loaded).any()
print("reloaded pipeline, five test rows | probability:", np.round(p_loaded, 4).tolist(),
      "| flagged at threshold", thr, ":", (p_loaded >= thr).astype(int).tolist(),
      "| actual:", five_rows[TARGET].tolist())

# the saved pipeline and the saved threshold must reproduce the task 14 test result
proba_final = loaded.predict_proba(X_test)[:, 1]
cost_final = cost_per_1000(y_test, proba_final, thr)[0]
assert abs(cost_final - res["Chosen threshold"]["cost"]) < 1e-6, "saved pipeline does not reproduce the task 14 cost"
final_pr = float(average_precision_score(y_test, proba_final))
final_roc = float(roc_auc_score(y_test, proba_final))
pos_rate = float(y_test.mean())
gate_ok = final_pr >= 2 * pos_rate
print(f"saved pipeline reproduces the task 14 test cost: {cost_final:.0f} INR per 1,000 orders")
print(f"final test PR-AUC {final_pr:.4f} | ROC-AUC {final_roc:.4f} | "
      f"at least twice the positive rate ({2 * pos_rate:.4f}): {gate_ok}")

ch = res["Chosen threshold"]
report.append(f"""## Task 16: Saved pipeline and threshold

The final cancellation pipeline is the approach chosen in task 12 ({best_name}), fitted on the whole training
set: the feature builder, imputation, scaling, one-hot encoding with `drop="first"`, and the model. It is saved
with `joblib.dump(final_cancel, "models/cancel_pipeline.joblib", compress=3)`.

| Item | Value |
|---|---|
| Pipeline file | `models/cancel_pipeline.joblib` |
| Size | {cancel_size_mb:.3f} MB (limit 25 MB) |
| SHA-256 | `{cancel_hash}` |
| Steps | {", ".join(n for n, _ in final_cancel.steps)} |
| First step | `build_features`, wrapped in `FunctionTransformer(build_features, kw_args={{"freq_counts": ...}})`, as in Stage 1 task 2 |
| Threshold file | `models/cancel_threshold.json` |
| Saved threshold | {thr:.2f} (chosen on training out-of-fold probabilities by expected cost) |

The saved file was loaded again and predicted five test rows with no missing value; its probabilities equal those
of the in-memory pipeline to within 1e-9. The reloaded pipeline with the saved threshold also reproduces the task 14
test result exactly ({cost_final:.0f} INR per 1,000 orders).

**Final model on the test set** (reporting figures; nothing was chosen from them)

| Metric | Value |
|---|---|
| Precision-recall AUC | {final_pr:.4f} (no-skill value {pos_rate:.4f}; twice the positive rate is {2 * pos_rate:.4f}) |
| ROC-AUC | {final_roc:.4f} |
| Cost at the saved threshold {thr:.2f} | {ch['cost']:.0f} INR per 1,000 orders (flag nobody: {nothing_cost:.0f}; default 0.5: {res['Default 0.5']['cost']:.0f}) |
| Precision and recall at the saved threshold | {ch['precision']:.4f} and {ch['recall']:.4f} |
| Orders flagged | {ch['flagged']} of {len(y_test)} |

The precision-recall AUC is {"at least" if gate_ok else "below"} twice the positive rate. The serving feature
list in Part E follows the leakage register of task 10.

A model file is a pickle and can run arbitrary code when loaded, so a model file from an untrusted source must
never be loaded.
""")

# --- write report (keep this block at the bottom) ---
with open("reports/partB_cancel_risk.md", "w", encoding="utf-8") as f:
    f.write("\n".join(report))
print("Report updated.")