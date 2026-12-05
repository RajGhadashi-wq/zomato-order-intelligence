import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split, RandomizedSearchCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline

from src.experiment_log import file_sha256, log_run, LOG_PATH
from src.features import make_steps, NUMERIC, CATEGORICAL, build_features
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score
from xgboost import XGBRegressor
import json
from scipy.stats import loguniform, randint, uniform
import os

import joblib








TARGET = "delivery_time_min"
train = pd.read_csv("data/train.csv")      # missing values kept; pipelines impute
test = pd.read_csv("data/test.csv")
X_train, y_train = train.drop(columns=[TARGET]), train[TARGET]
X_test, y_test = test.drop(columns=[TARGET]), test[TARGET]
report = []

# ---------------- Task 1: problem framing and baseline ----------------
baseline_pred = float(y_train.mean())
baseline_rmse = float(np.sqrt(np.mean((y_test - baseline_pred) ** 2)))
target_rmse = 0.7 * baseline_rmse
print(f"train rows {len(train)} | test rows {len(test)}")
print(f"baseline prediction (train mean): {baseline_pred:.3f} min")
print(f"baseline test RMSE: {baseline_rmse:.3f} | success target (30% lower): {target_rmse:.3f}")

report.append(f"""# Part B, Stage 1: delivery-time (ETA) regression model

## Task 1: Problem framing

- **Business question:** show customers a delivery time they can trust.
- **Target:** `delivery_time_min`, minutes from order to delivery.
- **Problem type:** supervised regression.
- **Success metric:** RMSE in minutes (it penalises large misses, which hurt trust most).
- **Baseline:** predict the training-set mean ({baseline_pred:.3f} min) for every order.
- **Baseline test RMSE:** {baseline_rmse:.3f} min (a reporting figure only, never used for any choice).
- **Success criterion:** the final model must reduce test RMSE by at least 30 percent relative to the
  baseline, that is to {target_rmse:.3f} min or lower.
- **Data:** `data/train.csv` ({len(train)} rows) and `data/test.csv` ({len(test)} rows) from Part A.
  Missing values are imputed inside the pipelines, so imputation is learned on training data only.
""")

# ---------------- Task 2: features, pipeline, leakage register ----------------
freq_counts = train["restaurant_id"].value_counts().to_dict()   # computed once, training set only

linear_pre = Pipeline(make_steps(freq_counts, drop_first=True))
Xt = np.asarray(linear_pre.fit_transform(X_train))
design = np.column_stack([np.ones(len(Xt)), Xt])                # intercept + dummies
rank = int(np.linalg.matrix_rank(design))
print("linear design matrix columns (X.shape[1]):", Xt.shape[1])
print("rank of [1, X]:", rank, "| X.shape[1] + 1 =", Xt.shape[1] + 1)
assert rank == Xt.shape[1] + 1, "design matrix is not full column rank"

tree_pre = Pipeline(make_steps(freq_counts, drop_first=False))
n_tree = np.asarray(tree_pre.fit_transform(X_train)).shape[1]
print("tree feature matrix columns (full one-hot):", n_tree)

register = [
    ("order_id", "excluded", "identifier with no signal; a model could memorise it"),
    ("customer_id", "excluded", "identifier; customer-level behaviour is not part of the ETA model"),
    ("restaurant_id", "replaced", "not used raw; replaced by the training-set order count (`restaurant_freq`) and the merged restaurant attributes"),
    ("order_ts", "replaced", "replaced by `hour`, its sine and cosine, and the peak-hour flag (19 to 21)"),
    ("city", "kept", "known when the order is placed"),
    ("items", "kept", "known when the order is placed"),
    ("order_value_inr", "kept", "known at checkout"),
    ("distance_km", "kept", "known when the order is placed"),
    ("prep_time_min", "kept", "the estimate is shown after the restaurant accepts the order, when its preparation time is known"),
    ("rider_load", "kept", "the estimate is shown after a rider is assigned, when the rider's current load is known"),
    ("weather", "kept", "known when the order is placed"),
    ("payment_mode", "kept", "chosen at checkout"),
    ("promo_used", "kept", "known at checkout"),
    ("delivery_time_min", "target", "the quantity being predicted"),
    ("cancelled", "excluded", "an outcome, known only after the order ends; using it would be leakage"),
    ("refund_issued", "excluded", "recorded after the outcome, and almost fully determined by `cancelled`; leakage"),
    ("is_value_outlier", "excluded", "analysis flag created in Part A from order value, not an order-time input"),
]
reg_md = "| Column | Decision | Reason |\n|---|---|---|\n" + "\n".join(f"| {c} | {d} | {r} |" for c, d, r in register)

report.append(f"""## Task 2: Features, pipeline and leakage register

`build_features(df, freq_counts)` in `src/features.py` is the first step of the saved pipeline. It
(a) joins `restaurants.csv` on `restaurant_id`, (b) extracts `hour` from `order_ts` and a peak-hour flag
(19 to 21 inclusive), (c) encodes the hour cyclically with sine and cosine, (d) frequency-encodes
`restaurant_id` using `freq_counts`, and (e) adds an interaction feature (`dist_x_rain`, distance times a
rain indicator) and a binned feature (`dist_bin`: 0-2, 2-5, 5-10, 10+ km).

`freq_counts` is a dictionary {{restaurant_id: number of training orders}} computed once from the training
set. The counts live inside the fitted step, so training and serving use the same numbers, and a
restaurant that was not in the training set gets 0.

A column transformer follows this step inside one scikit-learn pipeline: median imputation and scaling for
the numeric features, most-frequent imputation and one-hot encoding for the categorical features (unknown
categories ignored). Everything is fitted on training data only. The linear-family models use
`OneHotEncoder(drop="first")`; tree models keep the full one-hot encoding.

**Design matrix check (linear family):** the matrix has {Xt.shape[1]} columns, and the rank of the matrix
with an intercept column added is {rank}, which equals {Xt.shape[1]} + 1, so it has full column rank. The
tree-model matrix has {n_tree} columns.

### Leakage register

{reg_md}

`prep_time_min` and `rider_load` are kept because the ETA is shown after the restaurant accepts the order
and a rider is assigned, so both values exist at that moment. The serving feature list in Part E follows
this register.
""")

# ---------------- Task 3: linear regression and k-NN ----------------
DATA_VERSION = file_sha256("data/train.csv")
cv = KFold(n_splits=5, shuffle=True, random_state=42)

# one fixed 80/20 validation split of the training set, reused by every run in this stage
tr_idx, va_idx = train_test_split(np.arange(len(train)), test_size=0.2, random_state=42)
X_tr, y_tr = X_train.iloc[tr_idx], y_train.iloc[tr_idx]
X_va, y_va = X_train.iloc[va_idx], y_train.iloc[va_idx]


def evaluate(run_id, model_name, estimator, params, notes=""):
    """5-fold CV RMSE on the training set plus RMSE on the validation split; logs the run."""
    pipe = Pipeline(make_steps(freq_counts, drop_first=True) + [("model", estimator)])
    scores = -cross_val_score(pipe, X_train, y_train, cv=cv, scoring="neg_root_mean_squared_error")
    pipe.fit(X_tr, y_tr)
    val = float(np.sqrt(np.mean((y_va - pipe.predict(X_va)) ** 2)))
    log_run(run_id, model_name, DATA_VERSION, params, float(scores.mean()), float(scores.std()), val, notes)
    return float(scores.mean()), float(scores.std()), val


lin_mean, lin_std, lin_val = evaluate("linear", "LinearRegression", LinearRegression(), {}, "task 3")
print(f"linear regression: CV RMSE {lin_mean:.4f} (std {lin_std:.4f})")

knn_rows = {}
for k in range(3, 32, 2):
    knn_rows[k] = evaluate(f"knn_k{k}", "KNeighborsRegressor",
                           KNeighborsRegressor(n_neighbors=k), {"n_neighbors": k}, "task 3")
best_k = min(knn_rows, key=lambda k: knn_rows[k][0])
print("k  | mean CV RMSE | std")
for k, (m, s, _) in knn_rows.items():
    print(f"{k:<3}| {m:.4f}       | {s:.4f}")
print("chosen k:", best_k, "| CV RMSE", round(knn_rows[best_k][0], 4))

# linear coefficients: fit on the full training set, then rank by absolute value
lin = Pipeline(make_steps(freq_counts, drop_first=True) + [("model", LinearRegression())])
lin.fit(X_train, y_train)
prep = lin.named_steps["prep"]
coefs = pd.Series(lin.named_steps["model"].coef_, index=prep.get_feature_names_out())
top3 = coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(3)
cat_enc = prep.named_transformers_["cat"].named_steps["oh"]
baseline_cats = {c: cat_enc.categories_[i][0] for i, c in enumerate(CATEGORICAL)}
print("baseline categories:", baseline_cats)
print(top3)


def explain(name, coef):
    direction = "longer" if coef > 0 else "shorter"
    if name.startswith("num__"):
        return (f"numeric features are scaled, so one standard deviation more of `{name[5:]}` changes the "
                f"estimate by {abs(coef):.2f} minutes ({direction}), other features held fixed")
    for c in CATEGORICAL:
        prefix = f"cat__{c}_"
        if name.startswith(prefix):
            return (f"orders with {c} = {name[len(prefix):]} are estimated {abs(coef):.2f} minutes {direction} "
                    f"than the baseline category ({c} = {baseline_cats[c]}), other features held fixed")
    return ""


knn_md = "| k | mean CV RMSE | std across folds |\n|---|---|---|\n" + "\n".join(
    f"| {k} | {m:.4f} | {s:.4f} |" for k, (m, s, _) in knn_rows.items())
coef_md = "\n".join(f"- `{n}` = {c:+.3f}: {explain(n, c)}." for n, c in top3.items())

report.append(f"""## Task 3: Linear regression and k-nearest neighbours

Both models are the full pipeline of task 2 (feature builder, imputation, scaling, one-hot encoding) plus the
regressor, evaluated with 5-fold cross-validation on the training set (shuffled, seed 42). The test set is
not used. The restaurant frequency counts are computed once on the whole training set, which the brief
accepts; they use no target values.

**Linear regression:** mean CV RMSE {lin_mean:.4f} min (std {lin_std:.4f}).

**k-nearest neighbours** (scaled features, odd k from 3 to 31):

{knn_md}

Chosen k = {best_k}, the value with the lowest mean cross-validated RMSE ({knn_rows[best_k][0]:.4f} min).

**Three largest linear coefficients (by absolute value).** Numeric features are standardised, so their
coefficients are minutes per one standard deviation. A one-hot dummy coefficient is a difference from the
baseline category (baseline categories: {baseline_cats}), not an absolute effect.

{coef_md}
""")

# ---------------- Task 4: regularisation ----------------
ridge_grid = {"model__alpha": np.logspace(-3, 3, 13)}
lasso_grid = {"model__alpha": np.logspace(-4, 1, 11)}
enet_grid = {"model__alpha": np.logspace(-4, 1, 11), "model__l1_ratio": [0.2, 0.5, 0.8]}

reg_results = {}
for run_id, name, est, grid in [
    ("ridge", "Ridge", Ridge(), ridge_grid),
    ("lasso", "Lasso", Lasso(max_iter=20000), lasso_grid),
    ("elasticnet", "ElasticNet", ElasticNet(max_iter=20000), enet_grid),
]:
    pipe = Pipeline(make_steps(freq_counts, drop_first=True) + [("model", est)])
    gs = GridSearchCV(pipe, grid, cv=cv, scoring="neg_root_mean_squared_error")
    gs.fit(X_train, y_train)
    best = {k.replace("model__", ""): float(v) for k, v in gs.best_params_.items()}
    m, s, v = evaluate(run_id, name, est.set_params(**best), best, "task 4, tuned by 5-fold CV")
    reg_results[run_id] = (best, m, s)
    edge = best["alpha"] in (grid["model__alpha"][0], grid["model__alpha"][-1])
    print(f"{name}: best {best} | CV RMSE {m:.4f} (std {s:.4f})"
          + ("  <-- best value is at the edge of the grid" if edge else ""))

# fit the chosen Lasso and Ridge on the full training set and look at the coefficients
fitted = {}
for run_id, est in [("lasso", Lasso(max_iter=20000)), ("ridge", Ridge())]:
    p = Pipeline(make_steps(freq_counts, drop_first=True)
                 + [("model", est.set_params(alpha=reg_results[run_id][0]["alpha"]))])
    p.fit(X_train, y_train)
    fitted[run_id] = (p.named_steps["prep"].get_feature_names_out(), p.named_steps["model"].coef_)

names, lasso_coef = fitted["lasso"]
zero_feats = [n for n, c in zip(names, lasso_coef) if c == 0]
ridge_zero = int(np.sum(fitted["ridge"][1] == 0))
print("Lasso coefficients exactly zero:", len(zero_feats), "of", len(names))
print(zero_feats)
print("Ridge coefficients exactly zero:", ridge_zero)

reg_md = "| Model | Chosen strength | Mean CV RMSE | Std across folds |\n|---|---|---|---|\n" + "\n".join(
    f"| {n} | {reg_results[r][0]} | {reg_results[r][1]:.4f} | {reg_results[r][2]:.4f} |"
    for r, n in [("ridge", "Ridge"), ("lasso", "Lasso"), ("elasticnet", "ElasticNet")])
zero_md = "\n".join(f"- `{n}`" for n in zero_feats) if zero_feats else "- none"

report.append(f"""## Task 4: Regularisation

Penalty strengths were chosen by 5-fold cross-validation (the same folds as task 3) on the training set,
from a logarithmic grid: Ridge alpha 1e-3 to 1e3 (13 values), Lasso alpha 1e-4 to 1e1 (11 values), and
ElasticNet alpha 1e-4 to 1e1 (11 values) with l1_ratio 0.2, 0.5 and 0.8. The test set is not used.

{reg_md}

**Coefficients that Lasso sets exactly to zero:** {len(zero_feats)} of {len(names)}. Ridge sets {ridge_zero}.

{zero_md}

A zeroed numeric feature is not used by the model. A zeroed dummy means that category is no different from
its baseline category.

**Why Lasso can reach exactly zero and Ridge cannot.** Lasso adds the sum of the absolute coefficient values
to the loss. That penalty has a sharp corner at zero, so the best solution can sit exactly on zero when a
feature adds little beyond the others. Ridge adds the sum of squared coefficients. Its pull gets weaker as a
coefficient gets smaller, so the coefficients shrink towards zero without ever reaching it.
""")

# ---------------- Task 5: tree ensembles ----------------

# tree preprocessing (full one-hot) fitted on the 80 percent ETA training part only
tree_prep = Pipeline(make_steps(freq_counts, drop_first=False))
Xtr_t = np.asarray(tree_prep.fit_transform(X_tr))
Xva_t = np.asarray(tree_prep.transform(X_va))
feat_names = tree_prep.steps[-1][1].get_feature_names_out()

# random forest with out-of-bag scoring
rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, oob_score=True,
                           n_jobs=-1, random_state=42)
rf.fit(Xtr_t, y_tr)
rf_pred = rf.predict(Xva_t)
rf_oob_r2 = float(rf.oob_score_)
rf_val_r2 = float(r2_score(y_va, rf_pred))
rf_val_rmse = float(np.sqrt(np.mean((y_va - rf_pred) ** 2)))
print(f"Random forest: OOB R2 {rf_oob_r2:.4f} | validation R2 {rf_val_r2:.4f} | validation RMSE {rf_val_rmse:.4f}")

# XGBoost with early stopping on the same validation split
xgb_es = XGBRegressor(n_estimators=1000, learning_rate=0.05, max_depth=4, subsample=0.8,
                      colsample_bytree=0.8, early_stopping_rounds=30, eval_metric="rmse",
                      random_state=42, n_jobs=-1)
xgb_es.fit(Xtr_t, y_tr, eval_set=[(Xva_t, y_va)], verbose=False)
best_iter = int(xgb_es.best_iteration)
xgb_pred = xgb_es.predict(Xva_t, iteration_range=(0, best_iter + 1))
xgb_val_r2 = float(r2_score(y_va, xgb_pred))
xgb_val_rmse = float(np.sqrt(np.mean((y_va - xgb_pred) ** 2)))
print(f"XGBoost: best iteration {best_iter} | validation R2 {xgb_val_r2:.4f} | validation RMSE {xgb_val_rmse:.4f}")
if best_iter + 1 >= 1000:
    print("WARNING: early stopping never triggered, raise n_estimators")

# top five features of the forest: impurity-based and permutation importance (validation split)
imp_impurity = pd.Series(rf.feature_importances_, index=feat_names).sort_values(ascending=False).head(5)
perm = permutation_importance(rf, Xva_t, y_va, n_repeats=5, random_state=42, n_jobs=-1)
imp_perm = pd.Series(perm.importances_mean, index=feat_names).sort_values(ascending=False).head(5)
print("impurity importance top 5:\n", imp_impurity.round(4))
print("permutation importance top 5:\n", imp_perm.round(4))


# cross-validated runs for the experiment log (no early stopping inside cross-validation)
def evaluate_tree(run_id, model_name, estimator, params, notes=""):
    pipe = Pipeline(make_steps(freq_counts, drop_first=False) + [("model", estimator)])
    scores = -cross_val_score(pipe, X_train, y_train, cv=cv, scoring="neg_root_mean_squared_error")
    pipe.fit(X_tr, y_tr)
    val = float(np.sqrt(np.mean((y_va - pipe.predict(X_va)) ** 2)))
    log_run(run_id, model_name, DATA_VERSION, params, float(scores.mean()), float(scores.std()), val, notes)
    return float(scores.mean()), float(scores.std()), val


rf_params = {"n_estimators": 200, "min_samples_leaf": 5}
xgb_params = {"n_estimators": best_iter + 1, "learning_rate": 0.05, "max_depth": 4,
              "subsample": 0.8, "colsample_bytree": 0.8}
rf_cv = evaluate_tree("rf_default", "RandomForestRegressor",
                      RandomForestRegressor(**rf_params, n_jobs=-1, random_state=42), rf_params, "task 5")
xgb_cv = evaluate_tree("xgb_early_stop", "XGBRegressor",
                       XGBRegressor(**xgb_params, random_state=42, n_jobs=-1), xgb_params,
                       "task 5; n_estimators = best iteration + 1 from early stopping on the validation split")
print(f"random forest CV RMSE {rf_cv[0]:.4f} (std {rf_cv[1]:.4f}) | XGBoost CV RMSE {xgb_cv[0]:.4f} (std {xgb_cv[1]:.4f})")


def imp_md(series):
    return "| Feature | Importance |\n|---|---|\n" + "\n".join(f"| {n} | {v:.4f} |" for n, v in series.items())


report.append(f"""## Task 5: Tree ensembles

The ETA validation split is the one fixed 80/20 random split of the training set (seed 42) defined in task 3
and reused by every run. The tree models use the full one-hot encoding. The test set is not used.

| Model | Setting | Result |
|---|---|---|
| Random forest | 200 trees, min_samples_leaf 5, out-of-bag scoring on the 80 percent part | OOB R-squared {rf_oob_r2:.4f}; validation R-squared {rf_val_r2:.4f}; validation RMSE {rf_val_rmse:.4f} |
| XGBoost | learning rate 0.05, depth 4, early stopping (patience 30) on the validation split | best iteration {best_iter}; validation R-squared {xgb_val_r2:.4f}; validation RMSE {xgb_val_rmse:.4f} |

Cross-validated RMSE (5 folds, training set): random forest {rf_cv[0]:.4f} (std {rf_cv[1]:.4f}), XGBoost
{xgb_cv[0]:.4f} (std {xgb_cv[1]:.4f}). Early stopping is used only for the single validation-split fit;
the cross-validated XGBoost uses a fixed {best_iter + 1} trees (best iteration + 1), because XGBoost raises an
error when early stopping runs inside cross-validation, where the folds carry no validation set.

**Top five random-forest features by impurity-based importance**

{imp_md(imp_impurity)}

**Top five random-forest features by permutation importance (validation split, 5 repeats)**

{imp_md(imp_perm)}

The two rankings can disagree because impurity importance is computed on the training data from how much each
feature reduces split impurity, so it favours continuous features and splits credit among correlated ones,
while permutation importance measures how much held-out accuracy actually falls when a feature is shuffled.
""")

# ---------------- Task 6: tuning, experiment log, final model ----------------


LINEAR_FAMILY = {"LinearRegression", "KNeighborsRegressor", "Ridge", "Lasso", "ElasticNet"}


def clean(v):
    """numpy numbers to plain Python numbers, so the parameters can be written as JSON."""
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    return v


def build_estimator(model, params):
    p = dict(params)
    if model == "LinearRegression":
        return LinearRegression(**p)
    if model == "KNeighborsRegressor":
        return KNeighborsRegressor(**p)
    if model == "Ridge":
        return Ridge(**p)
    if model == "Lasso":
        return Lasso(max_iter=20000, **p)
    if model == "ElasticNet":
        return ElasticNet(max_iter=20000, **p)
    if model == "RandomForestRegressor":
        return RandomForestRegressor(n_jobs=-1, random_state=42, **p)
    if model == "XGBRegressor":
        return XGBRegressor(random_state=42, n_jobs=-1, **p)
    raise ValueError(model)


def log_search(prefix, model_name, base_params, search, notes):
    """Log every candidate of a search: CV mean/std from the search, val RMSE from the 80/20 split."""
    res = search.cv_results_
    for i, p in enumerate(res["params"]):
        params = {**base_params, **{k.replace("model__", ""): clean(v) for k, v in p.items()}}
        pipe = Pipeline(make_steps(freq_counts, drop_first=False)
                        + [("model", build_estimator(model_name, params))])
        pipe.fit(X_tr, y_tr)
        val = float(np.sqrt(np.mean((y_va - pipe.predict(X_va)) ** 2)))
        log_run(f"{prefix}_{i + 1:02d}", model_name, DATA_VERSION, params,
                float(-res["mean_test_score"][i]), float(res["std_test_score"][i]), val, notes)


# (a) exhaustive grid search for the random forest: 3 x 4 = 12 configurations
rf_grid = {"model__max_depth": [8, 12, None], "model__min_samples_leaf": [3, 5, 10, 20]}
rf_pipe = Pipeline(make_steps(freq_counts, drop_first=False)
                   + [("model", RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=42))])
rf_gs = GridSearchCV(rf_pipe, rf_grid, cv=cv, scoring="neg_root_mean_squared_error", refit=False)
rf_gs.fit(X_train, y_train)
log_search("rf_grid", "RandomForestRegressor", {"n_estimators": 200}, rf_gs, "task 6, grid search")
rf_best = {k.replace("model__", ""): clean(v) for k, v in rf_gs.best_params_.items()}
print(f"Random forest grid search (12 configs): best {rf_best} | CV RMSE {-rf_gs.best_score_:.4f}")

# (b) randomized search for XGBoost: 25 sampled configurations, fixed tree count (no early stopping)
xgb_dist = {
    "model__n_estimators": randint(100, 500),
    "model__max_depth": randint(2, 7),
    "model__learning_rate": loguniform(0.02, 0.3),
    "model__subsample": uniform(0.6, 0.4),
    "model__colsample_bytree": uniform(0.6, 0.4),
    "model__min_child_weight": randint(1, 10),
}
xgb_pipe = Pipeline(make_steps(freq_counts, drop_first=False)
                    + [("model", XGBRegressor(random_state=42, n_jobs=-1))])
xgb_rs = RandomizedSearchCV(xgb_pipe, xgb_dist, n_iter=25, cv=cv,
                            scoring="neg_root_mean_squared_error", random_state=42, refit=False)
xgb_rs.fit(X_train, y_train)
log_search("xgb_rand", "XGBRegressor", {}, xgb_rs, "task 6, randomized search")
xgb_best = {k.replace("model__", ""): clean(v) for k, v in xgb_rs.best_params_.items()}
print(f"XGBoost randomized search (25 configs): best {xgb_best} | CV RMSE {-xgb_rs.best_score_:.4f}")

# (c) choose the final configuration: lowest mean CV RMSE among all logged runs (test set not used)
log_df = pd.read_csv(LOG_PATH)
cand = log_df[log_df["run_id"] != "FINAL"].sort_values("cv_rmse_mean").reset_index(drop=True)
best_row = cand.iloc[0]
best_params = json.loads(best_row["params_json"])
print("chosen run:", best_row["run_id"], "|", best_row["model"], "|", best_params,
      "| CV RMSE", round(float(best_row["cv_rmse_mean"]), 4))

# (d) refit on the whole training set, then evaluate on the test set exactly once
final_pipe = Pipeline(make_steps(freq_counts, drop_first=best_row["model"] in LINEAR_FAMILY)
                      + [("model", build_estimator(best_row["model"], best_params))])
final_pipe.fit(X_train, y_train)
test_pred = final_pipe.predict(X_test)
test_rmse = float(np.sqrt(np.mean((y_test - test_pred) ** 2)))
test_mae = float(np.mean(np.abs(y_test - test_pred)))
test_r2 = float(r2_score(y_test, test_pred))
log_run("FINAL", best_row["model"], DATA_VERSION, best_params,
        float(best_row["cv_rmse_mean"]), float(best_row["cv_rmse_std"]), float(best_row["val_rmse"]),
        f"refit on the whole training set; configuration of run {best_row['run_id']}",
        test_rmse=test_rmse, test_mae=test_mae, test_r2=test_r2)
reduction = 100 * (1 - test_rmse / baseline_rmse)
meets = test_rmse <= target_rmse
print(f"FINAL test RMSE {test_rmse:.4f} | MAE {test_mae:.4f} | R2 {test_r2:.4f}")
print(f"baseline RMSE {baseline_rmse:.3f} | reduction {reduction:.1f}% | target (30%) met: {meets}")

# (e) checks on the log
log_df = pd.read_csv(LOG_PATH)
assert len(log_df) >= 12, "fewer than 12 runs"
assert (log_df["run_id"] == "FINAL").sum() == 1, "need exactly one FINAL row"
assert log_df.loc[log_df["run_id"] != "FINAL", ["test_rmse", "test_mae", "test_r2"]].isna().all().all()
assert log_df["data_version"].nunique() == 1 and len(log_df["data_version"].iloc[0]) == 64
print("experiment log:", len(log_df), "runs | data_version", DATA_VERSION[:12] + "...")

top5 = cand.head(5)
top_md = "| run_id | model | mean CV RMSE | std across folds | validation RMSE |\n|---|---|---|---|---|\n" + "\n".join(
    f"| {r.run_id} | {r.model} | {r.cv_rmse_mean:.4f} | {r.cv_rmse_std:.4f} | {r.val_rmse:.4f} |"
    for r in top5.itertuples())

report.append(f"""## Task 6: Validation protocol, tuning and experiment tracking

**Protocol.** The test set is never used to choose anything. Models and settings are compared by 5-fold
cross-validation on the training set (shuffled, seed 42). One fixed 80/20 validation split of the training set
(seed 42) gives `val_rmse` for every run: the model is fitted on the other 80 percent, before any refit. The
chosen configuration is then refitted on the whole training set and evaluated on the test set exactly once.
That evaluation is the single `FINAL` row of the log.

**Grid search (random forest, 12 configurations):** max_depth in 8, 12, None and min_samples_leaf in 3, 5, 10,
20, with 200 trees. Best: {rf_best}, mean CV RMSE {-rf_gs.best_score_:.4f}.

**Randomized search (XGBoost, 25 sampled configurations):** n_estimators 100 to 500, max_depth 2 to 6,
learning_rate 0.02 to 0.3 (log scale), subsample and colsample_bytree 0.6 to 1.0, min_child_weight 1 to 9.
Best: {xgb_best}, mean CV RMSE {-xgb_rs.best_score_:.4f}. The cross-validated runs use a fixed number of
trees; early stopping is used only for the single validation-split fit of task 5.

**Experiment log:** `experiments/experiment_log.csv` has {len(log_df)} runs with the columns run_id, model,
data_version, params_json, cv_rmse_mean, cv_rmse_std, val_rmse, test_rmse, test_mae, test_r2 and notes.
`data_version` is the SHA-256 hash of `data/train.csv` (the same 64 characters in every row). The test columns
are empty in every run except `FINAL`.

**Five best runs by mean CV RMSE**

{top_md}

**Selection rule and choice.** The final model is the run with the lowest mean cross-validated RMSE:
`{best_row['run_id']}` ({best_row['model']}, parameters {best_params}).

**Final test result (single evaluation, `FINAL` row):** RMSE {test_rmse:.4f} min, MAE {test_mae:.4f} min,
R-squared {test_r2:.4f}. The baseline RMSE is {baseline_rmse:.3f} min and the target is {target_rmse:.3f} min.
The final model reduces the baseline RMSE by {reduction:.1f} percent, so the 30 percent success criterion is
{"met" if meets else "not met"}.
""")

# ---------------- Task 7: residual and segment analysis (test set) ----------------
resid = y_test.to_numpy(dtype=float) - np.asarray(test_pred, dtype=float)   # actual minus predicted
resid_mean = float(resid.mean())
resid_std = float(resid.std(ddof=1))
rmse_all = float(np.sqrt(np.mean(resid ** 2)))
mae_all = float(np.mean(np.abs(resid)))
p90_all = float(np.quantile(np.abs(resid), 0.90))
print(f"residuals (actual - predicted): mean {resid_mean:.3f} | std {resid_std:.3f} | RMSE {rmse_all:.3f}")

seg = test[["city", "distance_km"]].copy()
seg["resid"] = resid
seg["band"] = pd.cut(seg["distance_km"], bins=[0, 2, 5, np.inf], right=False,
                     labels=["short (under 2 km)", "medium (2 to under 5 km)",
                             "long (5 km or more)"]).astype(object)
seg["band"] = seg["band"].fillna("distance missing")


def seg_table(col, order=None):
    g = seg.groupby(col)["resid"]
    out = pd.DataFrame({
        "orders": g.size(),
        "rmse": g.apply(lambda r: float(np.sqrt(np.mean(r ** 2)))),
        "resid_std": g.std(ddof=1),
        "p90_abs_error": g.apply(lambda r: float(np.quantile(np.abs(r), 0.90))),
    })
    if order is not None:
        out = out.loc[[o for o in order if o in out.index]]
    return out


BANDS = ["short (under 2 km)", "medium (2 to under 5 km)", "long (5 km or more)"]
city_tab = seg_table("city")
band_tab = seg_table("band", BANDS + ["distance missing"])
print(city_tab.round(3))
print(band_tab.round(3))


def df_md(df, label):
    lines = [f"| {label} | orders | RMSE | residual std | 90th percentile of absolute error |",
             "|---|---|---|---|---|"]
    for name, r in df.iterrows():
        lines.append(f"| {name} | {int(r.orders)} | {r.rmse:.3f} | {r.resid_std:.3f} | {r.p90_abs_error:.3f} |")
    return "\n".join(lines)


three = band_tab.loc[BANDS, "resid_std"]
if three.is_monotonic_increasing:
    pattern = (f"The spread of the residuals widens with distance: its standard deviation is "
               f"{three.iloc[0]:.2f} min for short, {three.iloc[1]:.2f} for medium and {three.iloc[2]:.2f} for long orders.")
elif three.is_monotonic_decreasing:
    pattern = (f"The spread of the residuals narrows with distance: its standard deviation is "
               f"{three.iloc[0]:.2f} min for short, {three.iloc[1]:.2f} for medium and {three.iloc[2]:.2f} for long orders.")
else:
    pattern = (f"The spread of the residuals does not move in one direction with distance (standard deviation "
               f"{three.iloc[0]:.2f}, {three.iloc[1]:.2f} and {three.iloc[2]:.2f} min for short, medium and long orders).")
print(pattern)

all_rmse = pd.concat([city_tab["rmse"], band_tab["rmse"]])
worst_name, worst_val = all_rmse.idxmax(), float(all_rmse.max())
long_p90 = float(band_tab.loc["long (5 km or more)", "p90_abs_error"])
short_p90 = float(band_tab.loc["short (under 2 km)", "p90_abs_error"])
miss = band_tab.loc["distance missing"] if "distance missing" in band_tab.index else None
miss_text = (f"{int(miss.orders)} test orders have no distance and fall in no band; their RMSE is {miss.rmse:.3f} min "
             f"and their residual standard deviation is {miss.resid_std:.3f} min." if miss is not None
             else "No test order has a missing distance.")

report.append(f"""## Task 7: Residual and segment analysis (test set, final model)

Residual = actual minus predicted delivery time. Over all {len(resid)} test orders the mean residual is
{resid_mean:.3f} min and the standard deviation is {resid_std:.3f} min (RMSE {rmse_all:.3f} min, MAE {mae_all:.3f} min).

**By city**

{df_md(city_tab, "City")}

**By distance band** (cut points: short under 2 km, medium 2 to under 5 km, long 5 km or more)

{df_md(band_tab, "Distance band")}

{miss_text} They are excluded from the three bands and reported as the separate "distance missing" row.

**Does the spread grow with distance?** {pattern} For the customer, this means the estimate should be shown as a
range rather than one number, and the range should be wider for long distances: about 9 in 10 deliveries land
within {short_p90:.1f} minutes of the estimate for short orders and within {long_p90:.1f} minutes for long orders.

**In business language.** A typical estimate is off by about {mae_all:.1f} minutes, and 9 in 10 estimates are
within {p90_all:.1f} minutes of the real delivery time. Always guessing the average would be off by
{baseline_rmse:.1f} minutes (RMSE), so the model removes most of the uncertainty.

**Limitations.** The model is least reliable for {worst_name} (RMSE {worst_val:.2f} min), and it cannot see
real-world events such as traffic jams, rider no-shows or road closures, so unusual delays are underestimated.
It was trained on synthetic orders from January to April 2026 only, so it must be re-checked on live data and
retrained when weather, rider supply or the restaurant mix changes.
""")

# ---------------- Task 8: save the artefact ----------------

os.makedirs("models", exist_ok=True)
MODEL_PATH = "models/eta_pipeline.joblib"
assert final_pipe.steps[0][1].func is build_features, "build_features must be the first step"
joblib.dump(final_pipe, MODEL_PATH, compress=3)
size_mb = os.path.getsize(MODEL_PATH) / (1024 * 1024)
model_hash = file_sha256(MODEL_PATH)
print(f"saved {MODEL_PATH} | size {size_mb:.3f} MB | SHA-256 {model_hash}")
assert size_mb < 25, "model file is 25 MB or larger: restrict the model or compress"

# reload check on five test rows that have no missing value in any column
loaded = joblib.load(MODEL_PATH)
five = test.dropna().head(5)
p_loaded = loaded.predict(five.drop(columns=[TARGET]))
p_orig = final_pipe.predict(five.drop(columns=[TARGET]))
assert np.allclose(p_loaded, p_orig, atol=1e-9)
print("reloaded model, five test rows | predicted:", np.round(p_loaded, 1).tolist(),
      "| actual:", five[TARGET].tolist())

report.append(f"""## Task 8: Saved artefact

The final pipeline (feature builder, imputation, scaling and encoding, and the model `{best_row['model']}`)
is saved with `joblib.dump(final_pipe, "models/eta_pipeline.joblib", compress=3)`.

- **File size:** {size_mb:.3f} MB (limit 25 MB).
- **SHA-256:** `{model_hash}`
- **First step:** `build_features`, wrapped in `FunctionTransformer(build_features, kw_args={{"freq_counts": ...}})`.
- **Reload check:** the saved file was loaded again and predicted five test rows with no missing value; the
  predictions equal those of the in-memory pipeline to within 1e-9.

To load it, run from the repository root so that `src` can be imported:
`joblib.load("models/eta_pipeline.joblib")`.

**Security note:** a model file is a pickle and can run arbitrary code when loaded. Never load a model file
from an untrusted source.
""")
# --- write report (keep this block at the bottom) ---
with open("reports/partB_eta_model.md", "w", encoding="utf-8") as f:
    f.write("\n".join(report))
print("Report updated.")