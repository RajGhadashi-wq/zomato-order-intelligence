# Part E: Serving, MLOps, monitoring and responsible AI

The evidence for tasks 1 to 4 is in `docs/verification_log.md`; the model cards and decision records are in `docs/`.

## Task 1: API

`app/main.py` is a FastAPI application. The two scikit-learn pipelines and the threshold file are loaded once at start-up
(a `lifespan` block), and the start-up asserts that both pipelines begin with `build_features`.

| Endpoint | Purpose |
|---|---|
| `GET /` | welcome message |
| `GET /health` | `{"status": "ok"}` |
| `GET /info` | model names, versions (file hashes), the threshold and the feature lists |
| `GET /metrics` | counter, gauge and latency histogram (task 4) |
| `POST /predict/eta` | `eta_minutes` and `model_version` |
| `POST /predict/cancel-risk` | `cancel_probability`, `flag`, `threshold` and `model_version` |
| `POST /support/ask` | `answer`, `refused`, `sources` and the guardrail decisions; it applies the Part D input guard, retrieval, similarity guard and output guard |

**Validation.** Request bodies are validated with Pydantic: all eleven order fields are required, `items` must be at least 1,
`weather` must be `clear`, `rain` or `heavy_rain`, the city and the payment mode are restricted to their allowed values, and
`distance_km` has no default because the model is least reliable without it. Invalid bodies return 422.

**Training-serving consistency.** The service calls the same `build_features` function as the training code: both saved pipelines
(`models/eta_pipeline.joblib`, `models/cancel_pipeline.joblib`) embed it as their first step, built with
`FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})`. The restaurant frequency counts therefore live inside
that fitted step and are never recomputed from request data.

**Checks** (`tests/api_checks.py`, plain Python with `assert`, FastAPI test client inside `with TestClient(app) as client:`): every
endpoint returns 200 for valid input; four invalid bodies (items equal to 0, a weather value that is not allowed, weather missing,
distance missing) return 422; for five complete rows of `data/test.csv` the API's ETA and cancellation probability equal the offline
pipelines' predictions to within 1e-9 (the differences are exactly 0); a prompt-injection attempt to `/support/ask` is refused.
The script exits with status 0. Output:

```
ETA pipeline: first step 'build_features' = src.features.build_features; steps ['build_features', 'prep', 'model']
cancel-risk pipeline: first step 'build_features' = src.features.build_features; steps ['build_features', 'prep', 'model']
GET /health -> 200 {'status': 'ok'}
GET /info -> 200, models [('eta', 'eta-0be21e7e8628'), ('cancel_risk', 'cancel-1cd31d65028b'), ('support', 'support-assistant-v1')]
order | ETA api | ETA offline | difference | cancel prob api | cancel prob offline | difference
100376 | 49.625239 | 49.625239 | 0.0e+00 | 0.021081 | 0.021081 | 0.0e+00
105045 | 56.992405 | 56.992405 | 0.0e+00 | 0.219692 | 0.219692 | 0.0e+00
105272 | 58.918286 | 58.918286 | 0.0e+00 | 0.010199 | 0.010199 | 0.0e+00
104708 | 35.177131 | 35.177131 | 0.0e+00 | 0.007535 | 0.007535 | 0.0e+00
101619 | 58.421619 | 58.421619 | 0.0e+00 | 0.549218 | 0.549218 | 0.0e+00
API predictions equal the offline pipelines to within 1e-9 for 5 test rows
invalid body (items equal to 0) -> 422 on both prediction endpoints
invalid body (weather not allowed) -> 422 on both prediction endpoints
invalid body (weather missing) -> 422 on both prediction endpoints
invalid body (distance_km missing) -> 422 on both prediction endpoints
POST /support/ask (normal question) -> 200, refused=False, sources=['ZPOL-GC-04', 'ZPOL-RF-02', 'ZPOL-AC-01']
POST /support/ask (injection attempt) -> 200, refused=True, guardrail stage=prompt injection
GET /metrics -> {'predictions_total': 12, 'errors_total': 8, 'flagged_share_last_100_cancel_predictions': 0.4, 'latency_ms': {'p50': 14.404, 'p95': 17691.852, 'p99': 34732.92}}
ALL API CHECKS PASSED
exit status: 0 (the script ends with sys.exit(0) only after every assertion has passed)
```

## Task 2: Packaging

- **`requirements.txt`** pins 16 packages with exact versions (numpy, pandas, scipy, scikit-learn, imbalanced-learn, xgboost, shap,
  joblib, torch, transformers, sentence-transformers, chromadb, fastapi, uvicorn, httpx, pydantic), written by
  `scripts/make_requirements.py` from the environment that produced the results. The first lines add the CPU index of PyTorch
  (`--extra-index-url https://download.pytorch.org/whl/cpu`), so that a Linux image does not pull multi-gigabyte CUDA libraries.
- **`.gitignore`** excludes `__pycache__/`, virtual environments, `chroma_store/` and the prediction logs (`logs/predictions.jsonl`),
  and the cache of the language model's answers.
- **`.dockerignore`** keeps the build context small (virtual environment, git folder, caches, logs, reports, docs).
- **`Dockerfile`**: a slim Python base (`python:3.12-slim`); `requirements.txt` is copied and installed before the code, so the
  dependency layer is cached; the code is copied; `RUN python scripts/partD_build_index.py` rebuilds the Chroma store, which is
  not committed (this also downloads the embedding model); the container starts `uvicorn app.main:app --host 0.0.0.0 --port 8000`.
  `libgomp1` is not installed because current XGBoost Linux wheels do not need it. The language model and the cross-encoder are not
  baked into the image (about 1 GB); inside the container `/support/ask` therefore falls back to its stub or skips re-ranking
  unless the models can be downloaded, and calling it inside the container is not required.

Docker evidence (build and run commands and the `/health` result, or the stated alternative):

```
FASTAPI LOCAL SERVER TEST
$ python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
$ curl http://127.0.0.1:8000/health
{"status":"ok"}
```

## Task 3: Release gates

`mlops/pipeline_gates.py` implements three gates that return pass or fail with reasons, and the script exits with a non-zero status
when any gate fails.

| Gate | Checks |
|---|---|
| Data quality (on `data/train.csv`) | `cancelled` is binary with both classes; the minority-class share is at least 5 percent; no missing value after the pipeline's imputation; exactly 31 features |
| Model | ETA test RMSE at least 30 percent better than the baseline; cancel-risk precision-recall AUC at least twice the positive rate; no NaN in the probabilities |
| Output | cancel-risk labels are only 0 or 1; all ETA predictions are positive |

The minority-share threshold is a parameter (`--min-minority-share`) because the gate exists to catch a broken or collapsed target,
not to forbid naturally rare events such as fraud, where a share below 5 percent is normal; for such an event the floor is relaxed
deliberately and documented, and the model gate relies on precision-recall metrics instead.

Passing run:

```
[PASS] data-quality gate
[PASS] model gate
[PASS] output gate
RELEASE ALLOWED: all gates passed
exit status: 0
```

Deliberately failing run (the `cancelled` column of the training data set to all zeros): the release is blocked, the data-quality
gate names the reasons, and the exit status is 1.

```
[FAIL] data-quality gate
    FAIL  cancelled is a binary target with both classes (values found: [0])
    FAIL  minority-class share 0.0000 is at least 0.05
[PASS] model gate
[PASS] output gate
RELEASE BLOCKED: failed gates: data-quality gate
exit status: 1
```

## Task 4: Structured logging and metrics

**Structured logging.** Every request writes one JSON line to `logs/predictions.jsonl` (listed in `.gitignore`, so it is
not committed; 20 sample lines are in `docs/verification_log.md`). A line has exactly these keys: `ts` (UTC timestamp),
`endpoint`, `model_version`, `prediction`, `confidence` (the cancellation probability for the cancel-risk endpoint),
`latency_ms` and `status`. The raw request body, the order fields, any personal data and any key are never written: the
script checks that all 204 lines contain only these keys and none of the 11 request field names. The
support endpoint logs only whether the answer was refused and the guardrail stage, never the customer's message.

**Metrics** (`mlops/monitoring.py`, also served by `GET /metrics`): a **counter** (total predictions and total errors), a
**gauge** (the share of the last 100 cancel-risk predictions that were flagged) and a **latency histogram** (counts per
bucket, with P50, P95 and P99).

**Simulation.** 200 valid requests (100 to `/predict/eta`, 100 to `/predict/cancel-risk`) with random complete rows of
`data/test.csv` (seed 42) went through the FastAPI test client, after 5 warm-up calls per endpoint so that one-off effects
are not counted, followed by 4 invalid requests (all rejected with 422) to exercise the error counter. Counter after the
run: 200 predictions and 4 errors. Gauge: 0.07
of the last 100 cancel-risk predictions were flagged.

| Measurement | P50 (ms) | P95 (ms) | P99 (ms) | Mean (ms) |
|---|---|---|---|---|
| All 200 requests, end to end | 10.8 | 12.0 | 12.6 | 10.8 |
| /predict/eta (100), end to end | 10.8 | 11.9 | 12.4 | 10.8 |
| /predict/cancel-risk (100), end to end | 10.8 | 12.1 | 12.6 | 10.8 |
| Recorded inside the service (model time only) | 7.743 | 8.593 | 8.968 | - |

| Latency bucket | Requests |
|---|---|
| <= 5 ms | 0 |
| <= 10 ms | 200 |
| <= 25 ms | 0 |
| <= 50 ms | 0 |
| <= 100 ms | 0 |
| <= 250 ms | 0 |
| <= 500 ms | 0 |
| <= 1000 ms | 0 |
| > 1000 ms | 0 |

In this run P99 is 1.2 times the mean. **Why the P99 matters more than the average:** the average hides the slowest
1 percent of requests, which are the ones that make a customer wait or a client time out, while a few slow requests barely
move the mean. A cold start shows it clearly: in the first API check the first `/support/ask` call took about 35 seconds
because three models were loaded on demand, which pushed P99 to 34.7 seconds although the median was 14 ms. The two
prediction endpoints load their pipelines at start-up, so they are not affected; the support endpoint loads its models lazily,
a trade-off recorded in `docs/decisions.md`.

**20 sample log lines** (every 10th line of the run):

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

## Task 6: Responsible AI

### (i) Fairness by city (cancellation-risk model, test set, threshold 0.12)

| City | Orders | Cancelled | Actual rate | Selection rate | True-positive rate (95% interval) | False-positive rate | Precision |
|---|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.064 | 0.147 | 0.455 (0.30 to 0.62) | 0.126 | 0.197 |
| Delhi | 450 | 25 | 0.056 | 0.118 | 0.480 (0.30 to 0.67) | 0.096 | 0.226 |
| Hyderabad | 426 | 29 | 0.068 | 0.138 | 0.655 (0.47 to 0.80) | 0.101 | 0.322 |
| Mumbai | 525 | 29 | 0.055 | 0.179 | 0.621 (0.44 to 0.77) | 0.153 | 0.191 |
| Pune | 473 | 41 | 0.087 | 0.129 | 0.512 (0.36 to 0.66) | 0.093 | 0.344 |

- **Demographic-parity difference** (largest minus smallest selection rate): **0.061** (Mumbai 0.179
  against Delhi 0.118).
- **Equal-opportunity difference** (largest minus smallest true-positive rate): **0.201**.
- **Selection-rate ratio** (lowest selection rate divided by the highest): **0.658**. The ratio is below 0.80, so the model is flagged by this rule (the limit is 0.80).

**Interpretation.** The selection rates follow the actual cancellation rates only loosely, and a difference in selection rate is not
unfair in itself, because the cities differ in distance, rider load and payment mix; the table therefore shows the actual rate
next to it. Each city has only 25 to 41 cancelled orders in the test set, so a true-positive rate rests on about
25 events and its 95 percent interval is 0.29 to 0.36 wide. The five true-positive-rate intervals share a common range, so the data do not show that the model detects cancellations better in one city than in another. The differences above are therefore
a reason to keep watching, not a proof of bias, and the same table should be rerun on every release.

**Mitigation and its trade-off.** One mitigation is to choose a separate threshold for each city, on training out-of-fold
predictions, so that the selection rates (or true-positive rates) are equal. The trade-off: the total expected cost rises
because some cities get thresholds away from their cost-optimal value, more false alarms fall on some customers, each threshold
is estimated from only about 125 training cancellations per city and is noisy, and treating customers
differently by location can itself be unacceptable. A milder alternative is to keep one threshold and act only when the ratio
falls below 0.80 in the weekly check.

### (ii) Privacy

Every column of the six generated CSV files and every key of the two JSON files is classified below (the script asserts that no
column or key is missing; `train.csv`, `test.csv` and their imputed copies contain the columns of `orders.csv` plus the derived
flag `is_value_outlier`, and are classified the same way). A **direct identifier** points to one person or one order on its own,
a **quasi-identifier** can single a person out in combination with other columns, and **non-identifying** columns do not.
(7 direct identifiers, 10 quasi-identifiers, 21 non-identifying.)

| File | Column or key | Class | Reason |
|---|---|---|---|
| orders.csv | order_id | direct identifier | unique reference of one order; with the order system it leads to one customer |
| orders.csv | customer_id | direct identifier | stable key that points to one person |
| orders.csv | restaurant_id | non-identifying | identifies a business, not a person |
| orders.csv | order_ts | quasi-identifier | exact order time; with city and distance it can single out an order |
| orders.csv | city | quasi-identifier | coarse location of the customer |
| orders.csv | items | non-identifying | basket size; only extreme baskets are unusual |
| orders.csv | order_value_inr | quasi-identifier | unusual basket values can single out an order |
| orders.csv | distance_km | quasi-identifier | a precise distance to the restaurant narrows down the delivery address |
| orders.csv | prep_time_min | non-identifying | kitchen operations measure |
| orders.csv | rider_load | non-identifying | rider operations measure |
| orders.csv | weather | non-identifying | public condition |
| orders.csv | payment_mode | non-identifying | four common categories |
| orders.csv | promo_used | non-identifying | binary flag |
| orders.csv | delivery_time_min | non-identifying | service outcome |
| orders.csv | cancelled | non-identifying | service outcome |
| orders.csv | refund_issued | non-identifying | service outcome |
| restaurants.csv | restaurant_id | non-identifying | identifies a business, not a person |
| restaurants.csv | cuisine | non-identifying | business attribute |
| restaurants.csv | rating | non-identifying | business attribute |
| restaurants.csv | avg_prep_min | non-identifying | business attribute |
| restaurants.csv | price_tier | non-identifying | business attribute |
| customers.csv | customer_id | direct identifier | stable key that points to one person |
| customers.csv | city | quasi-identifier | coarse location of the customer |
| customers.csv | monthly_orders | quasi-identifier | behavioural profile; precise values combined with city can single out a customer |
| customers.csv | avg_order_value_inr | quasi-identifier | behavioural profile; precise values combined with city can single out a customer |
| customers.csv | promo_share | quasi-identifier | behavioural profile; precise values combined with city can single out a customer |
| customers.csv | late_night_share | quasi-identifier | behavioural profile that also says something private about a person's habits |
| interactions.csv | user_id | direct identifier | panel id of one person; it is not the customer_id of customers.csv but is still a stable key |
| interactions.csv | restaurant_id | non-identifying | identifies a business, not a person |
| interactions.csv | rating | quasi-identifier | the set of restaurants a user rated and how is a known re-identification fingerprint |
| tickets.csv | ticket_id | direct identifier | unique reference of one complaint |
| tickets.csv | text | direct identifier | free text can contain names, phone numbers or addresses; treated as a direct identifier and screened |
| tickets.csv | category | non-identifying | one of six complaint types |
| anomaly_truth.csv | order_id | direct identifier | unique reference of one order |
| help_center.json | doc_id | non-identifying | policy reference |
| help_center.json | text | non-identifying | public policy text |
| golden_set.json | question | non-identifying | synthetic test question; real customer questions could contain personal details |
| golden_set.json | expected_doc_id | non-identifying | policy reference |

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

The cancel-risk probability is split into three bands. The lower threshold is the cost-optimal threshold 0.12 of the Stage 2
cost sweep. The upper threshold 0.43 is the first threshold above it at which at least half of the flagged training orders
(out-of-fold, at least 30 orders) were really cancelled: above it a flag is more likely right
than wrong, which justifies a more expensive human call. Volumes are per 1,000 orders of the test set.

| Band | Cancellation probability | Action | Orders per 1,000 | Actual cancellation rate in the band | Action cost per 1,000 orders (INR) | Cancelled orders per 1,000 | Cost of those cancellations if nobody acts (INR per 1,000 orders) |
|---|---|---|---|---|---|---|---|
| 1 | below 0.12 | No action | 857 | 0.035 | 0 | 30.1 | 3612 |
| 2 | 0.12 to below 0.43 | Proactive confirmation message | 130 | 0.213 | 1944 | 27.6 | 3311 |
| 3 | 0.43 and above | Human support call | 14 | 0.576 | 828 | 7.9 | 953 |

The unit costs are INR 15 per confirmation message (the false-positive cost of the brief) and **INR 60 per
human support call, which is an assumption** that should be replaced by the real cost. **Cost implication:** the two actions cost
INR 2772 per 1,000 orders, while the cancellations in bands 2 and 3 would cost INR 4264 per 1,000 orders if
nobody acted, so the policy pays off if the actions prevent at least 65% of those cancellations. Humans stay in the loop
for band 3 only: an agent reviews the order, can override the flag, and no flag ever cancels an order automatically; the weekly
fairness table and the drift check are reviewed by a person.

## Task 7: Version control and README

Branch: `main`. Commits in the history: 24; commits dated 1 to 20 December 2026: 24, on 12 different calendar days (2026-12-03, 2026-12-04, 2026-12-05, 2026-12-08, 2026-12-10, 2026-12-11, 2026-12-12, 2026-12-14, 2026-12-15, 2026-12-16, 2026-12-17, 2026-12-18). Messages with fewer than five words: 5 (add readme; only wrote code partB_neural.py; Task 5: tree ensembles; Update README.md; Initial commit). The history is on `main`; there were no long-lived experiment branches, so nothing unmerged sits outside `main`. Code is
kept in modules (`src/`, `app/`, `guardrails/`, `mlops/`) and the scripts in `scripts/` call them. `README.md` explains the project,
the layout, the exact reproduction commands in order with the one-line result each prints, the free-path choices (local model,
embedding model, re-ranker, Docker) and how a new engineer runs the API. `python scripts/partE_serve.py --run` regenerates the Part E
evidence in one command.
