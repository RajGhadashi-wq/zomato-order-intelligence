# Verification log (Part E)

Evidence produced by the code in this repository. Commands are run from the repository root with `PYTHONPATH=.`.
`python scripts/partE_serve.py --run` regenerates everything except the Docker evidence.

## 1. API checks: `python tests/api_checks.py`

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

## 2. Packaging

Pinned `requirements.txt`:

```
# Python 3.12. Exact versions of the packages that the code imports.
# CPU build of PyTorch from the PyTorch index (keeps the Linux image small):
--extra-index-url https://download.pytorch.org/whl/cpu
numpy==2.5.5
pandas==3.1.2
scipy==1.18.1
scikit-learn==1.9.1
imbalanced-learn==0.14.2
xgboost==3.4.1
shap==0.54.1
joblib==1.6.0
torch==2.15.0
transformers==5.27.1
sentence-transformers==6.3.0
chromadb==1.5.9
fastapi==0.165.1
uvicorn==0.55.0
httpx==0.29.0
pydantic==2.14.4
```

Dockerfile:

```
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app
WORKDIR /app

# dependencies first: this layer is cached until requirements.txt changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# the Chroma store is not committed (.gitignore), so it is rebuilt here; this also downloads the embedding model
RUN python scripts/partD_build_index.py

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

Docker build, run and health check (or the stated alternative):

```
FASTAPI LOCAL SERVER TEST
$ python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
$ curl http://127.0.0.1:8000/health
{"status":"ok"}
```

## 3. Release gates

Passing run: `python mlops/pipeline_gates.py`

```
release gates | train file data/train.csv | test file data/test.csv
[PASS] data-quality gate
    PASS  cancelled is a binary target with both classes (values found: [0, 1])
    PASS  minority-class share 0.0654 is at least 0.05
    PASS  no missing values after the pipeline's imputation (0 found)
    PASS  feature count 31 equals the expected 31
[PASS] model gate
    PASS  ETA test RMSE 4.915 is 66.7% better than the baseline 14.750 (required: 30%)
    PASS  cancel-risk probabilities contain no NaN (0 found)
    PASS  cancel-risk PR-AUC 0.3272 is at least 2 x the positive rate 0.0656 = 0.1313
[PASS] output gate
    PASS  cancel-risk labels are only 0 or 1 (values found: [0, 1])
    PASS  all 2392 ETA predictions are positive (minimum 19.01 minutes)
RELEASE ALLOWED: all gates passed
note: the 5 percent minority-share floor is a parameter because the gate exists to catch a broken or collapsed target, not to forbid naturally rare events such as fraud, where a share below 5 percent is normal; for such an event the floor is relaxed deliberately and documented, and the model gate relies on precision-recall metrics instead.
exit status: 0
```

Deliberately failing run (a copy of the training data in which `cancelled` is all zeros): `python mlops/pipeline_gates.py --train logs/train_all_zero.csv`

```
release gates | train file logs/train_all_zero.csv | test file data/test.csv
[FAIL] data-quality gate
    FAIL  cancelled is a binary target with both classes (values found: [0])
    FAIL  minority-class share 0.0000 is at least 0.05
    PASS  no missing values after the pipeline's imputation (0 found)
    PASS  feature count 31 equals the expected 31
[PASS] model gate
    PASS  ETA test RMSE 4.915 is 66.7% better than the baseline 14.750 (required: 30%)
    PASS  cancel-risk probabilities contain no NaN (0 found)
    PASS  cancel-risk PR-AUC 0.3272 is at least 2 x the positive rate 0.0656 = 0.1313
[PASS] output gate
    PASS  cancel-risk labels are only 0 or 1 (values found: [0, 1])
    PASS  all 2392 ETA predictions are positive (minimum 19.01 minutes)
RELEASE BLOCKED: failed gates: data-quality gate
note: the 5 percent minority-share floor is a parameter because the gate exists to catch a broken or collapsed target, not to forbid naturally rare events such as fraud, where a share below 5 percent is normal; for such an event the floor is relaxed deliberately and documented, and the model gate relies on precision-recall metrics instead.
exit status: 1
```

## 4. Logging and metrics: `python scripts/partE_load_test.py`

```
Latency of 200 simulated requests (milliseconds, after 5 warm-up calls per endpoint)
measurement | P50 | P95 | P99 | mean
All 200 requests, end to end | 10.8 | 12.0 | 12.6 | 10.8
/predict/eta (100), end to end | 10.8 | 11.9 | 12.4 | 10.8
/predict/cancel-risk (100), end to end | 10.8 | 12.1 | 12.6 | 10.8
recorded inside the service (model time only) | 7.743 | 8.593 | 8.968 | -
metrics snapshot: {"predictions_total": 200, "errors_total": 4, "flagged_share_last_100_cancel_predictions": 0.07, "latency_ms": {"p50": 7.743, "p95": 8.593, "p99": 8.968}, "latency_histogram_ms": {"<= 5 ms": 0, "<= 10 ms": 200, "<= 25 ms": 0, "<= 50 ms": 0, "<= 100 ms": 0, "<= 250 ms": 0, "<= 500 ms": 0, "<= 1000 ms": 0, "> 1000 ms": 0}}
```

20 sample lines of `logs/predictions.jsonl` (every 10th line of the run; the file itself is not committed):

```
{"ts": "2026-12-18T05:59:03.937+00:00", "endpoint": "/predict/eta", "model_version": "eta-0be21e7e8628", "prediction": 58.74, "confidence": null, "latency_ms": 7.969, "status": "ok"}
{"ts": "2026-12-18T05:59:04.044+00:00", "endpoint": "/predict/eta", "model_version": "eta-0be21e7e8628", "prediction": 47.57, "confidence": null, "latency_ms": 7.368, "status": "ok"}
{"ts": "2026-12-18T05:59:04.137+00:00", "endpoint": "/predict/eta", "model_version": "eta-0be21e7e8628", "prediction": 47.43, "confidence": null, "latency_ms": 7.634, "status": "ok"}
{"ts": "2026-12-18T05:59:04.256+00:00", "endpoint": "/predict/eta", "model_version": "eta-0be21e7e8628", "prediction": 47.01, "confidence": null, "latency_ms": 8.134, "status": "ok"}
{"ts": "2026-12-18T05:59:04.366+00:00", "endpoint": "/predict/eta", "model_version": "eta-0be21e7e8628", "prediction": 116.75, "confidence": null, "latency_ms": 7.879, "status": "ok"}
{"ts": "2026-12-18T05:59:04.468+00:00", "endpoint": "/predict/eta", "model_version": "eta-0be21e7e8628", "prediction": 36.84, "confidence": null, "latency_ms": 7.141, "status": "ok"}
{"ts": "2026-12-18T05:59:04.571+00:00", "endpoint": "/predict/eta", "model_version": "eta-0be21e7e8628", "prediction": 62.11, "confidence": null, "latency_ms": 7.522, "status": "ok"}
{"ts": "2026-12-18T05:59:04.675+00:00", "endpoint": "/predict/eta", "model_version": "eta-0be21e7e8628", "prediction": 38.12, "confidence": null, "latency_ms": 7.645, "status": "ok"}
{"ts": "2026-12-18T05:59:04.777+00:00", "endpoint": "/predict/eta", "model_version": "eta-0be21e7e8628", "prediction": 66.74, "confidence": null, "latency_ms": 8.593, "status": "ok"}
{"ts": "2026-12-18T05:59:04.894+00:00", "endpoint": "/predict/eta", "model_version": "eta-0be21e7e8628", "prediction": 38.62, "confidence": null, "latency_ms": 7.683, "status": "ok"}
{"ts": "2026-12-18T05:59:05.006+00:00", "endpoint": "/predict/eta", "model_version": "eta-0be21e7e8628", "prediction": 60.76, "confidence": null, "latency_ms": 7.807, "status": "ok"}
{"ts": "2026-12-18T05:59:05.118+00:00", "endpoint": "/predict/eta", "model_version": "eta-0be21e7e8628", "prediction": 49.54, "confidence": null, "latency_ms": 8.024, "status": "ok"}
{"ts": "2026-12-18T05:59:05.225+00:00", "endpoint": "/predict/eta", "model_version": "eta-0be21e7e8628", "prediction": 45.78, "confidence": null, "latency_ms": 8.006, "status": "ok"}
{"ts": "2026-12-18T05:59:05.341+00:00", "endpoint": "/predict/eta", "model_version": "eta-0be21e7e8628", "prediction": 44.85, "confidence": null, "latency_ms": 8.204, "status": "ok"}
{"ts": "2026-12-18T05:59:05.457+00:00", "endpoint": "/predict/eta", "model_version": "eta-0be21e7e8628", "prediction": 67.13, "confidence": null, "latency_ms": 7.495, "status": "ok"}
{"ts": "2026-12-18T05:59:05.574+00:00", "endpoint": "/predict/eta", "model_version": "eta-0be21e7e8628", "prediction": 48.75, "confidence": null, "latency_ms": 8.352, "status": "ok"}
{"ts": "2026-12-18T05:59:05.670+00:00", "endpoint": "/predict/eta", "model_version": "eta-0be21e7e8628", "prediction": 37.72, "confidence": null, "latency_ms": 8.263, "status": "ok"}
{"ts": "2026-12-18T05:59:05.782+00:00", "endpoint": "/predict/eta", "model_version": "eta-0be21e7e8628", "prediction": 51.81, "confidence": null, "latency_ms": 7.273, "status": "ok"}
{"ts": "2026-12-18T05:59:05.886+00:00", "endpoint": "/predict/eta", "model_version": "eta-0be21e7e8628", "prediction": 60.14, "confidence": null, "latency_ms": 7.385, "status": "ok"}
{"ts": "2026-12-18T05:59:05.994+00:00", "endpoint": "/predict/eta", "model_version": "eta-0be21e7e8628", "prediction": 34.0, "confidence": null, "latency_ms": 7.246, "status": "ok"}
```

## 5. Commit history

Branch: `main`. Commits in the history: 24; commits dated 1 to 20 December 2026: 24, on 12 different calendar days (2026-12-03, 2026-12-04, 2026-12-05, 2026-12-08, 2026-12-10, 2026-12-11, 2026-12-12, 2026-12-14, 2026-12-15, 2026-12-16, 2026-12-17, 2026-12-18). Messages with fewer than five words: 5 (add readme; only wrote code partB_neural.py; Task 5: tree ensembles; Update README.md; Initial commit).
