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
