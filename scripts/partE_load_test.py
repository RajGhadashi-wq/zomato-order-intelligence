"""Task 4: 200 simulated requests through the test client, latency percentiles, privacy check of the log and 20 sample
lines. Run from the repository root: PYTHONPATH=. python scripts/partE_load_test.py"""
import json
import os
import time

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from mlops.monitoring import LOG_KEYS, LOG_PATH, MONITOR

FIELDS = ["restaurant_id", "order_ts", "city", "items", "order_value_inr", "distance_km", "prep_time_min", "rider_load",
          "weather", "payment_mode", "promo_used"]
INT_FIELDS = {"restaurant_id", "items", "rider_load", "promo_used"}
TEXT_FIELDS = {"order_ts", "city", "weather", "payment_mode"}
EP = ("/predict/eta", "/predict/cancel-risk")
os.makedirs("docs", exist_ok=True)
os.makedirs("reports/partE_parts", exist_ok=True)


def payload(row):
    return {f: (int(row[f]) if f in INT_FIELDS else str(row[f]) if f in TEXT_FIELDS else float(row[f])) for f in FIELDS}


pool = pd.read_csv("data/test.csv").dropna(subset=FIELDS).reset_index(drop=True)
order_idx = np.random.default_rng(42).integers(0, len(pool), 200)

with TestClient(app) as client:
    for k in range(5):                                            # warm-up, not counted (model loading happens at start-up)
        for ep in EP:
            assert client.post(ep, json=payload(pool.iloc[k])).status_code == 200
    MONITOR.reset()
    if os.path.exists(LOG_PATH):
        os.remove(LOG_PATH)

    e2e = {ep: [] for ep in EP}
    for n, i in enumerate(order_idx):
        ep = EP[n % 2]
        t0 = time.perf_counter()
        r = client.post(ep, json=payload(pool.iloc[int(i)]))
        e2e[ep].append((time.perf_counter() - t0) * 1000)
        assert r.status_code == 200, r.text
    base = payload(pool.iloc[0])
    bad = [dict(base, items=0), dict(base, weather="snow"), {k: v for k, v in base.items() if k != "weather"},
           {k: v for k, v in base.items() if k != "distance_km"}]
    for body in bad:                                              # invalid requests exercise the error counter
        assert client.post(EP[0], json=body).status_code == 422
    snap = client.get("/metrics").json()

# ---- the log: structure and privacy ----
with open(LOG_PATH, encoding="utf-8") as f:
    lines = [ln.rstrip("\n") for ln in f if ln.strip()]
assert len(lines) == 204, len(lines)
FORBIDDEN = FIELDS + ["message", "password", "api_key"]
for ln in lines:
    obj = json.loads(ln)
    assert set(obj) <= set(LOG_KEYS), obj.keys()                 # no other keys, so no request body
    assert not any(name in ln for name in FORBIDDEN), ln          # no order field names, no personal data
samples = lines[::10][:20]
assert len(samples) == 20
with open("docs/log_samples.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(samples) + "\n")

# ---- latency ----
def pct(values):
    p50, p95, p99 = np.percentile(values, [50, 95, 99])
    return float(p50), float(p95), float(p99), float(np.mean(values))


all_ms = e2e[EP[0]] + e2e[EP[1]]
rows = [("All 200 requests, end to end", *pct(all_ms)), (f"{EP[0]} (100), end to end", *pct(e2e[EP[0]])),
        (f"{EP[1]} (100), end to end", *pct(e2e[EP[1]]))]
svc = snap["latency_ms"]
lat_lines = ["Latency of 200 simulated requests (milliseconds, after 5 warm-up calls per endpoint)",
             "measurement | P50 | P95 | P99 | mean"]
for name, p50, p95, p99, mean in rows:
    lat_lines.append(f"{name} | {p50:.1f} | {p95:.1f} | {p99:.1f} | {mean:.1f}")
lat_lines.append(f"recorded inside the service (model time only) | {svc['p50']} | {svc['p95']} | {svc['p99']} | -")
lat_lines.append(f"metrics snapshot: {json.dumps(snap)}")
with open("docs/latency_output.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lat_lines) + "\n")
print("\n".join(lat_lines))
print("log lines:", len(lines), "| privacy check passed (only", list(LOG_KEYS), "and no order field)")
print("first sample lines:")
print("\n".join(samples[:3]))

lat_md = ("| Measurement | P50 (ms) | P95 (ms) | P99 (ms) | Mean (ms) |\n|---|---|---|---|---|\n" + "\n".join(
    f"| {name} | {p50:.1f} | {p95:.1f} | {p99:.1f} | {mean:.1f} |" for name, p50, p95, p99, mean in rows) +
    f"\n| Recorded inside the service (model time only) | {svc['p50']} | {svc['p95']} | {svc['p99']} | - |")
hist_md = ("| Latency bucket | Requests |\n|---|---|\n" + "\n".join(
    f"| {k} | {v} |" for k, v in snap["latency_histogram_ms"].items()))
ratio = rows[0][3] / rows[0][4]

with open("reports/partE_parts/task4.md", "w", encoding="utf-8") as f:
    f.write(f"""## Task 4: Structured logging and metrics

**Structured logging.** Every request writes one JSON line to `logs/predictions.jsonl` (listed in `.gitignore`, so it is
not committed; 20 sample lines are in `docs/verification_log.md`). A line has exactly these keys: `ts` (UTC timestamp),
`endpoint`, `model_version`, `prediction`, `confidence` (the cancellation probability for the cancel-risk endpoint),
`latency_ms` and `status`. The raw request body, the order fields, any personal data and any key are never written: the
script checks that all {len(lines)} lines contain only these keys and none of the {len(FIELDS)} request field names. The
support endpoint logs only whether the answer was refused and the guardrail stage, never the customer's message.

**Metrics** (`mlops/monitoring.py`, also served by `GET /metrics`): a **counter** (total predictions and total errors), a
**gauge** (the share of the last 100 cancel-risk predictions that were flagged) and a **latency histogram** (counts per
bucket, with P50, P95 and P99).

**Simulation.** 200 valid requests (100 to `/predict/eta`, 100 to `/predict/cancel-risk`) with random complete rows of
`data/test.csv` (seed 42) went through the FastAPI test client, after 5 warm-up calls per endpoint so that one-off effects
are not counted, followed by 4 invalid requests (all rejected with 422) to exercise the error counter. Counter after the
run: {snap['predictions_total']} predictions and {snap['errors_total']} errors. Gauge: {snap['flagged_share_last_100_cancel_predictions']:.2f}
of the last 100 cancel-risk predictions were flagged.

{lat_md}

{hist_md}

In this run P99 is {ratio:.1f} times the mean. **Why the P99 matters more than the average:** the average hides the slowest
1 percent of requests, which are the ones that make a customer wait or a client time out, while a few slow requests barely
move the mean. A cold start shows it clearly: in the first API check the first `/support/ask` call took about 35 seconds
because three models were loaded on demand, which pushed P99 to 34.7 seconds although the median was 14 ms. The two
prediction endpoints load their pipelines at start-up, so they are not affected; the support endpoint loads its models lazily,
a trade-off recorded in `docs/decisions.md`.

**20 sample log lines** (every 10th line of the run):
""")
print("wrote reports/partE_parts/task4.md, docs/latency_output.txt and docs/log_samples.txt")