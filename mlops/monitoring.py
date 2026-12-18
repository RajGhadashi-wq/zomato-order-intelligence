"""Structured logging and metrics for the API: one JSON line per request (never the request body, personal data or
keys), a counter (total predictions and errors), a gauge (share of the last 100 cancel-risk predictions that were
flagged) and a latency histogram with P50, P95 and P99 in milliseconds."""
import json
import os
import threading
from collections import deque
from datetime import datetime, timezone

import numpy as np

LOG_PATH = "logs/predictions.jsonl"
LOG_KEYS = ("ts", "endpoint", "model_version", "prediction", "confidence", "latency_ms", "status")
BUCKETS_MS = [5, 10, 25, 50, 100, 250, 500, 1000]


class Monitor:
    def __init__(self, log_path=LOG_PATH):
        self.log_path = log_path
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        self.predictions_total = 0                      # counter
        self.errors_total = 0                           # counter
        self.recent_flags = deque(maxlen=100)           # gauge input: the last 100 cancel-risk predictions (1 = flagged)
        self.latencies_ms = []                          # histogram input

    def record(self, endpoint, model_version, prediction, latency_ms, confidence=None, error=False, flagged=None):
        """Count the request and append one JSON line to the log. Only the fields in LOG_KEYS are ever written."""
        line = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "endpoint": endpoint,
                "model_version": model_version, "prediction": prediction, "confidence": confidence,
                "latency_ms": round(float(latency_ms), 3), "status": "error" if error else "ok"}
        with self.lock:
            if error:
                self.errors_total += 1
            else:
                self.predictions_total += 1
                self.latencies_ms.append(float(latency_ms))
                if flagged is not None:
                    self.recent_flags.append(int(flagged))
            os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(line) + "\n")

    def percentiles(self):
        if not self.latencies_ms:
            return {"p50": None, "p95": None, "p99": None}
        p50, p95, p99 = np.percentile(self.latencies_ms, [50, 95, 99])
        return {"p50": round(float(p50), 3), "p95": round(float(p95), 3), "p99": round(float(p99), 3)}

    def histogram(self):
        """Number of requests per latency bucket (not cumulative)."""
        counts = {f"<= {b} ms": 0 for b in BUCKETS_MS}
        counts["> 1000 ms"] = 0
        for x in self.latencies_ms:
            for b in BUCKETS_MS:
                if x <= b:
                    counts[f"<= {b} ms"] += 1
                    break
            else:
                counts["> 1000 ms"] += 1
        return counts

    def snapshot(self):
        with self.lock:
            flagged = (sum(self.recent_flags) / len(self.recent_flags)) if self.recent_flags else None
            return {"predictions_total": self.predictions_total, "errors_total": self.errors_total,
                    "flagged_share_last_100_cancel_predictions": flagged, "latency_ms": self.percentiles(),
                    "latency_histogram_ms": self.histogram()}


MONITOR = Monitor()