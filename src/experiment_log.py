import hashlib
import json
import os

import pandas as pd

LOG_PATH = "experiments/experiment_log.csv"
COLUMNS = ["run_id", "model", "data_version", "params_json", "cv_rmse_mean", "cv_rmse_std",
           "val_rmse", "test_rmse", "test_mae", "test_r2", "notes"]


def file_sha256(path):
    """SHA-256 of a file (used as data_version)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def log_run(run_id, model, data_version, params, cv_mean, cv_std, val_rmse, notes="",
            test_rmse=None, test_mae=None, test_r2=None, path=LOG_PATH):
    """Add or replace one row, so re-running a script never duplicates a run."""
    records = []
    if os.path.exists(path) and os.path.getsize(path) > 0:
        records = [r for r in pd.read_csv(path).to_dict("records") if r["run_id"] != run_id]
    records.append({
        "run_id": run_id, "model": model, "data_version": data_version,
        "params_json": json.dumps(params, sort_keys=True),
        "cv_rmse_mean": cv_mean, "cv_rmse_std": cv_std, "val_rmse": val_rmse,
        "test_rmse": test_rmse, "test_mae": test_mae, "test_r2": test_r2, "notes": notes,
    })
    pd.DataFrame(records, columns=COLUMNS).to_csv(path, index=False)