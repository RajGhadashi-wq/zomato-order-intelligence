"""Release gates for the order-intelligence system. Each gate returns (passed, reasons); the script exits with a non-zero
status when any gate fails, so it can stop a release in a CI pipeline.
Run from the repository root: PYTHONPATH=. python mlops/pipeline_gates.py [--train data/train.csv] [--test data/test.csv]"""
import argparse
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ETA_PATH = "models/eta_pipeline.joblib"
CANCEL_PATH = "models/cancel_pipeline.joblib"
THRESHOLD_PATH = "models/cancel_threshold.json"

EXPECTED_N_FEATURES = 31      # columns of the preprocessed matrix that the saved cancel-risk pipeline was built for
MIN_MINORITY_SHARE = 0.05     # configurable (--min-minority-share), see NOTE
MIN_RMSE_IMPROVEMENT = 0.30   # ETA test RMSE at least 30 percent better than the baseline (training mean)
MIN_PR_AUC_FACTOR = 2.0       # cancel-risk PR-AUC at least twice the positive rate
NOTE = ("the 5 percent minority-share floor is a parameter because the gate exists to catch a broken or collapsed target, "
        "not to forbid naturally rare events such as fraud, where a share below 5 percent is normal; for such an event the "
        "floor is relaxed deliberately and documented, and the model gate relies on precision-recall metrics instead.")


def _check(reasons, ok, text):
    reasons.append(("PASS  " if ok else "FAIL  ") + text)
    return bool(ok)


def data_quality_gate(train, cancel_pipe, min_minority_share=MIN_MINORITY_SHARE):
    reasons, results = [], []
    y = train["cancelled"]
    found = sorted(set(y.dropna().unique().tolist()))
    results.append(_check(reasons, bool(y.notna().all()) and found == [0, 1],
                          f"cancelled is a binary target with both classes (values found: {found})"))
    share = float(min(y.mean(), 1 - y.mean()))
    results.append(_check(reasons, share >= min_minority_share,
                          f"minority-class share {share:.4f} is at least {min_minority_share:.2f}"))
    X = np.asarray(cancel_pipe[:-1].transform(train.drop(columns=["cancelled"])), dtype=float)
    n_nan = int(np.isnan(X).sum())
    results.append(_check(reasons, n_nan == 0, f"no missing values after the pipeline's imputation ({n_nan} found)"))
    results.append(_check(reasons, X.shape[1] == EXPECTED_N_FEATURES,
                          f"feature count {X.shape[1]} equals the expected {EXPECTED_N_FEATURES}"))
    return all(results), reasons


def model_gate(train, test, eta_pipe, cancel_pipe):
    reasons, results = [], []
    base = float(train["delivery_time_min"].mean())
    y = test["delivery_time_min"].to_numpy(dtype=float)
    baseline_rmse = float(np.sqrt(np.mean((y - base) ** 2)))
    rmse = float(np.sqrt(np.mean((y - eta_pipe.predict(test)) ** 2)))
    gain = 1 - rmse / baseline_rmse
    results.append(_check(reasons, gain >= MIN_RMSE_IMPROVEMENT,
                          f"ETA test RMSE {rmse:.3f} is {gain:.1%} better than the baseline {baseline_rmse:.3f} "
                          f"(required: {MIN_RMSE_IMPROVEMENT:.0%})"))
    yc = test["cancelled"].to_numpy(dtype=int)
    proba = cancel_pipe.predict_proba(test.drop(columns=["cancelled"]))[:, 1]
    n_nan = int(np.isnan(proba).sum())
    results.append(_check(reasons, n_nan == 0, f"cancel-risk probabilities contain no NaN ({n_nan} found)"))
    pos = float(yc.mean())
    ap = float(average_precision_score(yc, np.nan_to_num(proba)))
    results.append(_check(reasons, ap >= MIN_PR_AUC_FACTOR * pos,
                          f"cancel-risk PR-AUC {ap:.4f} is at least {MIN_PR_AUC_FACTOR:.0f} x the positive rate {pos:.4f} "
                          f"= {MIN_PR_AUC_FACTOR * pos:.4f}"))
    return all(results), reasons


def output_gate(test, eta_pipe, cancel_pipe, threshold):
    reasons, results = [], []
    eta = eta_pipe.predict(test)
    proba = cancel_pipe.predict_proba(test.drop(columns=["cancelled"]))[:, 1]
    labels = (proba >= threshold).astype(int)
    found = sorted(set(labels.tolist()))
    results.append(_check(reasons, set(found) <= {0, 1}, f"cancel-risk labels are only 0 or 1 (values found: {found})"))
    results.append(_check(reasons, bool((eta > 0).all()),
                          f"all {len(eta)} ETA predictions are positive (minimum {float(eta.min()):.2f} minutes)"))
    return all(results), reasons


def main(argv=None):
    ap = argparse.ArgumentParser(description="Release gates")
    ap.add_argument("--train", default="data/train.csv")
    ap.add_argument("--test", default="data/test.csv")
    ap.add_argument("--min-minority-share", type=float, default=MIN_MINORITY_SHARE)
    ap.add_argument("--save", default=None, help="also write the printed lines to this file")
    args = ap.parse_args(argv)

    train, test = pd.read_csv(args.train), pd.read_csv(args.test)
    eta_pipe, cancel_pipe = joblib.load(ETA_PATH), joblib.load(CANCEL_PATH)
    with open(THRESHOLD_PATH, encoding="utf-8") as f:
        threshold = float(json.load(f)["threshold"])
    gates = [("data-quality gate", data_quality_gate(train, cancel_pipe, args.min_minority_share)),
             ("model gate", model_gate(train, test, eta_pipe, cancel_pipe)),
             ("output gate", output_gate(test, eta_pipe, cancel_pipe, threshold))]

    lines, failed = [f"release gates | train file {args.train} | test file {args.test}"], []
    for name, (ok, reasons) in gates:
        lines.append(f"[{'PASS' if ok else 'FAIL'}] {name}")
        lines += ["    " + r for r in reasons]
        if not ok:
            failed.append(name)
    code = 1 if failed else 0
    lines.append("RELEASE ALLOWED: all gates passed" if not failed else "RELEASE BLOCKED: failed gates: " + ", ".join(failed))
    lines.append("note: " + NOTE)
    lines.append(f"exit status: {code}")
    print("\n".join(lines))
    if args.save:
        with open(args.save, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    return code


if __name__ == "__main__":
    sys.exit(main())