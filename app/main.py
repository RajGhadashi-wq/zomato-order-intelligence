"""FastAPI service for the order-intelligence system: delivery time, cancellation risk and the support assistant.
Run: uvicorn app.main:app --host 0.0.0.0 --port 8000"""
import json
import time
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field

from app.assistant import ask
from mlops.monitoring import MONITOR
from src.experiment_log import file_sha256
from src.features import CATEGORICAL, NUMERIC, build_features

ETA_PATH = "models/eta_pipeline.joblib"
CANCEL_PATH = "models/cancel_pipeline.joblib"
THRESHOLD_PATH = "models/cancel_threshold.json"
SUPPORT_VERSION = "support-assistant-v1"
STATE = {}


@asynccontextmanager
async def lifespan(app):
    """Load the saved pipelines once at start-up. build_features is the first step of both, so the training and serving
    code is the same and the restaurant frequency counts are never recomputed from request data."""
    STATE["eta"] = joblib.load(ETA_PATH)
    STATE["cancel"] = joblib.load(CANCEL_PATH)
    with open(THRESHOLD_PATH, encoding="utf-8") as f:
        STATE["threshold"] = float(json.load(f)["threshold"])
    STATE["eta_version"] = "eta-" + file_sha256(ETA_PATH)[:12]
    STATE["cancel_version"] = "cancel-" + file_sha256(CANCEL_PATH)[:12]
    for key in ("eta", "cancel"):
        first = STATE[key].steps[0]
        assert first[0] == "build_features" and first[1].func is build_features, f"{key} pipeline must start with build_features"
    yield
    STATE.clear()


app = FastAPI(title="Order Intelligence API", version="1.0", lifespan=lifespan)


class Order(BaseModel):
    """One order at the moment the estimate is shown. Every field is required (there is no default for distance_km,
    because the model is least reliable when it is missing)."""
    restaurant_id: int = Field(ge=1, le=240)
    order_ts: datetime
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(ge=1, le=100)
    order_value_inr: float = Field(gt=0)
    distance_km: float = Field(gt=0, le=100)
    prep_time_min: float = Field(gt=0, le=200)
    rider_load: int = Field(ge=0, le=50)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: Literal[0, 1]


class SupportQuestion(BaseModel):
    message: str = Field(min_length=1, max_length=1000)


def to_frame(order):
    return pd.DataFrame([order.model_dump()])


@app.exception_handler(RequestValidationError)
async def on_validation_error(request: Request, exc: RequestValidationError):
    MONITOR.record(request.url.path, "n/a", None, 0.0, error=True)        # counted as an error; the body is never logged
    return await request_validation_exception_handler(request, exc)


@app.get("/")
def welcome():
    return {"message": "Order Intelligence API: delivery-time estimate, cancellation risk and support assistant", "docs": "/docs"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    return {"models": {"eta": {"version": STATE["eta_version"], "file": ETA_PATH,
                               "estimator": type(STATE["eta"].steps[-1][1]).__name__},
                       "cancel_risk": {"version": STATE["cancel_version"], "file": CANCEL_PATH,
                                       "estimator": type(STATE["cancel"].steps[-1][1]).__name__,
                                       "threshold": STATE["threshold"]},
                       "support": {"version": SUPPORT_VERSION}},
            "features": {"request_fields": list(Order.model_fields), "model_numeric": NUMERIC,
                         "model_categorical": CATEGORICAL}}


@app.get("/metrics")
def metrics():
    return MONITOR.snapshot()


@app.post("/predict/eta")
def predict_eta(order: Order):
    t0 = time.perf_counter()
    eta = float(STATE["eta"].predict(to_frame(order))[0])
    MONITOR.record("/predict/eta", STATE["eta_version"], round(eta, 2), (time.perf_counter() - t0) * 1000)
    return {"eta_minutes": eta, "model_version": STATE["eta_version"]}


@app.post("/predict/cancel-risk")
def predict_cancel(order: Order):
    t0 = time.perf_counter()
    p = float(STATE["cancel"].predict_proba(to_frame(order))[0, 1])
    flag = int(p >= STATE["threshold"])
    MONITOR.record("/predict/cancel-risk", STATE["cancel_version"], flag, (time.perf_counter() - t0) * 1000,
                   confidence=round(p, 4), flagged=flag)
    return {"cancel_probability": p, "flag": flag, "threshold": STATE["threshold"], "model_version": STATE["cancel_version"]}


@app.post("/support/ask")
def support_ask(body: SupportQuestion):
    t0 = time.perf_counter()
    r = ask(body.message)                                                   # injection check, threshold guard, retrieval, output guard
    MONITOR.record("/support/ask", SUPPORT_VERSION, {"refused": bool(r["refused"]), "stage": r["guardrails"].get("stage")},
                   (time.perf_counter() - t0) * 1000)                       # the message text is never logged
    return r