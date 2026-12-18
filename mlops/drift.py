"""Drift detection: two-sample Kolmogorov-Smirnov test and Population Stability Index (PSI) against a reference set."""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

EPS = 1e-4                                   # added to the share of an empty bin
NUMERIC_INPUTS = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
WEATHER_CATEGORIES = ["clear", "rain", "heavy_rain", "missing"]


def status(psi_value):
    if psi_value < 0.1:
        return "no drift"
    return "monitor" if psi_value <= 0.2 else "significant drift"


def _psi_from_shares(expected, actual):
    e = np.where(expected == 0, expected + EPS, expected)
    a = np.where(actual == 0, actual + EPS, actual)
    return float(np.sum((a - e) * np.log(a / e)))          # sum of (actual - expected) * ln(actual / expected)


def numeric_psi(reference, actual, bins=10):
    """PSI with `bins` bins whose edges are the reference quantiles. Duplicate edges are dropped, so features with few
    distinct values use fewer bins. Returns (PSI, number of bins actually used). Missing values are ignored."""
    ref = np.asarray(reference, dtype=float)
    act = np.asarray(actual, dtype=float)
    ref, act = ref[~np.isnan(ref)], act[~np.isnan(act)]
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    inner = edges[1:-1]                                     # the outer edges are open, so new extremes fall in the end bins

    def shares(x):
        counts = np.bincount(np.searchsorted(inner, x, side="right"), minlength=len(inner) + 1)
        return counts / counts.sum()

    return _psi_from_shares(shares(ref), shares(act)), len(inner) + 1


def categorical_psi(reference, actual, categories=WEATHER_CATEGORIES):
    """PSI over categories; a missing value is its own category. Returns (PSI, reference counts, actual counts)."""
    def counts(s):
        c = pd.Series(s).fillna("missing").value_counts().reindex(categories, fill_value=0)
        return c.to_numpy(dtype=float)

    ce, ca = counts(reference), counts(actual)
    return _psi_from_shares(ce / ce.sum(), ca / ca.sum()), ce.astype(int), ca.astype(int)


def drift_table(reference_df, actual_df):
    """One row per numeric input plus one for weather: bins used, KS statistic, KS p-value, PSI and its status."""
    rows = []
    for col in NUMERIC_INPUTS:
        ref, act = reference_df[col].dropna().to_numpy(float), actual_df[col].dropna().to_numpy(float)
        ks = ks_2samp(ref, act)
        value, bins = numeric_psi(ref, act)
        rows.append(dict(feature=col, bins=bins, ks_stat=float(ks.statistic), ks_p=float(ks.pvalue), psi=value,
                         status=status(value)))
    value, _, _ = categorical_psi(reference_df["weather"], actual_df["weather"])
    rows.append(dict(feature="weather (clear, rain, heavy_rain, missing)", bins=len(WEATHER_CATEGORIES), ks_stat=None,
                     ks_p=None, psi=value, status=status(value)))
    return rows