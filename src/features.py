from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

NUMERIC = ["distance_km", "prep_time_min", "rider_load", "items", "order_value_inr",
           "promo_used", "rating", "avg_prep_min", "price_tier",
           "hour_sin", "hour_cos", "is_peak", "restaurant_freq", "dist_x_rain"]
CATEGORICAL = ["weather", "payment_mode", "city", "cuisine", "dist_bin"]


@lru_cache(maxsize=1)
def _restaurants():
    return pd.read_csv("data/restaurants.csv")


def build_features(df, freq_counts):
    """First step of every ETA/cancel pipeline. freq_counts is {restaurant_id: training order count}."""
    df = df.copy()
    df = df.merge(_restaurants(), on="restaurant_id", how="left")      # (a) restaurant attributes

    ts = pd.to_datetime(df["order_ts"])
    df["hour"] = ts.dt.hour
    df["is_peak"] = ((df["hour"] >= 19) & (df["hour"] <= 21)).astype(int)   # (b) peak-hour flag
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)                    # (c) cyclical hour
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

    df["restaurant_freq"] = df["restaurant_id"].map(freq_counts).fillna(0)  # (d) unseen id gets 0

    rainy = df["weather"].isin(["rain", "heavy_rain"]).astype(int)          # (e) interaction + binned
    df["dist_x_rain"] = df["distance_km"] * rainy
    df["dist_bin"] = pd.cut(df["distance_km"], bins=[0, 2, 5, 10, np.inf],
                            labels=["0-2", "2-5", "5-10", "10+"]).astype(object)
    return df


def make_preprocessor(drop_first=True):
    """Impute, scale numerics, one-hot categoricals. drop_first=True for linear-family models."""
    num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                    ("oh", OneHotEncoder(drop="first" if drop_first else None,
                                         handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num, NUMERIC), ("cat", cat, CATEGORICAL)])


def make_steps(freq_counts, drop_first=True):
    """Flat list of steps, so build_features is the first step of the saved pipeline."""
    return [("build_features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
            ("prep", make_preprocessor(drop_first))]