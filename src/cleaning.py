import pandas as pd
import numpy as np


MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]


def count_missing(df):
    """Total missing cells in the four columns the brief tracks."""
    return int(df[MISSING_COLS].isna().sum().sum())


def remove_duplicates(df):
    """Cleaning step 1: drop exact duplicate rows, keep the first."""
    return df.drop_duplicates(keep="first")



def standardise_strings(df):
    """Cleaning step 2: tidy city names and turn the text 'NA' into real missing."""
    df = df.copy()
    df["city"] = df["city"].str.strip().str.title()
    df["city"] = df["city"].replace({"Bangalore": "Bengaluru"})
    df["weather"] = df["weather"].replace("NA", np.nan)
    return df

def fix_types(df):
    """Cleaning step 3: numeric order value and proper datetimes."""
    df = df.copy()

    # "INR 1,240" -> 1240.0
    df["order_value_inr"] = (
        df["order_value_inr"].astype(str)
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .astype(float)
    )

    # two date formats, each parsed with its own explicit format
    ts = df["order_ts"].astype(str).str.strip()
    is_iso = ts.str.match(r"^\d{4}-\d{2}-\d{2}")
    iso_part = pd.to_datetime(ts.where(is_iso), format="%Y-%m-%d %H:%M")
    dmy_part = pd.to_datetime(ts.where(~is_iso), format="%d/%m/%Y %H:%M")
    df["order_ts"] = iso_part.fillna(dmy_part)
    return df



def remove_impossible(df):
    """Cleaning step 4: drop rows with 0 items or negative distance."""
    bad_items = df["items"] == 0
    bad_distance = df["distance_km"] < 0   # NaN compares as False, so missing rows stay
    return df[~(bad_items | bad_distance)].copy()


def _log_row(log, step, df):
    if log is not None:
        log.append((step, len(df), count_missing(df)))


def clean_orders(df, log=None):
    """Apply the four cleaning steps in order, logging rows and missing cells."""
    _log_row(log, "raw", df)

    df = remove_duplicates(df)
    _log_row(log, "1 remove duplicates", df)

    df = standardise_strings(df)
    _log_row(log, "2 standardise strings", df)

    df = fix_types(df)
    _log_row(log, "3 fix types", df)

    df = remove_impossible(df)
    _log_row(log, "4 remove impossible values", df)
    return df


def write_audit_table(log, path="reports/partA_data_audit.md"):
    """Write the step log as a Markdown table."""
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    lines = [
        "# Part A: Data audit",
        "",
        "## Cleaning step log",
        "",
        "| Step | Rows | Missing cells |",
        "|---|---|---|",
    ]
    lines += [f"| {s} | {r} | {m} |" for s, r, m in log]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def assert_clean(df):
    """Part A task 3: fail loudly if the cleaned data breaks any rule."""
    assert not df.duplicated().any(), "duplicate rows found"

    expected_cities = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}
    assert set(df["city"].unique()) == expected_cities, "city has unexpected values"

    assert (df["items"] >= 1).all(), "items must be at least 1"
    assert (df["distance_km"].dropna() > 0).all(), "distance_km must be positive where present"

    assert df["order_ts"].notna().all(), "unparsed order_ts found"
    assert df["order_ts"].min() >= pd.Timestamp("2026-01-01 00:00"), "order_ts before window"
    assert df["order_ts"].max() <= pd.Timestamp("2026-04-30 23:59"), "order_ts after window"

    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order_value_inr not numeric"
    print("All assertions passed.")