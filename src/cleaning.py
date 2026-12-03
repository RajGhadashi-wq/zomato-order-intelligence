import pandas as pd

MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]


def count_missing(df):
    """Total missing cells in the four columns the brief tracks."""
    return int(df[MISSING_COLS].isna().sum().sum())


def remove_duplicates(df):
    """Cleaning step 1: drop exact duplicate rows, keep the first."""
    return df.drop_duplicates(keep="first")