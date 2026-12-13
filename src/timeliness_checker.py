"""
timeliness_checker.py — Dimension 6: Timeliness
Detects datetime columns, measures data freshness, staleness,
temporal coverage, and date distribution health.

Fix applied: infer_datetime_format=True (removed in pandas >=2.0)
             replaced with format="mixed"
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from src.utils import get_categorical_columns


DATE_KEYWORDS = [
    "date", "time", "timestamp", "created", "updated", "modified",
    "recorded", "logged", "at", "on", "when", "period", "year",
    "month", "day", "hour", "datetime", "ts",
]


def detect_datetime_columns(df: pd.DataFrame) -> dict:
    """
    Find columns that are already datetime dtype, or text columns
    that can be parsed as datetime (>= 80% parseable).
    """
    dt_cols = {}

    for col in df.select_dtypes(include=["datetime64"]).columns:
        dt_cols[col] = df[col]

    for col in get_categorical_columns(df):
        col_lower = col.lower()
        is_date_named = any(kw in col_lower for kw in DATE_KEYWORDS)
        non_null = df[col].dropna()
        if len(non_null) == 0:
            continue
        try:
            # FIXED: use format="mixed" instead of deprecated infer_datetime_format=True
            parsed = pd.to_datetime(non_null, errors="coerce", format="mixed")
            parse_rate = parsed.notna().mean()
            if parse_rate >= 0.80 and (is_date_named or parse_rate >= 0.95):
                full_parsed = pd.to_datetime(df[col], errors="coerce", format="mixed")
                dt_cols[col] = full_parsed
        except Exception:
            pass

    return dt_cols


def check_freshness(dt_series: pd.Series, reference_date: datetime = None) -> dict:
    """
    Measure how fresh the data is relative to today (or a given reference date).
    """
    if reference_date is None:
        reference_date = datetime.now()

    valid = dt_series.dropna()
    if len(valid) == 0:
        return {"status": "Unknown", "max_date": None, "days_since_latest": None}

    max_date  = valid.max()
    min_date  = valid.min()
    days_old  = (reference_date - max_date.to_pydatetime().replace(tzinfo=None)).days
    span_days = (max_date - min_date).days

    if days_old <= 30:
        status = "Fresh"
    elif days_old <= 90:
        status = "Recent"
    elif days_old <= 365:
        status = "Stale"
    else:
        status = "Very Stale"

    return {
        "status":            status,
        "max_date":          str(max_date.date()),
        "min_date":          str(min_date.date()),
        "days_since_latest": int(days_old),
        "span_days":         int(span_days),
        "total_records":     int(len(valid)),
    }


def check_temporal_gaps(dt_series: pd.Series) -> dict:
    """
    Detect large gaps in the time series.
    """
    valid = dt_series.dropna().sort_values()
    if len(valid) < 3:
        return {"gap_count": 0, "max_gap_days": 0, "median_interval_days": 0}

    diffs           = valid.diff().dropna().dt.total_seconds() / 86400
    median_interval = diffs.median()
    threshold       = median_interval * 3
    gaps            = diffs[diffs > threshold]

    return {
        "gap_count":            int(len(gaps)),
        "max_gap_days":         round(float(diffs.max()), 1),
        "median_interval_days": round(float(median_interval), 2),
        "gap_threshold_days":   round(float(threshold), 2),
        "large_gaps":           int(len(gaps)),
    }


def check_future_dates(dt_series: pd.Series, reference_date: datetime = None) -> dict:
    """
    Detect dates in the future (likely data entry errors).
    """
    if reference_date is None:
        reference_date = datetime.now()

    valid = dt_series.dropna()
    if len(valid) == 0:
        return {"future_count": 0, "future_pct": 0.0}

    future = (
        valid[valid.dt.tz_localize(None) > reference_date]
        if valid.dt.tz is not None
        else valid[valid > pd.Timestamp(reference_date)]
    )

    return {
        "future_count": int(len(future)),
        "future_pct":   round(len(future) / len(valid) * 100, 2),
    }


def check_date_distribution(dt_series: pd.Series) -> dict:
    """
    Compute temporal distribution stats: records per year/month.
    """
    valid = dt_series.dropna()
    if len(valid) == 0:
        return {}

    by_year  = valid.dt.year.value_counts().sort_index().to_dict()
    by_month = valid.dt.month.value_counts().sort_index().to_dict()

    return {
        "by_year":  {int(k): int(v) for k, v in by_year.items()},
        "by_month": {int(k): int(v) for k, v in by_month.items()},
    }


def compute_timeliness_score(freshness_results: list) -> float | None:
    """
    Timeliness score based on freshness status of all detected datetime columns.
    Returns None when no datetime columns exist (excluded from weighted average).

    Fresh=1.0, Recent=0.8, Stale=0.5, Very Stale=0.2, Unknown=0.5
    """
    if not freshness_results:
        return None  # FIXED: was 1.0, now None so it's excluded from scoring

    mapping = {
        "Fresh":      1.0,
        "Recent":     0.8,
        "Stale":      0.5,
        "Very Stale": 0.2,
        "Unknown":    0.5,
    }
    scores = []
    for r in freshness_results:
        status = r.get("freshness", {}).get("status", "Unknown")
        scores.append(mapping.get(status, 0.5))

    return round(np.mean(scores), 4)


def run_timeliness_checks(df: pd.DataFrame) -> dict:
    """
    Run all timeliness checks and return consolidated results.
    """
    dt_cols     = detect_datetime_columns(df)
    col_results = []

    for col, series in dt_cols.items():
        freshness = check_freshness(series)
        gaps      = check_temporal_gaps(series)
        future    = check_future_dates(series)
        dist      = check_date_distribution(series)
        col_results.append({
            "column":    col,
            "freshness": freshness,
            "gaps":      gaps,
            "future":    future,
            "dist":      dist,
        })

    score = compute_timeliness_score(col_results)

    summary_rows = []
    for r in col_results:
        f  = r["freshness"]
        g  = r["gaps"]
        fu = r["future"]
        summary_rows.append({
            "column":            r["column"],
            "freshness_status":  f.get("status", "Unknown"),
            "latest_date":       f.get("max_date", "N/A"),
            "earliest_date":     f.get("min_date", "N/A"),
            "days_since_latest": f.get("days_since_latest", "N/A"),
            "span_days":         f.get("span_days", "N/A"),
            "temporal_gaps":     g.get("gap_count", 0),
            "future_date_count": fu.get("future_count", 0),
            "future_date_pct":   fu.get("future_pct", 0.0),
        })

    return {
        "datetime_columns": list(dt_cols.keys()),
        "column_results":   col_results,
        "summary_df":       pd.DataFrame(summary_rows) if summary_rows else pd.DataFrame(),
        "timeliness_score": score,          # None if no datetime cols
        "has_datetime_cols": len(dt_cols) > 0,
    }
