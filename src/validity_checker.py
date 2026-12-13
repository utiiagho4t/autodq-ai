"""
validity_checker.py — Dimension 4: Validity
Checks data against format rules, regex patterns, allowed value sets,
and numeric range constraints. Auto-infers rules from column names.
Also supports user-defined rules passed at runtime.
"""

import re
import warnings
import pandas as pd
import numpy as np
from src.utils import get_numeric_columns, get_categorical_columns

# ─────────────────────────────────────────────────────────────────────────────
# Built-in format patterns (auto-applied when column name matches keyword)
# ─────────────────────────────────────────────────────────────────────────────
FORMAT_PATTERNS = {
    "email":   r"^[\w\.\+\-]+@[\w\-]+\.[a-zA-Z]{2,}$",
    "phone":   r"^\+?[\d\s\-\(\)]{7,15}$",
    "zip":     r"^\d{5}(-\d{4})?$",
    "pincode": r"^\d{6}$",
    "url":     r"^https?://[^\s/$.?#].[^\s]*$",
    "ip":      r"^(\d{1,3}\.){3}\d{1,3}$",
    "date":    r"^\d{4}-\d{2}-\d{2}$",
    "time":    r"^\d{2}:\d{2}(:\d{2})?$",
}

# Numeric range rules keyed by column-name keywords
NUMERIC_RANGE_RULES = {
    "age":         (0, 120),
    "salary":      (0, 10_000_000),
    "score":       (0, 100),
    "pct":         (0, 100),
    "percent":     (0, 100),
    "rating":      (0, 10),
    "price":       (0, 1_000_000),
    "quantity":    (0, 100_000),
    "discount":    (0, 100),
    "humidity":    (0, 100),
    "battery":     (0, 100),
    "temperature": (-100, 500),
    "hours":       (0, 168),
    "days":        (0, 366),
    "month":       (1, 12),
    "year":        (1900, 2100),
    "latitude":    (-90, 90),
    "longitude":   (-180, 180),
    "probability": (0, 1),
    "weight":      (0, 100_000),
    "height":      (0, 300),
}


# ─────────────────────────────────────────────────────────────────────────────
# Core checks
# ─────────────────────────────────────────────────────────────────────────────

def _match_pattern_key(col_name: str, rules: dict) -> str | None:
    """Return the first rule key whose keyword appears in column name."""
    col_lower = col_name.lower()
    for key in rules:
        if key in col_lower:
            return key
    return None


def check_format_validity(
    df: pd.DataFrame,
    user_format_rules: dict = None
) -> pd.DataFrame:
    """
    For text columns whose names match a known format pattern,
    count how many non-null values violate the pattern.

    user_format_rules: dict mapping column_name -> pattern_type key
                       e.g. {"user_contact": "email", "postal": "pincode"}

    Returns DataFrame: column, pattern, total_checked, violations, violation_pct
    """
    rows = []
    cat_cols = get_categorical_columns(df)
    combined_rules = dict(FORMAT_PATTERNS)

    for col in cat_cols:
        # Check user-defined override first, then auto-infer
        if user_format_rules and col in user_format_rules:
            key = user_format_rules[col]
        else:
            key = _match_pattern_key(col, FORMAT_PATTERNS)

        if key is None or key not in combined_rules:
            continue

        pattern = combined_rules[key]
        non_null = df[col].dropna()
        if len(non_null) == 0:
            continue

        violations = non_null[~non_null.astype(str).str.match(pattern, na=False)]
        rows.append({
            "column":        col,
            "pattern_type":  key,
            "user_defined":  bool(user_format_rules and col in user_format_rules),
            "total_checked": int(len(non_null)),
            "violations":    int(len(violations)),
            "violation_pct": round(len(violations) / len(non_null) * 100, 2),
            "valid_pct":     round((1 - len(violations) / len(non_null)) * 100, 2),
        })

    return pd.DataFrame(rows) if rows else pd.DataFrame(
        columns=["column", "pattern_type", "user_defined", "total_checked",
                 "violations", "violation_pct", "valid_pct"]
    )


def check_range_validity(
    df: pd.DataFrame,
    user_range_rules: dict = None
) -> pd.DataFrame:
    """
    For numeric columns whose names match a known range rule,
    count values outside the expected range.

    user_range_rules: dict mapping column_name -> (min, max)
                      e.g. {"customer_age": (0, 120)}

    Returns DataFrame: column, min_allowed, max_allowed, out_of_range, violation_pct
    """
    rows = []
    num_cols = get_numeric_columns(df)

    for col in num_cols:
        # User-defined rule takes priority
        if user_range_rules and col in user_range_rules:
            lo, hi = user_range_rules[col]
            rule_key = f"custom ({col})"
        else:
            rule_key = _match_pattern_key(col, NUMERIC_RANGE_RULES)
            if rule_key is None:
                continue
            lo, hi = NUMERIC_RANGE_RULES[rule_key]

        non_null = df[col].dropna()
        if len(non_null) == 0:
            continue

        out_of_range = non_null[(non_null < lo) | (non_null > hi)]
        rows.append({
            "column":        col,
            "rule":          rule_key,
            "min_allowed":   lo,
            "max_allowed":   hi,
            "actual_min":    round(float(non_null.min()), 4),
            "actual_max":    round(float(non_null.max()), 4),
            "out_of_range":  int(len(out_of_range)),
            "violation_pct": round(len(out_of_range) / len(non_null) * 100, 2),
            "valid_pct":     round((1 - len(out_of_range) / len(non_null)) * 100, 2),
        })

    return pd.DataFrame(rows) if rows else pd.DataFrame(
        columns=["column", "rule", "min_allowed", "max_allowed",
                 "actual_min", "actual_max", "out_of_range",
                 "violation_pct", "valid_pct"]
    )


def check_datatype_consistency(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detect object columns that could be numeric or datetime
    (mixed-type columns storing numbers as strings).

    Returns DataFrame: column, suspected_type, parseable_pct
    """
    rows = []
    for col in df.select_dtypes(include="object").columns:
        non_null = df[col].dropna().astype(str)
        if len(non_null) == 0:
            continue

        # Try numeric
        numeric_ok = pd.to_numeric(non_null, errors="coerce").notna().mean()
        if numeric_ok >= 0.80:
            rows.append({
                "column":         col,
                "suspected_type": "Numeric stored as Text",
                "parseable_pct":  round(numeric_ok * 100, 2),
            })
            continue

        # Try datetime — fixed: use format="mixed" instead of deprecated infer_datetime_format
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                dt_ok = pd.to_datetime(non_null, errors="coerce", format="mixed").notna().mean()
            if dt_ok >= 0.80:
                rows.append({
                    "column":         col,
                    "suspected_type": "Datetime stored as Text",
                    "parseable_pct":  round(dt_ok * 100, 2),
                })
        except Exception:
            pass

    return pd.DataFrame(rows) if rows else pd.DataFrame(
        columns=["column", "suspected_type", "parseable_pct"]
    )


def compute_validity_score(
    format_df: pd.DataFrame,
    range_df:  pd.DataFrame,
    dtype_df:  pd.DataFrame,
    df:        pd.DataFrame
) -> float:
    """
    Validity score = mean valid_pct across all checked columns.
    Returns 1.0 (perfect) if no rules were triggered.
    """
    valid_pcts = []

    if not format_df.empty:
        valid_pcts.extend(format_df["valid_pct"].tolist())

    if not range_df.empty:
        valid_pcts.extend(range_df["valid_pct"].tolist())

    if not dtype_df.empty:
        for _, row in dtype_df.iterrows():
            valid_pcts.append(100 - row["parseable_pct"])

    return round(np.mean(valid_pcts) / 100, 4) if valid_pcts else 1.0


def run_validity_checks(
    df: pd.DataFrame,
    user_format_rules: dict = None,
    user_range_rules: dict = None
) -> dict:
    """
    Run all validity checks and return consolidated results.

    Args:
        df: Input DataFrame
        user_format_rules: Optional dict {col_name: pattern_key} for format overrides
        user_range_rules: Optional dict {col_name: (min, max)} for range overrides
    """
    format_df = check_format_validity(df, user_format_rules)
    range_df  = check_range_validity(df, user_range_rules)
    dtype_df  = check_datatype_consistency(df)
    score     = compute_validity_score(format_df, range_df, dtype_df, df)

    total_violations = (
        (format_df["violations"].sum() if not format_df.empty else 0) +
        (range_df["out_of_range"].sum() if not range_df.empty else 0)
    )

    return {
        "format_checks":    format_df,
        "range_checks":     range_df,
        "dtype_issues":     dtype_df,
        "validity_score":   score,
        "total_violations": int(total_violations),
        "rules_triggered":  len(format_df) + len(range_df),
    }
