"""
uniqueness_checker.py — Dimension 5: Uniqueness
Checks column-level uniqueness, detects potential key columns,
near-duplicate records, and cross-column uniqueness violations.
"""

import pandas as pd
import numpy as np
from src.utils import get_numeric_columns, get_categorical_columns


def check_column_uniqueness(df: pd.DataFrame) -> pd.DataFrame:
    """
    For every column, compute uniqueness ratio = unique_values / non_null_count.
    """
    rows = []
    for col in df.columns:
        non_null = df[col].dropna()
        total    = len(non_null)
        unique   = int(non_null.nunique())
        ratio    = round(unique / total, 4) if total > 0 else 0.0

        if ratio == 1.0:
            role = "Unique Key"
        elif ratio >= 0.95:
            role = "Near-Unique"
        elif ratio <= 0.01:
            role = "Constant / Low-Cardinality"
        elif ratio <= 0.05:
            role = "Low Cardinality"
        else:
            role = "Normal"

        rows.append({
            "column":           col,
            "total_non_null":   total,
            "unique_values":    unique,
            "duplicate_vals":   total - unique,
            "uniqueness_ratio": ratio,
            "uniqueness_pct":   round(ratio * 100, 2),
            "role":             role,
        })
    return pd.DataFrame(rows)


def detect_key_columns(df: pd.DataFrame) -> list:
    """
    Return list of column names that are likely primary/surrogate keys.
    """
    keys = []
    for col in df.columns:
        non_null = df[col].dropna()
        if len(non_null) == len(df) and non_null.nunique() == len(df):
            keys.append(col)
    return keys


def check_composite_uniqueness(df: pd.DataFrame, key_cols: list) -> dict:
    """
    Given a set of candidate key columns, check whether their combination
    is unique across all rows.
    """
    if not key_cols or len(key_cols) < 2:
        return {}

    subset    = df[key_cols].dropna()
    total     = len(subset)
    unique    = subset.drop_duplicates().shape[0]
    duplicated = total - unique

    return {
        "key_columns":             key_cols,
        "total_rows":              total,
        "unique_combinations":     unique,
        "duplicate_combinations":  duplicated,
        "composite_unique_pct":    round(unique / total * 100, 2) if total > 0 else 100.0,
    }


def check_near_duplicates_numeric(df: pd.DataFrame, threshold: float = 0.001) -> dict:
    """
    Detect near-duplicate rows using numeric column hash similarity.
    """
    num_cols = get_numeric_columns(df)
    if len(num_cols) < 2:
        return {"near_duplicate_count": 0, "sample_pairs": []}

    normed = df[num_cols].copy()
    for col in num_cols:
        std = normed[col].std()
        if std > 0:
            normed[col] = normed[col] / std

    rounded   = normed.round(1).fillna(-9999)
    dup_mask  = rounded.duplicated(keep=False)
    near_dup_count = int(dup_mask.sum())

    sample_pairs = []
    if near_dup_count > 0:
        dup_groups = rounded[dup_mask].groupby(list(rounded.columns))
        for _, grp in list(dup_groups)[:3]:
            idxs = grp.index.tolist()
            if len(idxs) >= 2:
                sample_pairs.append((idxs[0], idxs[1]))

    return {
        "near_duplicate_count": near_dup_count,
        "near_duplicate_pct":   round(near_dup_count / len(df) * 100, 2) if len(df) > 0 else 0.0,
        "sample_pairs":         sample_pairs,
    }


def compute_uniqueness_score(col_uniqueness_df: pd.DataFrame, df: pd.DataFrame) -> float:
    """
    Uniqueness score based on row-level duplicate ratio.
    """
    if col_uniqueness_df.empty:
        return 1.0

    working = col_uniqueness_df[col_uniqueness_df["uniqueness_ratio"] > 0.0]
    if working.empty:
        return 1.0

    row_dup_ratio = df.duplicated().sum() / len(df) if len(df) > 0 else 0.0
    return round(max(0.0, 1.0 - row_dup_ratio), 4)


def run_uniqueness_checks(df: pd.DataFrame) -> dict:
    """
    Run all uniqueness checks and return consolidated results.
    """
    col_df    = check_column_uniqueness(df)
    key_cols  = detect_key_columns(df)
    composite = check_composite_uniqueness(df, key_cols[:3])
    near_dups = check_near_duplicates_numeric(df)
    score     = compute_uniqueness_score(col_df, df)

    return {
        "column_uniqueness": col_df,
        "key_columns":       key_cols,
        "composite_key":     composite,
        "near_duplicates":   near_dups,
        "uniqueness_score":  score,
    }
