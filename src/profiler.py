"""
profiler.py — Data profiling module for AutoDQ-AI
Performs: missing values, duplicates, data types, summary statistics
"""

import pandas as pd
import numpy as np
from src.utils import get_numeric_columns, column_type_summary, dataframe_memory_usage


def profile_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute missing value stats per column.
    Returns a DataFrame with columns: column, missing_count, missing_pct
    """
    missing_count = df.isnull().sum()
    missing_pct = (missing_count / len(df) * 100).round(2)
    result = pd.DataFrame({
        "column": missing_count.index,
        "missing_count": missing_count.values,
        "missing_pct": missing_pct.values
    })
    return result[result["missing_count"] > 0].reset_index(drop=True)


def profile_duplicates(df: pd.DataFrame) -> dict:
    """
    Detect duplicate rows.
    Returns dict with count and percentage.
    """
    dup_count = df.duplicated().sum()
    return {
        "duplicate_count": int(dup_count),
        "duplicate_pct": round(dup_count / len(df) * 100, 2) if len(df) > 0 else 0.0
    }


def profile_data_types(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a DataFrame of column names, dtypes, and unique value counts.
    """
    type_map = column_type_summary(df)
    rows = []
    for col in df.columns:
        rows.append({
            "column": col,
            "dtype": str(df[col].dtype),
            "readable_type": type_map[col],
            "unique_values": int(df[col].nunique()),
            "null_count": int(df[col].isnull().sum())
        })
    return pd.DataFrame(rows)


def profile_summary_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute summary statistics for numeric columns.
    Returns a transposed describe() with extra stats.
    """
    numeric_cols = get_numeric_columns(df)
    if not numeric_cols:
        return pd.DataFrame()

    stats = df[numeric_cols].describe().T
    stats["skewness"] = df[numeric_cols].skew().round(4)
    stats["kurtosis"] = df[numeric_cols].kurt().round(4)
    stats.index.name = "column"
    return stats.reset_index()


def run_full_profile(df: pd.DataFrame) -> dict:
    """
    Run all profiling steps and return a consolidated profile dict.
    """
    return {
        "shape": df.shape,
        "memory": dataframe_memory_usage(df),
        "missing": profile_missing_values(df),
        "duplicates": profile_duplicates(df),
        "dtypes": profile_data_types(df),
        "statistics": profile_summary_statistics(df),
        "total_cells": int(df.shape[0] * df.shape[1]),
        "total_missing": int(df.isnull().sum().sum()),
    }
