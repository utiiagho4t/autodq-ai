"""
utils.py — Shared utility functions for AutoDQ-AI framework
"""

import pandas as pd
import numpy as np
from typing import Optional


def load_csv(file_obj) -> pd.DataFrame:
    """Load a CSV file from a file-like object into a DataFrame."""
    try:
        df = pd.read_csv(file_obj)
        return df
    except Exception as e:
        raise ValueError(f"Failed to load CSV: {e}")


def load_file(file_obj) -> pd.DataFrame:
    """Load a CSV or Excel file from a file-like object into a DataFrame.

    Supports:
      - .csv            → pd.read_csv
      - .xlsx / .xlsm   → pd.read_excel (engine=openpyxl, first sheet)
      - .xls            → pd.read_excel (engine=xlrd, first sheet)

    For multi-sheet workbooks the first sheet is always used.
    """
    name = getattr(file_obj, "name", "")
    ext  = name.rsplit(".", 1)[-1].lower() if "." in name else ""

    try:
        if ext in ("xlsx", "xlsm"):
            df = pd.read_excel(file_obj, engine="openpyxl", sheet_name=0)
        elif ext == "xls":
            df = pd.read_excel(file_obj, engine="xlrd", sheet_name=0)
        else:
            # Default to CSV for .csv or unknown extensions
            df = pd.read_csv(file_obj)
        return df
    except Exception as e:
        raise ValueError(f"Failed to load '{name}': {e}")


def get_numeric_columns(df: pd.DataFrame) -> list:
    """Return list of numeric column names."""
    return df.select_dtypes(include=[np.number]).columns.tolist()


def get_categorical_columns(df: pd.DataFrame) -> list:
    """Return list of categorical/object column names."""
    return df.select_dtypes(include=["object", "category"]).columns.tolist()


def safe_round(value: float, decimals: int = 4) -> float:
    """Safely round a float, returning 0.0 on error."""
    try:
        return round(float(value), decimals)
    except Exception:
        return 0.0


def dataframe_memory_usage(df: pd.DataFrame) -> str:
    """Return human-readable memory usage of a DataFrame."""
    mem_bytes = df.memory_usage(deep=True).sum()
    if mem_bytes < 1024:
        return f"{mem_bytes} B"
    elif mem_bytes < 1024 ** 2:
        return f"{mem_bytes / 1024:.2f} KB"
    else:
        return f"{mem_bytes / 1024 ** 2:.2f} MB"


def describe_column_type(dtype) -> str:
    """Map a pandas dtype to a human-readable type label."""
    dtype_str = str(dtype)
    if "int" in dtype_str:
        return "Integer"
    elif "float" in dtype_str:
        return "Float"
    elif "datetime" in dtype_str:
        return "Datetime"
    elif "bool" in dtype_str:
        return "Boolean"
    elif "object" in dtype_str:
        return "Text"
    else:
        return dtype_str


def column_type_summary(df: pd.DataFrame) -> dict:
    """Return a dict mapping each column to its human-readable type."""
    return {col: describe_column_type(df[col].dtype) for col in df.columns}


def clamp(value: float, min_val: float = 0.0, max_val: float = 1.0) -> float:
    """Clamp a float value between min and max."""
    return max(min_val, min(max_val, value))
