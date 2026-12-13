"""
ai_engine.py — AI-based anomaly detection using Isolation Forest
Applies only on numeric columns; adds 'anomaly' column (-1 = anomaly, 1 = normal)
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from src.utils import get_numeric_columns


def detect_anomalies(
    df: pd.DataFrame,
    contamination: float = 0.05,
    random_state: int = 42
) -> pd.DataFrame:
    """
    Apply Isolation Forest to numeric columns and add an 'anomaly' column.
    """
    df = df.copy()
    numeric_cols = get_numeric_columns(df)

    if not numeric_cols:
        df["anomaly"] = 1
        return df

    numeric_data = df[numeric_cols].copy()
    numeric_data_filled = numeric_data.fillna(numeric_data.median())

    scaler = StandardScaler()
    scaled = scaler.fit_transform(numeric_data_filled)

    # n_estimators=50 is fast enough for DQ use-cases (was 100)
    clf = IsolationForest(
        contamination=contamination,
        random_state=random_state,
        n_estimators=50,
        n_jobs=-1,
    )
    predictions = clf.fit_predict(scaled)

    df["anomaly"] = predictions  # -1 = anomaly, 1 = normal
    return df


def get_anomaly_summary(df: pd.DataFrame) -> dict:
    """Summarize anomaly detection results."""
    if "anomaly" not in df.columns:
        return {"total": 0, "anomalies": 0, "normal": 0, "anomaly_pct": 0.0}

    total = len(df)
    anomalies = int((df["anomaly"] == -1).sum())
    normal = total - anomalies
    return {
        "total": total,
        "anomalies": anomalies,
        "normal": normal,
        "anomaly_pct": round(anomalies / total * 100, 2) if total > 0 else 0.0,
        "normal_ratio": round(normal / total, 4) if total > 0 else 1.0,
    }


def get_anomaly_scores_per_column(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each numeric column, show mean value for anomalies vs. normal rows.
    Vectorised — no per-column Python loop.
    """
    numeric_cols = get_numeric_columns(df)
    if "anomaly" not in df.columns or not numeric_cols:
        return pd.DataFrame()

    mask_normal  = df["anomaly"] == 1
    mask_anomaly = df["anomaly"] == -1

    normal_means  = df.loc[mask_normal,  numeric_cols].mean()
    anomaly_means = df.loc[mask_anomaly, numeric_cols].mean()

    rows = []
    for col in numeric_cols:
        nm = normal_means[col]
        am = anomaly_means[col]
        rows.append({
            "column":       col,
            "normal_mean":  round(nm, 4) if not pd.isna(nm) else None,
            "anomaly_mean": round(am, 4) if not pd.isna(am) else None,
        })
    return pd.DataFrame(rows)
