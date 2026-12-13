"""
consistency_checker.py — Dimension 2 (Extended): Consistency
Checks cross-column logical rules such as:
  - end_date > start_date
  - discount <= price
  - min_value <= max_value
  - age within plausible range given date_of_birth

Auto-detects likely column pairs from naming conventions.
Also supports user-defined rules passed at runtime.
"""

import pandas as pd
import numpy as np
from src.utils import get_numeric_columns


# ─────────────────────────────────────────────────────────────────────────────
# Auto-detection patterns
# ─────────────────────────────────────────────────────────────────────────────

# Pairs of (col_a_keyword, col_b_keyword, rule) where rule is:
#   "a_lt_b"  → col_a must be < col_b
#   "a_lte_b" → col_a must be <= col_b
#   "a_gt_b"  → col_a must be > col_b
#   "a_gte_b" → col_a must be >= col_b

AUTO_PAIR_RULES = [
    ("start",    "end",      "a_lt_b"),
    ("begin",    "end",      "a_lt_b"),
    ("from",     "to",       "a_lt_b"),
    ("min",      "max",      "a_lte_b"),
    ("low",      "high",     "a_lte_b"),
    ("discount", "price",    "a_lte_b"),
    ("cost",     "price",    "a_lte_b"),
    ("buy",      "sell",     "a_lte_b"),
    ("open",     "close",    "a_gte_b"),   # stock prices: open can be >= close
    ("created",  "updated",  "a_lte_b"),
]

RULE_LABEL = {
    "a_lt_b":  "<",
    "a_lte_b": "<=",
    "a_gt_b":  ">",
    "a_gte_b": ">=",
}


def _find_col(df: pd.DataFrame, keyword: str) -> str | None:
    """Return first column name containing the keyword (case-insensitive)."""
    kw = keyword.lower()
    for col in df.columns:
        if kw in col.lower():
            return col
    return None


def _apply_rule(series_a: pd.Series, series_b: pd.Series, rule: str) -> pd.Series:
    """
    Return a boolean mask of rows that VIOLATE the rule.
    (True = violation)
    """
    both_valid = series_a.notna() & series_b.notna()
    if rule == "a_lt_b":
        violates = series_a >= series_b
    elif rule == "a_lte_b":
        violates = series_a > series_b
    elif rule == "a_gt_b":
        violates = series_a <= series_b
    elif rule == "a_gte_b":
        violates = series_a < series_b
    else:
        violates = pd.Series(False, index=series_a.index)
    return both_valid & violates


def check_auto_cross_column(df: pd.DataFrame) -> pd.DataFrame:
    """
    Auto-detect likely column pairs and check logical consistency.

    Returns DataFrame: col_a, col_b, rule, violations, violation_pct
    """
    rows = []
    checked_pairs = set()

    for kw_a, kw_b, rule in AUTO_PAIR_RULES:
        col_a = _find_col(df, kw_a)
        col_b = _find_col(df, kw_b)

        if col_a is None or col_b is None or col_a == col_b:
            continue

        pair_key = (col_a, col_b)
        if pair_key in checked_pairs:
            continue
        checked_pairs.add(pair_key)

        # Work with numeric or datetime columns
        try:
            sa = pd.to_numeric(df[col_a], errors="coerce")
            sb = pd.to_numeric(df[col_b], errors="coerce")
            if sa.notna().sum() < 5 or sb.notna().sum() < 5:
                # Try datetime
                sa = pd.to_datetime(df[col_a], errors="coerce", format="mixed")
                sb = pd.to_datetime(df[col_b], errors="coerce", format="mixed")
        except Exception:
            continue

        violation_mask = _apply_rule(sa, sb, rule)
        n_violations   = int(violation_mask.sum())
        n_total        = int((sa.notna() & sb.notna()).sum())
        if n_total == 0:
            continue

        rows.append({
            "col_a":         col_a,
            "col_b":         col_b,
            "rule":          f"{col_a} {RULE_LABEL[rule]} {col_b}",
            "violations":    n_violations,
            "total_checked": n_total,
            "violation_pct": round(n_violations / n_total * 100, 2),
            "valid_pct":     round((1 - n_violations / n_total) * 100, 2),
        })

    return pd.DataFrame(rows) if rows else pd.DataFrame(
        columns=["col_a", "col_b", "rule", "violations",
                 "total_checked", "violation_pct", "valid_pct"]
    )


def check_user_cross_column(
    df: pd.DataFrame,
    user_rules: list
) -> pd.DataFrame:
    """
    Apply user-defined cross-column rules.

    user_rules: list of dicts with keys:
        {
          "col_a": "start_date",
          "col_b": "end_date",
          "rule":  "a_lt_b"          # one of: a_lt_b, a_lte_b, a_gt_b, a_gte_b
        }
    """
    rows = []
    for rule_def in user_rules:
        col_a = rule_def.get("col_a")
        col_b = rule_def.get("col_b")
        rule  = rule_def.get("rule", "a_lte_b")

        if col_a not in df.columns or col_b not in df.columns:
            continue

        try:
            sa = pd.to_numeric(df[col_a], errors="coerce")
            sb = pd.to_numeric(df[col_b], errors="coerce")
            if sa.notna().sum() < 5:
                sa = pd.to_datetime(df[col_a], errors="coerce", format="mixed")
                sb = pd.to_datetime(df[col_b], errors="coerce", format="mixed")
        except Exception:
            continue

        violation_mask = _apply_rule(sa, sb, rule)
        n_violations   = int(violation_mask.sum())
        n_total        = int((sa.notna() & sb.notna()).sum())
        if n_total == 0:
            continue

        rows.append({
            "col_a":         col_a,
            "col_b":         col_b,
            "rule":          f"{col_a} {RULE_LABEL.get(rule, rule)} {col_b}",
            "violations":    n_violations,
            "total_checked": n_total,
            "violation_pct": round(n_violations / n_total * 100, 2),
            "valid_pct":     round((1 - n_violations / n_total) * 100, 2),
            "user_defined":  True,
        })

    return pd.DataFrame(rows) if rows else pd.DataFrame(
        columns=["col_a", "col_b", "rule", "violations",
                 "total_checked", "violation_pct", "valid_pct", "user_defined"]
    )


def compute_consistency_score(
    dup_pct: float,
    cross_col_df: pd.DataFrame
) -> float:
    """
    Consistency score combines:
    - Duplicate row penalty (50% weight)
    - Cross-column violation penalty (50% weight)
    """
    dup_score = max(0.0, 1.0 - dup_pct / 100)

    if cross_col_df.empty:
        cross_score = 1.0
    else:
        valid_pcts  = cross_col_df["valid_pct"].tolist()
        cross_score = np.mean(valid_pcts) / 100 if valid_pcts else 1.0

    return round(0.5 * dup_score + 0.5 * cross_score, 4)


def run_consistency_checks(
    df: pd.DataFrame,
    duplicate_pct: float,
    user_cross_rules: list = None
) -> dict:
    """
    Run all consistency checks.

    Args:
        df: Input DataFrame
        duplicate_pct: Already-computed duplicate row percentage
        user_cross_rules: Optional list of user-defined rule dicts
    """
    auto_df = check_auto_cross_column(df)
    user_df = check_user_cross_column(df, user_cross_rules or [])

    combined = pd.concat([auto_df, user_df], ignore_index=True) if not user_df.empty else auto_df
    score    = compute_consistency_score(duplicate_pct, combined)

    total_violations = int(combined["violations"].sum()) if not combined.empty else 0

    return {
        "auto_rules":          auto_df,
        "user_rules":          user_df,
        "combined":            combined,
        "consistency_score":   score,
        "total_violations":    total_violations,
        "rules_triggered":     len(combined),
    }
