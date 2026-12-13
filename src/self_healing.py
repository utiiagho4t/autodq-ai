"""
self_healing.py — Self-healing data quality module for AutoDQ-AI
Automatically fixes: missing values, duplicates, outliers.
Uses a rule-based adaptive system that stores and reuses strategies.

Improvements:
  - dry_run parameter: preview changes without applying them
  - HealingRuleStore.save() / load() for JSON persistence across sessions
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional
from src.utils import get_numeric_columns, get_categorical_columns


# ─────────────────────────────────────────────────────────────────────────────
# Adaptive Rule Store
# ─────────────────────────────────────────────────────────────────────────────

RULES_FILE = Path("exports/healing_rules.json")


class HealingRuleStore:
    """
    Stores applied healing strategies keyed by column name.
    Supports JSON persistence so rules survive across sessions.
    """

    def __init__(self):
        self._rules: dict = {}

    def record(self, column: str, action: str, strategy: str):
        """Record a fix that was applied to a column."""
        self._rules[column] = {"action": action, "strategy": strategy}

    def lookup(self, column: str) -> Optional[dict]:
        """Return previously recorded rule for a column, or None."""
        return self._rules.get(column)

    def find_similar(self, column: str) -> Optional[dict]:
        """Fuzzy-match: reuse strategy from a similar column name."""
        col_lower = column.lower()
        for key, rule in self._rules.items():
            if key.lower() in col_lower or col_lower in key.lower():
                return rule
        return None

    def all_rules(self) -> dict:
        return dict(self._rules)

    def save(self, path: Path = RULES_FILE):
        """Persist rules to a JSON file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self._rules, f, indent=2)

    def load(self, path: Path = RULES_FILE):
        """Load rules from a JSON file (silently skips if not found)."""
        if path.exists():
            with open(path, "r") as f:
                self._rules = json.load(f)


# ─────────────────────────────────────────────────────────────────────────────
# Core healing functions
# ─────────────────────────────────────────────────────────────────────────────

def heal_missing_values(
    df: pd.DataFrame,
    rule_store: HealingRuleStore,
    dry_run: bool = False
) -> tuple[pd.DataFrame, list]:
    """
    Fix missing values:
    - Numeric columns: use mean (if skew < 1) or median (if skew >= 1)
    - Categorical columns: use mode

    dry_run: if True, return action list without modifying the DataFrame
    """
    df = df.copy()
    actions = []
    numeric_cols    = get_numeric_columns(df)
    categorical_cols = get_categorical_columns(df)

    for col in numeric_cols:
        missing = df[col].isnull().sum()
        if missing == 0:
            continue

        existing = rule_store.lookup(col) or rule_store.find_similar(col)
        if existing and existing["action"] == "fill_missing":
            strategy = existing["strategy"]
        else:
            skew = df[col].skew()
            strategy = "median" if abs(skew) >= 1 else "mean"

        fill_value = df[col].median() if strategy == "median" else df[col].mean()
        actions.append(
            f"Column '{col}': fill {missing} missing values with {strategy} ({fill_value:.4f})"
        )

        if not dry_run:
            df[col] = df[col].fillna(fill_value)
            rule_store.record(col, "fill_missing", strategy)

    for col in categorical_cols:
        missing = df[col].isnull().sum()
        if missing == 0:
            continue

        mode_vals = df[col].mode()
        if mode_vals.empty:
            continue
        fill_value = mode_vals.iloc[0]
        actions.append(
            f"Column '{col}': fill {missing} missing values with mode ('{fill_value}')"
        )

        if not dry_run:
            df[col] = df[col].fillna(fill_value)
            rule_store.record(col, "fill_missing", "mode")

    return df, actions


def heal_duplicates(
    df: pd.DataFrame,
    rule_store: HealingRuleStore,
    dry_run: bool = False
) -> tuple[pd.DataFrame, list]:
    """
    Remove duplicate rows.

    dry_run: if True, report without modifying the DataFrame
    """
    df = df.copy()
    actions = []
    dup_count = df.duplicated().sum()
    if dup_count > 0:
        actions.append(f"Remove {dup_count} duplicate rows")
        if not dry_run:
            df = df.drop_duplicates().reset_index(drop=True)
            rule_store.record("__global__", "remove_duplicates", "drop_duplicates")
    return df, actions


def heal_outliers(
    df: pd.DataFrame,
    rule_store: HealingRuleStore,
    dry_run: bool = False
) -> tuple[pd.DataFrame, list]:
    """
    Remove rows flagged as anomalies by the AI engine (anomaly == -1).

    dry_run: if True, report without modifying the DataFrame
    """
    df = df.copy()
    actions = []
    if "anomaly" not in df.columns:
        return df, actions

    outlier_count = int((df["anomaly"] == -1).sum())
    if outlier_count > 0:
        actions.append(f"Remove {outlier_count} anomalous rows detected by Isolation Forest")
        if not dry_run:
            df = df[df["anomaly"] == 1].reset_index(drop=True)
            rule_store.record("__anomaly__", "remove_outliers", "isolation_forest")

    if not dry_run:
        df = df.drop(columns=["anomaly"], errors="ignore")
    return df, actions


# ─────────────────────────────────────────────────────────────────────────────
# Orchestrator
# ─────────────────────────────────────────────────────────────────────────────

def run_self_healing(
    df: pd.DataFrame,
    rule_store: Optional[HealingRuleStore] = None,
    dry_run: bool = False,
    persist_rules: bool = True,
) -> tuple[pd.DataFrame, list, HealingRuleStore]:
    """
    Run all self-healing steps in order:
    1. Remove duplicates
    2. Fix missing values
    3. Remove outliers (requires 'anomaly' column from ai_engine)

    Args:
        df:            Input DataFrame (may include 'anomaly' column from ai_engine)
        rule_store:    Existing rule store (created fresh if None)
        dry_run:       If True, preview actions only — DataFrame is NOT modified
        persist_rules: If True, save rules to exports/healing_rules.json

    Returns:
        (result_df, all_actions, updated_rule_store)
        When dry_run=True, result_df is the ORIGINAL unmodified DataFrame.
    """
    if rule_store is None:
        rule_store = HealingRuleStore()
        rule_store.load()  # Load persisted rules if available

    all_actions = []

    df, dup_actions     = heal_duplicates(df, rule_store, dry_run)
    all_actions.extend(dup_actions)

    df, missing_actions = heal_missing_values(df, rule_store, dry_run)
    all_actions.extend(missing_actions)

    df, outlier_actions = heal_outliers(df, rule_store, dry_run)
    all_actions.extend(outlier_actions)

    if not all_actions:
        all_actions.append("No issues detected — dataset is already clean.")

    if not dry_run and persist_rules:
        try:
            rule_store.save()
        except Exception:
            pass  # Non-fatal: persistence failure doesn't break the pipeline

    return df, all_actions, rule_store
