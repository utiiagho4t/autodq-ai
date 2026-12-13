"""
tests/test_modules.py — Unit tests for AutoDQ-AI core modules
Run with: python -m pytest tests/ -v
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import pandas as pd
import numpy as np

from src.profiler           import profile_missing_values, profile_duplicates, run_full_profile
from src.validity_checker   import run_validity_checks, check_format_validity, check_range_validity
from src.uniqueness_checker import run_uniqueness_checks, detect_key_columns
from src.timeliness_checker import run_timeliness_checks, compute_timeliness_score
from src.consistency_checker import run_consistency_checks, check_auto_cross_column
from src.self_healing       import run_self_healing, HealingRuleStore
from src.report_generator   import compute_quality_score, DQ_WEIGHTS


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def clean_df():
    return pd.DataFrame({
        "id":    [1, 2, 3, 4, 5],
        "age":   [25, 30, 35, 40, 45],
        "score": [85.0, 90.0, 78.0, 92.0, 88.0],
        "name":  ["Alice", "Bob", "Carol", "Dave", "Eve"],
    })


@pytest.fixture
def dirty_df():
    return pd.DataFrame({
        "id":    [1, 2, 3, 4, 5, 2],   # duplicate row
        "age":   [25, None, 35, 999, 45, None],  # missing + out-of-range
        "score": [85.0, 90.0, None, 92.0, 88.0, 90.0],
        "email": ["a@b.com", "bad-email", "c@d.com", "not@valid", "e@f.com", "bad-email"],
    })


@pytest.fixture
def date_df():
    return pd.DataFrame({
        "id":         [1, 2, 3],
        "created_at": ["2020-01-01", "2020-06-15", "2021-03-20"],
    })


# ─────────────────────────────────────────────────────────────────────────────
# Profiler
# ─────────────────────────────────────────────────────────────────────────────

class TestProfiler:
    def test_no_missing_on_clean_df(self, clean_df):
        result = profile_missing_values(clean_df)
        assert result.empty

    def test_detects_missing_values(self, dirty_df):
        result = profile_missing_values(dirty_df)
        assert len(result) > 0
        assert "age" in result["column"].values

    def test_detects_duplicates(self, dirty_df):
        result = profile_duplicates(dirty_df)
        assert result["duplicate_count"] >= 1

    def test_no_duplicates_on_clean_df(self, clean_df):
        result = profile_duplicates(clean_df)
        assert result["duplicate_count"] == 0

    def test_full_profile_keys(self, clean_df):
        profile = run_full_profile(clean_df)
        for key in ["shape", "memory", "missing", "duplicates", "dtypes", "statistics"]:
            assert key in profile


# ─────────────────────────────────────────────────────────────────────────────
# Validity Checker
# ─────────────────────────────────────────────────────────────────────────────

class TestValidity:
    def test_detects_email_violations(self, dirty_df):
        result = run_validity_checks(dirty_df)
        fmt = result["format_checks"]
        assert not fmt.empty
        assert "email" in fmt["column"].values
        assert fmt[fmt["column"] == "email"]["violations"].iloc[0] > 0

    def test_no_violations_on_valid_emails(self):
        df = pd.DataFrame({"email": ["a@b.com", "user@domain.org", "test+1@x.co"]})
        result = run_validity_checks(df)
        fmt = result["format_checks"]
        if not fmt.empty:
            assert fmt[fmt["column"] == "email"]["violations"].iloc[0] == 0

    def test_detects_age_out_of_range(self, dirty_df):
        result = run_validity_checks(dirty_df)
        rng = result["range_checks"]
        if not rng.empty:
            age_row = rng[rng["column"] == "age"]
            assert not age_row.empty
            assert age_row["out_of_range"].iloc[0] > 0

    def test_user_format_rules(self):
        df = pd.DataFrame({"user_contact": ["a@b.com", "bad", "c@d.co"]})
        result = run_validity_checks(df, user_format_rules={"user_contact": "email"})
        fmt = result["format_checks"]
        assert not fmt.empty
        assert fmt["violations"].iloc[0] == 1

    def test_user_range_rules(self):
        df = pd.DataFrame({"review_score": [1.0, 5.0, 10.0, -1.0]})
        result = run_validity_checks(df, user_range_rules={"review_score": (1, 5)})
        rng = result["range_checks"]
        assert not rng.empty
        assert rng["out_of_range"].iloc[0] == 2

    def test_validity_score_is_float_between_0_and_1(self, clean_df):
        result = run_validity_checks(clean_df)
        assert 0.0 <= result["validity_score"] <= 1.0


# ─────────────────────────────────────────────────────────────────────────────
# Uniqueness Checker
# ─────────────────────────────────────────────────────────────────────────────

class TestUniqueness:
    def test_detects_key_column(self, clean_df):
        keys = detect_key_columns(clean_df)
        assert "id" in keys

    def test_uniqueness_score_perfect_on_clean(self, clean_df):
        result = run_uniqueness_checks(clean_df)
        assert result["uniqueness_score"] == 1.0

    def test_uniqueness_score_penalised_on_duplicates(self, dirty_df):
        result = run_uniqueness_checks(dirty_df)
        assert result["uniqueness_score"] < 1.0


# ─────────────────────────────────────────────────────────────────────────────
# Timeliness Checker
# ─────────────────────────────────────────────────────────────────────────────

class TestTimeliness:
    def test_timeliness_none_when_no_dates(self, clean_df):
        result = run_timeliness_checks(clean_df)
        assert result["timeliness_score"] is None
        assert not result["has_datetime_cols"]

    def test_detects_date_columns(self, date_df):
        result = run_timeliness_checks(date_df)
        assert result["has_datetime_cols"]
        assert "created_at" in result["datetime_columns"]

    def test_compute_timeliness_returns_none_for_empty(self):
        assert compute_timeliness_score([]) is None


# ─────────────────────────────────────────────────────────────────────────────
# Consistency Checker
# ─────────────────────────────────────────────────────────────────────────────

class TestConsistency:
    def test_detects_start_end_violation(self):
        df = pd.DataFrame({
            "start_date": [1, 5, 10],
            "end_date":   [3, 4, 20],  # row 1: end < start → violation
        })
        result = check_auto_cross_column(df)
        if not result.empty:
            assert result["violations"].iloc[0] >= 1

    def test_no_violations_on_clean_pairs(self):
        df = pd.DataFrame({
            "start_date": [1, 5, 10],
            "end_date":   [3, 8, 20],
        })
        result = check_auto_cross_column(df)
        if not result.empty:
            assert result["violations"].iloc[0] == 0

    def test_consistency_score_between_0_and_1(self, clean_df):
        result = run_consistency_checks(clean_df, duplicate_pct=0.0)
        assert 0.0 <= result["consistency_score"] <= 1.0


# ─────────────────────────────────────────────────────────────────────────────
# Self-Healing
# ─────────────────────────────────────────────────────────────────────────────

class TestSelfHealing:
    def test_removes_duplicates(self, dirty_df):
        store  = HealingRuleStore()
        result, actions, _ = run_self_healing(dirty_df, store)
        assert result.duplicated().sum() == 0

    def test_fills_missing_values(self, dirty_df):
        store  = HealingRuleStore()
        result, actions, _ = run_self_healing(dirty_df, store)
        assert result["score"].isnull().sum() == 0

    def test_dry_run_does_not_modify(self, dirty_df):
        original_nulls = dirty_df.isnull().sum().sum()
        store = HealingRuleStore()
        result, actions, _ = run_self_healing(dirty_df, store, dry_run=True)
        assert result.isnull().sum().sum() == original_nulls

    def test_dry_run_still_returns_actions(self, dirty_df):
        store = HealingRuleStore()
        _, actions, _ = run_self_healing(dirty_df, store, dry_run=True)
        assert len(actions) > 0

    def test_rule_store_persistence(self, tmp_path, dirty_df):
        store = HealingRuleStore()
        run_self_healing(dirty_df, store, persist_rules=False)
        path = tmp_path / "rules.json"
        store.save(path)
        new_store = HealingRuleStore()
        new_store.load(path)
        assert new_store.all_rules() == store.all_rules()


# ─────────────────────────────────────────────────────────────────────────────
# Report Generator
# ─────────────────────────────────────────────────────────────────────────────

class TestReportGenerator:
    def test_final_score_between_0_and_1(self, clean_df):
        from src.profiler import profile_missing_values, profile_duplicates
        from src.ai_engine import get_anomaly_summary
        missing  = profile_missing_values(clean_df)
        dups     = profile_duplicates(clean_df)
        anomalies = {"normal_ratio": 1.0, "anomaly_pct": 0.0, "anomalies": 0}
        scores = compute_quality_score(clean_df, missing, dups, anomalies)
        assert 0.0 <= scores["final_score"] <= 1.0

    def test_weights_sum_to_1(self):
        assert abs(sum(DQ_WEIGHTS.values()) - 1.0) < 1e-9

    def test_timeliness_excluded_when_none(self, clean_df):
        from src.profiler import profile_missing_values, profile_duplicates
        missing  = profile_missing_values(clean_df)
        dups     = profile_duplicates(clean_df)
        anomalies = {"normal_ratio": 1.0, "anomaly_pct": 0.0, "anomalies": 0}
        timeliness_results = {"timeliness_score": None, "has_datetime_cols": False}
        scores = compute_quality_score(clean_df, missing, dups, anomalies,
                                        timeliness_results=timeliness_results)
        assert not scores.get("timeliness_applicable", True)
