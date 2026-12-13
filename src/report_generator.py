"""
report_generator.py — Generate textual and structured quality reports
Covers all 6 Data Quality Dimensions:
  1. Completeness   2. Consistency   3. Accuracy (Anomaly)
  4. Validity       5. Uniqueness    6. Timeliness

Fix applied: Timeliness score of None (no datetime cols) is excluded
             from the weighted final score rather than inflating it with 1.0
"""

import pandas as pd
from datetime import datetime
from src.utils import safe_round

# Dimension weights (must sum to 1.0 when timeliness is included)
DQ_WEIGHTS = {
    "completeness": 0.20,
    "consistency":  0.15,
    "accuracy":     0.20,
    "validity":     0.20,
    "uniqueness":   0.15,
    "timeliness":   0.10,
}


def compute_quality_score(
    df_original,
    missing_df,
    duplicates,
    anomaly_summary,
    validity_results=None,
    uniqueness_results=None,
    timeliness_results=None,
    consistency_results=None,
):
    total_cells   = df_original.shape[0] * df_original.shape[1]
    total_missing = missing_df["missing_count"].sum() if not missing_df.empty else 0
    missing_ratio = total_missing / total_cells if total_cells > 0 else 0.0

    duplicate_ratio = duplicates.get("duplicate_pct", 0.0) / 100.0
    normal_ratio    = anomaly_summary.get("normal_ratio", 1.0)

    completeness = safe_round(1 - missing_ratio)
    accuracy     = safe_round(normal_ratio)
    validity     = safe_round(validity_results.get("validity_score",    1.0) if validity_results    else 1.0)
    uniqueness   = safe_round(uniqueness_results.get("uniqueness_score", 1.0) if uniqueness_results else 1.0)

    # Use extended consistency score if available, else fall back to duplicate-only
    if consistency_results:
        consistency = safe_round(consistency_results.get("consistency_score", 1.0))
    else:
        consistency = safe_round(1 - duplicate_ratio)

    # FIXED: Timeliness is None when no datetime columns → exclude from weighted avg
    timeliness_raw = timeliness_results.get("timeliness_score") if timeliness_results else None
    timeliness     = safe_round(timeliness_raw) if timeliness_raw is not None else None

    # Compute weighted final score, re-normalising if timeliness is excluded
    dim_scores  = {
        "completeness": completeness,
        "consistency":  consistency,
        "accuracy":     accuracy,
        "validity":     validity,
        "uniqueness":   uniqueness,
    }
    total_weight = sum(DQ_WEIGHTS[k] for k in dim_scores)
    if timeliness is not None:
        dim_scores["timeliness"] = timeliness
        total_weight += DQ_WEIGHTS["timeliness"]

    final_score = safe_round(
        sum(dim_scores[k] * DQ_WEIGHTS[k] for k in dim_scores) / total_weight
    )

    # Timeliness display status
    t_status = "N/A"
    if timeliness_results and timeliness_results.get("has_datetime_cols"):
        col_results = timeliness_results.get("column_results", [])
        if col_results:
            t_status = col_results[0].get("freshness", {}).get("status", "N/A")

    return {
        "completeness":        completeness,
        "consistency":         consistency,
        "accuracy":            accuracy,
        "validity":            validity,
        "uniqueness":          uniqueness,
        "timeliness":          timeliness if timeliness is not None else 1.0,
        "timeliness_applicable": timeliness is not None,
        "final_score":         final_score,
        "missing_pct":         safe_round(missing_ratio * 100, 2),
        "duplicate_pct":       safe_round(duplicate_ratio * 100, 2),
        "anomaly_pct":         anomaly_summary.get("anomaly_pct", 0.0),
        "validity_violations": (validity_results or {}).get("total_violations", 0),
        "near_dups":           (uniqueness_results or {}).get("near_duplicates", {}).get("near_duplicate_count", 0),
        "timeliness_status":   t_status,
        "consistency_cross_violations": (consistency_results or {}).get("total_violations", 0),
    }


def generate_nlp_summary(
    dataset_name,
    quality_scores,
    anomaly_summary,
    healing_actions,
    original_shape,
    cleaned_shape,
    validity_results=None,
    uniqueness_results=None,
    timeliness_results=None,
    consistency_results=None,
):
    missing_pct   = quality_scores["missing_pct"]
    anomaly_count = anomaly_summary.get("anomalies", 0)
    final_score   = quality_scores["final_score"]
    rows_removed  = original_shape[0] - cleaned_shape[0]

    parts = [f"📊 **{dataset_name}** — {original_shape[0]:,} rows × {original_shape[1]:,} columns."]

    # 1. Completeness
    if missing_pct > 0:
        parts.append(f"**Completeness ({quality_scores['completeness']*100:.0f}%):** {missing_pct:.1f}% missing values detected.")
    else:
        parts.append(f"**Completeness (100%):** No missing values — perfect.")

    # 2. Consistency (enhanced with cross-column)
    dup_pct = quality_scores.get("duplicate_pct", 0)
    cross_v = quality_scores.get("consistency_cross_violations", 0)
    if dup_pct > 0 or cross_v > 0:
        parts.append(
            f"**Consistency ({quality_scores['consistency']*100:.0f}%):** "
            f"{dup_pct:.1f}% duplicate rows; {cross_v:,} cross-column rule violations."
        )
    else:
        parts.append(f"**Consistency (100%):** No duplicate rows or cross-column violations.")

    # 3. Accuracy
    if anomaly_count > 0:
        parts.append(f"**Accuracy ({quality_scores['accuracy']*100:.0f}%):** {anomaly_count:,} anomalies detected by Isolation Forest.")
    else:
        parts.append(f"**Accuracy (100%):** No anomalies detected.")

    # 4. Validity
    v_score = quality_scores.get("validity", 1.0)
    v_viol  = quality_scores.get("validity_violations", 0)
    if validity_results and validity_results.get("rules_triggered", 0) > 0:
        if v_viol > 0:
            parts.append(f"**Validity ({v_score*100:.0f}%):** {v_viol:,} format/range violations found.")
        else:
            parts.append(f"**Validity (100%):** All format & range checks passed.")
    else:
        parts.append(f"**Validity:** No applicable format/range rules for this dataset.")

    # 5. Uniqueness
    near_dups = quality_scores.get("near_dups", 0)
    u_score   = quality_scores.get("uniqueness", 1.0)
    if near_dups > 0:
        parts.append(f"**Uniqueness ({u_score*100:.0f}%):** {near_dups:,} near-duplicate rows detected.")
    else:
        parts.append(f"**Uniqueness (100%):** No near-duplicate records found.")

    # 6. Timeliness
    if timeliness_results and timeliness_results.get("has_datetime_cols"):
        t_status = quality_scores.get("timeliness_status", "N/A")
        dt_cols  = timeliness_results.get("datetime_columns", [])
        parts.append(f"**Timeliness ({quality_scores['timeliness']*100:.0f}%):** {t_status} — columns: {', '.join(dt_cols[:2])}.")
    else:
        parts.append("**Timeliness:** No datetime columns detected (excluded from score).")

    # Healing
    if healing_actions and "No issues" not in healing_actions[0]:
        parts.append(f"Self-healing **applied** — {rows_removed:,} rows removed/fixed.")
    else:
        parts.append("Self-healing: no corrective actions required.")

    score_label = (
        "🟢 Excellent" if final_score >= 0.9 else
        "🟡 Good"      if final_score >= 0.75 else
        "🟠 Fair"      if final_score >= 0.6 else
        "🔴 Poor"
    )
    parts.append(f"**Overall DQ Score (6 Dimensions): {final_score * 100:.1f}% — {score_label}**")
    return " ".join(parts)


def generate_full_report(
    dataset_name,
    profile,
    anomaly_summary,
    quality_scores,
    healing_actions,
    original_shape,
    cleaned_shape,
    validity_results=None,
    uniqueness_results=None,
    timeliness_results=None,
    consistency_results=None,
):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    W   = DQ_WEIGHTS

    lines = [
        "=" * 65,
        "  AutoDQ-AI — 6-Dimension Data Quality Report",
        f"  Dataset  : {dataset_name}",
        f"  Generated: {now}",
        "=" * 65,
        "",
        "── DATASET OVERVIEW ───────────────────────────────────────",
        f"  Original Shape : {original_shape[0]:,} rows x {original_shape[1]:,} columns",
        f"  Cleaned Shape  : {cleaned_shape[0]:,} rows x {cleaned_shape[1]:,} columns",
        f"  Rows Removed   : {original_shape[0] - cleaned_shape[0]:,}",
        f"  Memory Usage   : {profile.get('memory', 'N/A')}",
        "",
        "── 6-DIMENSION QUALITY SCORES ─────────────────────────────",
        f"  {'Dimension':<18} {'Score':>8}   {'Weight':>8}   {'Weighted':>8}",
        f"  {'-'*18} {'-'*8}   {'-'*8}   {'-'*8}",
    ]

    dims = [
        ("Completeness",  quality_scores["completeness"],  W["completeness"]),
        ("Consistency",   quality_scores["consistency"],   W["consistency"]),
        ("Accuracy",      quality_scores["accuracy"],      W["accuracy"]),
        ("Validity",      quality_scores["validity"],      W["validity"]),
        ("Uniqueness",    quality_scores["uniqueness"],    W["uniqueness"]),
        ("Timeliness",    quality_scores["timeliness"],    W["timeliness"]),
    ]

    for name, score, weight in dims:
        applicable = True
        if name == "Timeliness" and not quality_scores.get("timeliness_applicable", True):
            applicable = False
        note = " (N/A — excluded from score)" if not applicable else ""
        lines.append(f"  {name:<18} {score*100:>7.1f}%   {weight*100:>7.0f}%   {score*weight*100:>7.1f}%{note}")

    lines += [
        f"  {'-'*18} {'-'*8}   {'-'*8}   {'-'*8}",
        f"  {'FINAL SCORE':<18} {quality_scores['final_score']*100:>7.1f}%   {'100%':>8}",
        "",
        "── DIM 1: COMPLETENESS ────────────────────────────────────",
        f"  Score          : {quality_scores['completeness']*100:.1f}%",
        f"  Missing %      : {quality_scores['missing_pct']}%",
    ]
    missing_df = profile.get("missing", pd.DataFrame())
    if missing_df.empty:
        lines.append("  No missing values.")
    else:
        for _, row in missing_df.iterrows():
            lines.append(f"  {row['column']}: {row['missing_count']} missing ({row['missing_pct']}%)")

    lines += [
        "",
        "── DIM 2: CONSISTENCY ─────────────────────────────────────",
        f"  Score          : {quality_scores['consistency']*100:.1f}%",
        f"  Duplicate Rows : {profile['duplicates']['duplicate_count']:,}  ({profile['duplicates']['duplicate_pct']}%)",
    ]
    if consistency_results:
        combined = consistency_results.get("combined", pd.DataFrame())
        lines.append(f"  Cross-Col Rules: {consistency_results.get('rules_triggered', 0)} checked")
        lines.append(f"  Cross-Col Viols: {consistency_results.get('total_violations', 0):,}")
        if not combined.empty:
            for _, row in combined.iterrows():
                lines.append(f"    Rule — {row['rule']}: {row['violations']} violations ({row['violation_pct']}%)")

    lines += [
        "",
        "── DIM 3: ACCURACY (AI Anomaly Detection) ─────────────────",
        f"  Score          : {quality_scores['accuracy']*100:.1f}%",
        f"  Anomalies      : {anomaly_summary.get('anomalies',0):,}  ({anomaly_summary.get('anomaly_pct',0.0)}%)",
        f"  Normal Rows    : {anomaly_summary.get('normal',0):,}",
        "",
        "── DIM 4: VALIDITY ────────────────────────────────────────",
        f"  Score          : {quality_scores['validity']*100:.1f}%",
    ]
    if validity_results:
        lines.append(f"  Rules Triggered: {validity_results.get('rules_triggered',0)}")
        lines.append(f"  Violations     : {validity_results.get('total_violations',0):,}")
        rng = validity_results.get("range_checks", pd.DataFrame())
        if not rng.empty:
            for _, row in rng.iterrows():
                lines.append(f"    Range — {row['column']}: {row['out_of_range']} outside [{row['min_allowed']},{row['max_allowed']}]")
        fmt = validity_results.get("format_checks", pd.DataFrame())
        if not fmt.empty:
            for _, row in fmt.iterrows():
                lines.append(f"    Format — {row['column']} ({row['pattern_type']}): {row['violations']} violations")
    else:
        lines.append("  Not applicable.")

    lines += [
        "",
        "── DIM 5: UNIQUENESS ──────────────────────────────────────",
        f"  Score          : {quality_scores['uniqueness']*100:.1f}%",
    ]
    if uniqueness_results:
        key_cols  = uniqueness_results.get("key_columns", [])
        near_dups = uniqueness_results.get("near_duplicates", {})
        lines.append(f"  Key Columns    : {', '.join(key_cols) if key_cols else 'None'}")
        lines.append(f"  Near-Duplicates: {near_dups.get('near_duplicate_count',0):,} ({near_dups.get('near_duplicate_pct',0.0)}%)")
    else:
        lines.append("  Not applicable.")

    lines += [
        "",
        "── DIM 6: TIMELINESS ──────────────────────────────────────",
        f"  Score          : {quality_scores['timeliness']*100:.1f}% " +
        ("" if quality_scores.get("timeliness_applicable", True) else "(N/A — no datetime columns)"),
    ]
    if timeliness_results and timeliness_results.get("has_datetime_cols"):
        for r in timeliness_results.get("column_results", []):
            f  = r["freshness"]
            fu = r["future"]
            lines.append(f"  {r['column']}: {f.get('status','?')} | Latest: {f.get('max_date','?')} | {f.get('days_since_latest','?')} days ago")
            if fu.get("future_count", 0) > 0:
                lines.append(f"    WARNING: {fu['future_count']} future dates ({fu['future_pct']}%)")
    else:
        lines.append("  No datetime columns detected.")

    lines += [
        "",
        "── SELF-HEALING ACTIONS ───────────────────────────────────",
    ]
    for action in healing_actions:
        lines.append(f"  + {action}")

    lines += [
        "",
        "=" * 65,
        "  AutoDQ-AI — 6-Dimension Self-Healing Data Quality Framework",
        "=" * 65,
    ]
    return "\n".join(lines)
