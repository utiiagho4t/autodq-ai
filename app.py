"""
app.py  ·  AutoDQ-AI  ·  6-Dimension Self-Healing Data Quality Framework
Enterprise-grade UI — multi-dataset, user-defined rules, dry-run healing,
cross-column consistency, sample datasets, PDF-ready report export.
"""

import io
import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from pathlib import Path

from src.utils              import load_csv, load_file
from src.profiler           import run_full_profile
from src.ai_engine          import detect_anomalies, get_anomaly_summary, get_anomaly_scores_per_column
from src.self_healing       import run_self_healing, HealingRuleStore
from src.validity_checker   import run_validity_checks
from src.uniqueness_checker import run_uniqueness_checks
from src.timeliness_checker import run_timeliness_checks
from src.consistency_checker import run_consistency_checks
from src.report_generator   import (
    compute_quality_score, generate_nlp_summary,
    generate_full_report, DQ_WEIGHTS
)
from src.pdf_report import build_pdf

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  PAGE CONFIG
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
st.set_page_config(
    page_title="AutoDQ-AI",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  DESIGN TOKENS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
DIM_COLORS = {
    "Completeness": "#4F8EF7",
    "Consistency":  "#A78BFA",
    "Accuracy":     "#22D3EE",
    "Validity":     "#FBBF24",
    "Uniqueness":   "#34D399",
    "Timeliness":   "#FB7185",
}

SCORE_COLOR = lambda s: "#34D399" if s >= 0.9 else "#FBBF24" if s >= 0.75 else "#FB923C" if s >= 0.6 else "#F87171"
SCORE_LABEL = lambda s: ("Excellent", "🟢") if s >= 0.9 else (("Good", "🟡") if s >= 0.75 else (("Fair", "🟠") if s >= 0.6 else ("Poor", "🔴")))

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  GLOBAL CSS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
st.markdown("""
<style>
html, body, [class*="css"] { font-family: -apple-system, 'Segoe UI', Inter, sans-serif !important; }
.stApp { background: #0C0F1A; color: #E2E8F0; }
section[data-testid="stSidebar"] { background: #080B14 !important; border-right: 1px solid rgba(255,255,255,0.06) !important; }
section[data-testid="stSidebar"] .block-container { padding: 1.5rem 1rem; }
header[data-testid="stHeader"] { background: transparent; }
.stDeployButton { display: none !important; }
[data-testid="stToolbar"] { display: none !important; }
#MainMenu { display: none !important; }
footer { display: none !important; }
[data-testid="stDecoration"] { display: none !important; }
[data-testid="stStatusWidget"] { display: none !important; }
.block-container { padding: 2rem 2.5rem 3rem 2.5rem !important; max-width: 1600px; }
.hero { display:flex; align-items:center; justify-content:space-between; background:linear-gradient(120deg,#0F1729 0%,#0C0F1A 50%,#0A1020 100%); border:1px solid rgba(79,142,247,0.2); border-radius:16px; padding:32px 40px; margin-bottom:32px; position:relative; overflow:hidden; }
.hero::after { content:''; position:absolute; right:-60px; top:-60px; width:280px; height:280px; background:radial-gradient(circle,rgba(79,142,247,0.08) 0%,transparent 70%); pointer-events:none; }
.hero-badge { display:inline-flex; align-items:center; gap:6px; background:rgba(79,142,247,0.12); border:1px solid rgba(79,142,247,0.3); border-radius:20px; padding:4px 12px; font-size:0.68rem; font-weight:600; letter-spacing:1.5px; color:#4F8EF7; text-transform:uppercase; margin-bottom:14px; font-family:'JetBrains Mono',monospace; }
.hero-badge .dot { width:6px; height:6px; background:#4F8EF7; border-radius:50%; animation:pulse 2s infinite; }
@keyframes pulse { 0%,100%{opacity:1}50%{opacity:0.3} }
.hero h1 { font-size:2.4rem; font-weight:700; color:#F1F5F9; margin:0 0 8px 0; letter-spacing:-0.5px; line-height:1.1; }
.hero h1 span { color:#4F8EF7; }
.hero-sub { font-size:0.88rem; color:#64748B; font-weight:400; line-height:1.6; }
.hero-dims { display:flex; gap:8px; flex-wrap:wrap; margin-top:20px; }
.hero-dim-chip { background:rgba(255,255,255,0.04); border:1px solid rgba(255,255,255,0.08); border-radius:6px; padding:5px 12px; font-size:0.72rem; font-weight:500; color:#94A3B8; font-family:'JetBrains Mono',monospace; }
.section-label { display:flex; align-items:center; gap:10px; margin:32px 0 16px 0; }
.section-label .line { flex:1; height:1px; background:rgba(255,255,255,0.06); }
.section-label .text { font-size:0.68rem; font-weight:600; letter-spacing:2px; text-transform:uppercase; color:#4F8EF7; font-family:'JetBrains Mono',monospace; white-space:nowrap; }
.mcard { background:#0F1624; border:1px solid rgba(255,255,255,0.07); border-radius:12px; padding:20px 22px; position:relative; overflow:hidden; transition:border-color 0.2s,transform 0.15s; }
.mcard:hover { border-color:rgba(79,142,247,0.35); transform:translateY(-1px); }
.mcard .accent-bar { position:absolute; top:0; left:0; right:0; height:3px; border-radius:12px 12px 0 0; }
.mcard .m-label { font-size:0.68rem; font-weight:600; letter-spacing:1px; text-transform:uppercase; color:#475569; margin-bottom:10px; font-family:'JetBrains Mono',monospace; }
.mcard .m-value { font-size:2rem; font-weight:700; line-height:1; letter-spacing:-1px; }
.mcard .m-sub { font-size:0.72rem; color:#475569; margin-top:6px; font-weight:400; }
.mcard .m-progress { margin-top:14px; height:3px; background:rgba(255,255,255,0.06); border-radius:2px; overflow:hidden; }
.mcard .m-progress-fill { height:100%; border-radius:2px; }
.dim-row { display:flex; align-items:center; gap:14px; padding:11px 0; border-bottom:1px solid rgba(255,255,255,0.04); }
.dim-row:last-child { border-bottom:none; }
.dim-dot { width:8px; height:8px; border-radius:50%; flex-shrink:0; }
.dim-name { font-size:0.8rem; font-weight:500; color:#94A3B8; width:110px; flex-shrink:0; }
.dim-bar-track { flex:1; height:5px; background:rgba(255,255,255,0.06); border-radius:3px; overflow:hidden; }
.dim-bar-fill { height:100%; border-radius:3px; }
.dim-pct { font-family:'JetBrains Mono',monospace; font-size:0.78rem; font-weight:500; width:44px; text-align:right; flex-shrink:0; }
.dim-weight { font-family:'JetBrains Mono',monospace; font-size:0.65rem; color:#334155; width:30px; text-align:right; flex-shrink:0; }
.nlp-card { background:#0F1624; border:1px solid rgba(255,255,255,0.07); border-left:3px solid #4F8EF7; border-radius:12px; padding:22px 26px; line-height:1.8; font-size:0.87rem; color:#CBD5E1; }
.nlp-card strong { color:#E2E8F0; font-weight:600; }
.pill { display:inline-flex; align-items:center; gap:6px; background:rgba(79,142,247,0.08); border:1px solid rgba(79,142,247,0.2); border-radius:6px; padding:6px 14px; font-size:0.74rem; color:#93C5FD; font-family:'JetBrains Mono',monospace; margin:4px 4px 4px 0; line-height:1.4; }
.pill-warn { background:rgba(251,191,36,0.08); border-color:rgba(251,191,36,0.25); color:#FDE68A; }
.pill-ok { background:rgba(52,211,153,0.08); border-color:rgba(52,211,153,0.25); color:#6EE7B7; }
.pill-red { background:rgba(248,113,113,0.08); border-color:rgba(248,113,113,0.25); color:#FCA5A5; }
.empty-state { text-align:center; padding:72px 20px; color:#1E293B; }
.empty-state .icon { font-size:3.5rem; margin-bottom:16px; opacity:0.4; }
.empty-state .title { font-size:1.05rem; color:#334155; font-weight:600; margin-bottom:8px; }
.empty-state .sub { font-size:0.8rem; color:#1E293B; font-family:'JetBrains Mono',monospace; }
.stTabs [data-baseweb="tab-list"] { background:#080B14; border:1px solid rgba(255,255,255,0.06); border-radius:10px; padding:5px; gap:3px; }
.stTabs [data-baseweb="tab"] { background:transparent !important; color:#475569 !important; border-radius:7px !important; font-family:'Inter',sans-serif !important; font-size:0.78rem !important; font-weight:500 !important; padding:7px 16px !important; border:none !important; }
.stTabs [aria-selected="true"] { background:#0F1624 !important; color:#E2E8F0 !important; border:1px solid rgba(255,255,255,0.08) !important; }
.stButton > button { background:#4F8EF7 !important; color:#fff !important; border:none !important; border-radius:9px !important; font-family:'Inter',sans-serif !important; font-size:0.85rem !important; font-weight:600 !important; padding:10px 28px !important; transition:all 0.2s !important; box-shadow:0 1px 20px rgba(79,142,247,0.25) !important; }
.stButton > button:hover { background:#3B7FEF !important; box-shadow:0 4px 24px rgba(79,142,247,0.4) !important; transform:translateY(-1px) !important; }
.stDownloadButton > button { background:rgba(255,255,255,0.04) !important; color:#94A3B8 !important; border:1px solid rgba(255,255,255,0.1) !important; border-radius:8px !important; font-size:0.78rem !important; font-family:'JetBrains Mono',monospace !important; }
.stDownloadButton > button:hover { background:rgba(255,255,255,0.08) !important; color:#E2E8F0 !important; }
[data-testid="stFileUploader"] { background:#0F1624 !important; border:1.5px dashed rgba(79,142,247,0.25) !important; border-radius:12px !important; }
[data-testid="stFileUploader"]:hover { border-color:rgba(79,142,247,0.5) !important; }
.compare-table { width:100%; border-collapse:collapse; font-size:0.82rem; }
.compare-table th { background:rgba(79,142,247,0.08); color:#4F8EF7; font-weight:600; padding:11px 16px; text-align:left; font-size:0.7rem; letter-spacing:0.8px; text-transform:uppercase; border-bottom:1px solid rgba(79,142,247,0.15); }
.compare-table td { padding:11px 16px; border-bottom:1px solid rgba(255,255,255,0.04); color:#CBD5E1; }
.compare-table tr:hover td { background:rgba(255,255,255,0.02); }
.score-chip { display:inline-flex; align-items:center; gap:5px; border-radius:5px; padding:3px 10px; font-family:'JetBrains Mono',monospace; font-size:0.75rem; font-weight:600; }
.dry-run-banner { background:rgba(251,191,36,0.06); border:1px solid rgba(251,191,36,0.2); border-radius:10px; padding:14px 18px; margin:12px 0; font-size:0.84rem; color:#FDE68A; }
.sample-btn { display:inline-block; background:rgba(79,142,247,0.1); border:1px solid rgba(79,142,247,0.25); border-radius:8px; padding:8px 16px; font-size:0.78rem; color:#93C5FD; font-family:'JetBrains Mono',monospace; cursor:pointer; margin:4px; }
::-webkit-scrollbar { width:5px; height:5px; }
::-webkit-scrollbar-track { background:transparent; }
::-webkit-scrollbar-thumb { background:rgba(255,255,255,0.1); border-radius:3px; }
</style>
""", unsafe_allow_html=True)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  PLOTLY BASE THEME
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PL = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="#0F1624",
    font=dict(family="Inter, sans-serif", color="#64748B", size=11),
    margin=dict(l=16, r=16, t=44, b=16),
    xaxis=dict(gridcolor="rgba(255,255,255,0.05)", zerolinecolor="rgba(255,255,255,0.08)",
               linecolor="rgba(255,255,255,0.06)", tickfont=dict(size=10)),
    yaxis=dict(gridcolor="rgba(255,255,255,0.05)", zerolinecolor="rgba(255,255,255,0.08)",
               linecolor="rgba(255,255,255,0.06)", tickfont=dict(size=10)),
    hoverlabel=dict(bgcolor="#1E293B", bordercolor="rgba(255,255,255,0.1)",
                    font=dict(family="Inter", size=12, color="#E2E8F0")),
    title_font=dict(size=12, color="#64748B", family="Inter"),
)

SAMPLES_DIR = Path("samples")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  PROCESSING PIPELINE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
@st.cache_data(show_spinner=False, max_entries=10)
def _cached_pipeline(df_bytes: bytes, name: str, contamination: float, dry_run: bool):
    """Heavy ML pipeline – cached by file content hash + settings."""
    import io as _io
    df = pd.read_parquet(_io.BytesIO(df_bytes))

    original_df    = df.copy()
    original_shape = df.shape

    profile             = run_full_profile(df)
    df_anomalies        = detect_anomalies(df, contamination=contamination)
    anomaly_summary     = get_anomaly_summary(df_anomalies)
    anomaly_col_scores  = get_anomaly_scores_per_column(df_anomalies)
    validity_results    = run_validity_checks(df)
    uniqueness_results  = run_uniqueness_checks(df)
    timeliness_results  = run_timeliness_checks(df)
    consistency_results = run_consistency_checks(
        df,
        duplicate_pct=profile["duplicates"]["duplicate_pct"],
    )

    rule_store = HealingRuleStore()
    rule_store.load()
    cleaned_df, healing_actions, rule_store = run_self_healing(
        df_anomalies, rule_store, dry_run=dry_run
    )
    cleaned_shape = cleaned_df.shape

    quality_scores = compute_quality_score(
        original_df, profile["missing"], profile["duplicates"],
        anomaly_summary, validity_results, uniqueness_results,
        timeliness_results, consistency_results,
    )
    nlp_summary = generate_nlp_summary(
        name, quality_scores, anomaly_summary, healing_actions,
        original_shape, cleaned_shape,
        validity_results, uniqueness_results, timeliness_results, consistency_results,
    )
    full_report = generate_full_report(
        name, profile, anomaly_summary, quality_scores, healing_actions,
        original_shape, cleaned_shape,
        validity_results, uniqueness_results, timeliness_results, consistency_results,
    )
    return {
        "name":                name,
        "original_df":         original_df,
        "cleaned_df":          cleaned_df,
        "profile":             profile,
        "anomaly_summary":     anomaly_summary,
        "anomaly_col_scores":  anomaly_col_scores,
        "validity_results":    validity_results,
        "uniqueness_results":  uniqueness_results,
        "timeliness_results":  timeliness_results,
        "consistency_results": consistency_results,
        "quality_scores":      quality_scores,
        "healing_actions":     healing_actions,
        "nlp_summary":         nlp_summary,
        "full_report":         full_report,
        "original_shape":      original_shape,
        "cleaned_shape":       cleaned_shape,
        "dry_run":             dry_run,
        "rule_store_snapshot": rule_store.all_rules(),
    }


def _df_to_bytes(df: pd.DataFrame) -> bytes:
    """Serialise DataFrame to parquet bytes for cache keying."""
    import io as _io
    buf = _io.BytesIO()
    df.to_parquet(buf, index=True)
    return buf.getvalue()


def process_dataset(name, df, contamination, rule_store=None, dry_run=False, **_kwargs):
    """Public entry-point; delegates to the cached pipeline."""
    df_bytes = _df_to_bytes(df)
    return _cached_pipeline(df_bytes, name, contamination, dry_run)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  UI HELPERS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def section(label):
    st.markdown(
        f'<div class="section-label"><div class="line"></div>'
        f'<div class="text">{label}</div>'
        f'<div class="line"></div></div>',
        unsafe_allow_html=True,
    )


def metric_card(label, value, sub="", color="#4F8EF7", pct=None):
    bar_html = ""
    if pct is not None:
        p = max(0, min(100, pct))
        bar_html = f'<div class="m-progress"><div class="m-progress-fill" style="width:{p}%;background:{color};"></div></div>'
    return f"""
    <div class="mcard">
        <div class="accent-bar" style="background:{color};"></div>
        <div class="m-label">{label}</div>
        <div class="m-value" style="color:{color};">{value}</div>
        <div class="m-sub">{sub}</div>
        {bar_html}
    </div>"""


def dim_score_rows(qs):
    dims = [
        ("Completeness", "completeness"),
        ("Consistency",  "consistency"),
        ("Accuracy",     "accuracy"),
        ("Validity",     "validity"),
        ("Uniqueness",   "uniqueness"),
        ("Timeliness",   "timeliness"),
    ]
    html = '<div style="background:#0F1624;border:1px solid rgba(255,255,255,0.07);border-radius:12px;padding:20px 24px;">'
    for label, key in dims:
        score = qs[key]
        pct   = round(score * 100, 1)
        color = DIM_COLORS[label]
        w     = DQ_WEIGHTS[key]
        na    = (key == "timeliness" and not qs.get("timeliness_applicable", True))
        na_note = ' <span style="font-size:0.62rem;color:#334155;">(N/A)</span>' if na else ""
        html += f"""
        <div class="dim-row">
            <div class="dim-dot" style="background:{color};box-shadow:0 0 6px {color}55;"></div>
            <div class="dim-name">{label}{na_note}</div>
            <div class="dim-bar-track">
                <div class="dim-bar-fill" style="width:{pct}%;background:{color};"></div>
            </div>
            <div class="dim-pct" style="color:{color};">{pct:.0f}%</div>
            <div class="dim-weight">{w*100:.0f}%</div>
        </div>"""
    html += '</div>'
    return html


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  CHARTS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def chart_radar(qs):
    dims = ["Completeness","Consistency","Accuracy","Validity","Uniqueness","Timeliness"]
    keys = ["completeness","consistency","accuracy","validity","uniqueness","timeliness"]
    vals = [round(qs[k]*100,1) for k in keys]
    vc, dc = vals+[vals[0]], dims+[dims[0]]
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=vc, theta=dc, fill="toself",
        fillcolor="rgba(79,142,247,0.10)",
        line=dict(color="#4F8EF7", width=2),
        marker=dict(color="#4F8EF7", size=5),
        hovertemplate="%{theta}: <b>%{r:.1f}%</b><extra></extra>",
    ))
    fig.update_layout(
        polar=dict(
            bgcolor="#0F1624",
            radialaxis=dict(visible=True, range=[0,100],
                            gridcolor="rgba(255,255,255,0.06)",
                            linecolor="rgba(255,255,255,0.06)",
                            tickfont=dict(size=9,color="#334155"),
                            tickvals=[25,50,75,100]),
            angularaxis=dict(tickfont=dict(family="Inter",size=11,color="#94A3B8"),
                             gridcolor="rgba(255,255,255,0.06)",
                             linecolor="rgba(255,255,255,0.06)"),
        ),
        showlegend=False, paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#94A3B8"), margin=dict(l=36,r=36,t=36,b=36), height=310,
        title=dict(text="6-Dimension Radar", font=dict(family="Inter",size=11,color="#475569")),
    )
    return fig


def chart_gauge(score):
    color = SCORE_COLOR(score)
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(score*100,1),
        number=dict(suffix="%", font=dict(family="Inter",size=38,color=color), valueformat=".1f"),
        gauge=dict(
            axis=dict(range=[0,100], tickfont=dict(family="Inter",size=9,color="#334155"),
                      tickcolor="rgba(255,255,255,0.0)", dtick=25),
            bar=dict(color=color, thickness=0.20),
            bgcolor="#0F1624", borderwidth=0,
            steps=[dict(range=[0,60],  color="rgba(248,113,113,0.06)"),
                   dict(range=[60,75], color="rgba(251,191,36,0.05)"),
                   dict(range=[75,90], color="rgba(52,211,153,0.04)"),
                   dict(range=[90,100],color="rgba(52,211,153,0.07)")],
            threshold=dict(line=dict(color=color,width=3),thickness=0.78,value=score*100),
        ),
        title=dict(text="Overall Quality Score", font=dict(family="Inter",size=11,color="#475569")),
    ))
    fig.update_layout(height=270, paper_bgcolor="rgba(0,0,0,0)",
                      font=dict(color="#94A3B8"), margin=dict(l=24,r=24,t=52,b=8))
    return fig


def chart_missing(missing_df):
    if missing_df.empty:
        return None
    df = missing_df.sort_values("missing_pct", ascending=True)
    colors = ["#F87171" if v>20 else "#FBBF24" if v>5 else "#4F8EF7" for v in df["missing_pct"]]
    fig = go.Figure(go.Bar(
        x=df["missing_pct"], y=df["column"], orientation="h",
        marker_color=colors,
        text=[f"{v:.1f}%" for v in df["missing_pct"]],
        textposition="outside", textfont=dict(color="#64748B",size=10),
        hovertemplate="<b>%{y}</b><br>Missing: %{x:.1f}%<extra></extra>",
    ))
    fig.update_layout(title="Missing Values by Column",
                      height=max(260, len(df)*30+70), **PL)
    return fig


def chart_anomaly(anomaly_summary):
    normal   = anomaly_summary.get("normal", 0)
    anomalies= anomaly_summary.get("anomalies", 0)
    fig = go.Figure(go.Pie(
        labels=["Normal","Anomaly"], values=[normal, anomalies],
        hole=0.60,
        marker=dict(colors=["#4F8EF7","#F87171"], line=dict(color="#0C0F1A",width=3)),
        textfont=dict(family="Inter",size=11,color="#E2E8F0"),
        hovertemplate="<b>%{label}</b><br>%{value:,} rows (%{percent})<extra></extra>",
        pull=[0, 0.04],
    ))
    fig.update_layout(
        title="Anomaly Distribution", height=280, showlegend=True,
        legend=dict(font=dict(family="Inter",size=11,color="#94A3B8"),
                    bgcolor="rgba(0,0,0,0)", orientation="v",
                    yanchor="middle", y=0.5, xanchor="left", x=1.02),
        paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#94A3B8"),
        margin=dict(l=10,r=80,t=44,b=10),
    )
    return fig


def chart_validity(validity_results):
    range_df  = validity_results.get("range_checks",  pd.DataFrame())
    format_df = validity_results.get("format_checks", pd.DataFrame())
    rows, colors = [], []
    if not range_df.empty:
        for _, r in range_df.iterrows():
            rows.append({"col": r["column"], "pct": r["violation_pct"], "type": "Range"})
            colors.append("#FBBF24")
    if not format_df.empty:
        for _, r in format_df.iterrows():
            rows.append({"col": f"{r['column']} ({r['pattern_type']})", "pct": r["violation_pct"], "type": "Format"})
            colors.append("#FB7185")
    if not rows:
        return None
    df = pd.DataFrame(rows).sort_values("pct", ascending=True)
    fig = go.Figure(go.Bar(
        x=df["pct"], y=df["col"], orientation="h",
        marker_color=colors[:len(df)],
        text=[f"{v:.1f}%" for v in df["pct"]],
        textposition="outside", textfont=dict(color="#64748B",size=10),
        hovertemplate="<b>%{y}</b><br>Violations: %{x:.1f}%<extra></extra>",
    ))
    fig.update_layout(title="Validity Violations (%)",
                      height=max(240, len(df)*30+70), **PL)
    return fig


def chart_consistency(consistency_results):
    combined = consistency_results.get("combined", pd.DataFrame())
    if combined.empty:
        return None
    df = combined.sort_values("violation_pct", ascending=True)
    fig = go.Figure(go.Bar(
        x=df["violation_pct"], y=df["rule"], orientation="h",
        marker_color="#A78BFA",
        text=[f"{v:.1f}%" for v in df["violation_pct"]],
        textposition="outside", textfont=dict(color="#64748B",size=10),
        hovertemplate="<b>%{y}</b><br>Violations: %{x:.1f}%<extra></extra>",
    ))
    fig.update_layout(title="Cross-Column Rule Violations (%)",
                      height=max(200, len(df)*34+70), **PL)
    return fig


def chart_uniqueness(col_df):
    if col_df.empty:
        return None
    df = col_df.sort_values("uniqueness_pct", ascending=True).tail(16)
    colors = ["#34D399" if r==1.0 else "#4F8EF7" if r>=0.5 else "#F87171"
              for r in df["uniqueness_ratio"]]
    fig = go.Figure(go.Bar(
        x=df["uniqueness_pct"], y=df["column"], orientation="h",
        marker_color=colors,
        text=[f"{v:.0f}%" for v in df["uniqueness_pct"]],
        textposition="outside", textfont=dict(color="#64748B",size=10),
        hovertemplate="<b>%{y}</b><br>Uniqueness: %{x:.1f}%<extra></extra>",
    ))
    fig.update_layout(title="Column Uniqueness Ratio",
                      height=max(240, len(df)*28+70), **PL)
    return fig


def chart_timeliness(col_results):
    rows = []
    for r in col_results:
        f = r["freshness"]
        if f.get("min_date") and f.get("max_date"):
            rows.append(dict(col=r["column"], start=f["min_date"], end=f["max_date"],
                             status=f.get("status","?"), days=f.get("days_since_latest",0)))
    if not rows:
        return None
    cmap = {"Fresh":"#34D399","Recent":"#FBBF24","Stale":"#FB923C","Very Stale":"#F87171","Unknown":"#64748B"}
    df = pd.DataFrame(rows)
    fig = go.Figure()
    for _, row in df.iterrows():
        fig.add_trace(go.Bar(
            x=[row["end"]], y=[row["col"]], base=[row["start"]], orientation="h",
            marker_color=cmap.get(row["status"],"#64748B"), showlegend=False,
            hovertemplate=f"<b>{row['col']}</b><br>{row['start']} → {row['end']}<br>Status: {row['status']}<extra></extra>",
        ))
    fig.update_layout(title="Temporal Coverage", height=max(200,len(df)*50+80),
                      barmode="overlay",
                      xaxis=dict(type="date",gridcolor="rgba(255,255,255,0.05)"),
                      yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
                      **{k:v for k,v in PL.items() if k not in ("xaxis","yaxis")})
    return fig


def chart_dtype_distribution(dtypes_df):
    tc = dtypes_df["readable_type"].value_counts()
    fig = go.Figure(go.Bar(
        x=tc.index.tolist(), y=tc.values.tolist(),
        marker_color=["#4F8EF7","#A78BFA","#22D3EE","#34D399","#FBBF24"][:len(tc)],
        text=tc.values.tolist(), textposition="outside",
        textfont=dict(color="#64748B",size=11),
        hovertemplate="<b>%{x}</b>: %{y} columns<extra></extra>",
    ))
    fig.update_layout(title="Column Types", height=240,
                      yaxis=dict(range=[0, max(tc.values)*1.25], **PL.get("yaxis",{})),
                      **{k:v for k,v in PL.items() if k!="yaxis"})
    return fig


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  SIDEBAR
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def render_sidebar():
    st.sidebar.markdown("""
    <div style="padding:8px 4px 24px 4px;">
        <div style="font-size:1.25rem;font-weight:700;color:#E2E8F0;letter-spacing:-0.3px;">◈ AutoDQ-AI</div>
        <div style="font-size:0.7rem;color:#334155;font-family:monospace;margin-top:4px;letter-spacing:0.5px;">6-Dimension · Self-Healing</div>
    </div>
    """, unsafe_allow_html=True)

    # ── Anomaly sensitivity ──
    st.sidebar.markdown('<div style="font-size:0.62rem;font-weight:600;letter-spacing:1.8px;text-transform:uppercase;color:#334155;font-family:monospace;margin-bottom:8px;">Anomaly Sensitivity</div>', unsafe_allow_html=True)
    contamination = st.sidebar.slider("Contamination rate", 0.01, 0.20, 0.05, 0.01,
                                       format="%.2f", label_visibility="collapsed")
    st.sidebar.caption(f"Rate: {contamination:.0%} of rows expected as anomalies")

    # ── Self-healing mode ──
    st.sidebar.markdown('<div style="font-size:0.62rem;font-weight:600;letter-spacing:1.8px;text-transform:uppercase;color:#334155;font-family:monospace;margin:16px 0 8px 0;">Self-Healing Mode</div>', unsafe_allow_html=True)
    dry_run = st.sidebar.toggle("Dry-run (preview only)", value=False)
    if dry_run:
        st.sidebar.caption("⚠ Changes previewed only")
    else:
        st.sidebar.caption("✓ Changes applied to cleaned dataset")

    # ── DQ dimensions legend ──
    st.sidebar.markdown('<div style="font-size:0.62rem;font-weight:600;letter-spacing:1.8px;text-transform:uppercase;color:#334155;font-family:monospace;margin:20px 0 8px 0;">DQ Dimensions</div>', unsafe_allow_html=True)
    for dim, color in DIM_COLORS.items():
        w = DQ_WEIGHTS[dim.lower()]
        st.sidebar.markdown(
            f'<div style="display:flex;align-items:center;justify-content:space-between;'
            f'padding:5px 6px;border-radius:6px;margin-bottom:2px;">'
            f'<div style="display:flex;align-items:center;gap:8px;">'
            f'<div style="width:7px;height:7px;border-radius:50%;background:{color};"></div>'
            f'<span style="font-size:0.78rem;color:#94A3B8;">{dim}</span></div>'
            f'<span style="font-size:0.68rem;color:#334155;">{w*100:.0f}%</span></div>',
            unsafe_allow_html=True)

    return contamination, dry_run


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  DATASET RESULT RENDERER
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def render_dataset_result(result):
    name    = result["name"]
    profile = result["profile"]
    qs      = result["quality_scores"]
    anoms   = result["anomaly_summary"]
    vr      = result["validity_results"]
    ur      = result["uniqueness_results"]
    tr      = result["timeliness_results"]
    cr      = result["consistency_results"]
    oshape  = result["original_shape"]
    cshape  = result["cleaned_shape"]
    dry_run = result.get("dry_run", False)

    if dry_run:
        st.markdown('<div class="dry-run-banner">⚠ <b>Dry-run mode</b> — Self-healing actions below are previewed only. The cleaned dataset reflects the original data unchanged.</div>', unsafe_allow_html=True)

    section("AI Narrative")
    st.markdown(f'<div class="nlp-card">{result["nlp_summary"]}</div>', unsafe_allow_html=True)

    section("Dataset Overview")
    c1,c2,c3,c4,c5,c6 = st.columns(6)
    for col, label, value, sub, color, pct in [
        (c1,"Rows",        f"{oshape[0]:,}",                     "original",           "#4F8EF7", oshape[0]/max(oshape[0],1)*100),
        (c2,"Columns",     f"{oshape[1]:,}",                     "features",           "#A78BFA", None),
        (c3,"Missing",     f"{qs['missing_pct']}%",               "completeness gap",   "#FBBF24", qs["missing_pct"]),
        (c4,"Anomalies",   f"{anoms.get('anomalies',0):,}",       "rows flagged",       "#F87171", anoms.get("anomaly_pct",0)),
        (c5,"Violations",  f"{qs.get('validity_violations',0):,}","validity issues",    "#FB923C", None),
        (c6,"Cleaned Rows",f"{cshape[0]:,}",                     "after self-healing", "#34D399", cshape[0]/max(oshape[0],1)*100),
    ]:
        with col:
            st.markdown(metric_card(label, value, sub, color, pct), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    section("Quality Score Dashboard")
    left, mid, right = st.columns([1, 1, 1.4])
    with left:
        st.plotly_chart(chart_gauge(qs["final_score"]), use_container_width=True, key=f"gauge_{name}")
    with mid:
        st.plotly_chart(chart_radar(qs), use_container_width=True, key=f"radar_{name}")
    with right:
        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
        sl, sr = st.columns(2)
        with sl:
            lbl, ico = SCORE_LABEL(qs["final_score"])
            st.markdown(f"""
            <div style="background:#0F1624;border:1px solid rgba(255,255,255,0.07);border-radius:12px;padding:18px;text-align:center;margin-bottom:10px;">
                <div style="font-size:0.65rem;color:#475569;font-weight:600;letter-spacing:1px;text-transform:uppercase;font-family:'JetBrains Mono',monospace;margin-bottom:8px;">Overall Grade</div>
                <div style="font-size:2rem;margin-bottom:4px;">{ico}</div>
                <div style="font-size:1rem;font-weight:700;color:#E2E8F0;">{lbl}</div>
                <div style="font-size:0.68rem;color:#334155;margin-top:4px;font-family:'JetBrains Mono',monospace;">Score: {qs['final_score']*100:.1f}%</div>
            </div>""", unsafe_allow_html=True)
            removed = oshape[0] - cshape[0]
            st.markdown(f"""
            <div style="background:#0F1624;border:1px solid rgba(255,255,255,0.07);border-radius:12px;padding:18px;text-align:center;">
                <div style="font-size:0.65rem;color:#475569;font-weight:600;letter-spacing:1px;text-transform:uppercase;font-family:'JetBrains Mono',monospace;margin-bottom:8px;">Rows Removed</div>
                <div style="font-size:1.8rem;font-weight:700;color:#FB7185;line-height:1;">{removed:,}</div>
                <div style="font-size:0.68rem;color:#334155;margin-top:4px;">by self-healing</div>
            </div>""", unsafe_allow_html=True)
        with sr:
            st.markdown(f"""
            <div style="background:#0F1624;border:1px solid rgba(255,255,255,0.07);border-radius:12px;padding:18px;text-align:center;margin-bottom:10px;">
                <div style="font-size:0.65rem;color:#475569;font-weight:600;letter-spacing:1px;text-transform:uppercase;font-family:'JetBrains Mono',monospace;margin-bottom:8px;">Key Columns</div>
                <div style="font-size:1.8rem;font-weight:700;color:#34D399;line-height:1;">{len(ur.get('key_columns',[]))}</div>
                <div style="font-size:0.68rem;color:#334155;margin-top:4px;">detected</div>
            </div>""", unsafe_allow_html=True)
            dt_count = len(tr.get("datetime_columns",[]))
            st.markdown(f"""
            <div style="background:#0F1624;border:1px solid rgba(255,255,255,0.07);border-radius:12px;padding:18px;text-align:center;">
                <div style="font-size:0.65rem;color:#475569;font-weight:600;letter-spacing:1px;text-transform:uppercase;font-family:'JetBrains Mono',monospace;margin-bottom:8px;">Date Cols</div>
                <div style="font-size:1.8rem;font-weight:700;color:#FB7185;line-height:1;">{dt_count}</div>
                <div style="font-size:0.68rem;color:#334155;margin-top:4px;">detected</div>
            </div>""", unsafe_allow_html=True)
        st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
        st.markdown(dim_score_rows(qs), unsafe_allow_html=True)

    section("Dimension Insights")
    ca, cb, cc = st.columns(3)
    with ca:
        fig = chart_missing(profile["missing"])
        if fig:
            st.plotly_chart(fig, use_container_width=True, key=f"missing_insight_{name}")
        else:
            st.markdown('<div style="background:#0F1624;border:1px solid rgba(52,211,153,0.2);border-radius:12px;padding:32px;text-align:center;color:#34D399;"><div style="font-size:1.8rem;margin-bottom:8px;">✓</div><div style="font-size:0.85rem;font-weight:600;">No Missing Values</div><div style="font-size:0.72rem;color:#064E3B;margin-top:4px;">Completeness: 100%</div></div>', unsafe_allow_html=True)
    with cb:
        st.plotly_chart(chart_anomaly(anoms), use_container_width=True, key=f"anomaly_insight_{name}")
    with cc:
        fig = chart_consistency(cr)
        if fig:
            st.plotly_chart(fig, use_container_width=True, key=f"consistency_insight_{name}")
        else:
            fig = chart_validity(vr)
            if fig:
                st.plotly_chart(fig, use_container_width=True, key=f"validity_insight_{name}")
            else:
                st.markdown('<div style="background:#0F1624;border:1px solid rgba(52,211,153,0.2);border-radius:12px;padding:32px;text-align:center;color:#34D399;"><div style="font-size:1.8rem;margin-bottom:8px;">✓</div><div style="font-size:0.85rem;font-weight:600;">All Checks Passed</div><div style="font-size:0.72rem;color:#064E3B;margin-top:4px;">No violations detected</div></div>', unsafe_allow_html=True)

    section("Dimension Deep-Dive")
    tabs = st.tabs([
        "◈ Overview", "① Completeness", "② Consistency",
        "③ Accuracy", "④ Validity", "⑤ Uniqueness",
        "⑥ Timeliness", "⚙ Self-Healing", "📄 Report",
    ])

    with tabs[0]:
        r1, r2 = st.columns(2)
        with r1:
            st.markdown("**Column Schema**")
            st.dataframe(profile["dtypes"], use_container_width=True, hide_index=True)
        with r2:
            fig = chart_dtype_distribution(profile["dtypes"])
            if fig: st.plotly_chart(fig, use_container_width=True, key=f"dtype_dist_{name}")

    with tabs[1]:
        st.markdown(f'<div style="display:flex;gap:12px;margin-bottom:20px;"><span class="pill pill-ok">Score: {qs["completeness"]*100:.1f}%</span><span class="pill">Weight: {DQ_WEIGHTS["completeness"]*100:.0f}%</span><span class="pill pill-warn">Missing: {qs["missing_pct"]}%</span></div>', unsafe_allow_html=True)
        if profile["missing"].empty:
            st.success("✅ No missing values — dataset is fully complete.")
        else:
            t1a, t1b = st.columns([1.2,1])
            with t1a:
                st.markdown("**Missing Values by Column**")
                st.dataframe(profile["missing"], use_container_width=True, hide_index=True)
            with t1b:
                fig = chart_missing(profile["missing"])
                if fig: st.plotly_chart(fig, use_container_width=True, key=f"missing_tab_{name}")
        if not profile["statistics"].empty:
            st.markdown("**Summary Statistics**")
            st.dataframe(profile["statistics"].style.format(precision=3), use_container_width=True, hide_index=True)

    with tabs[2]:
        cross_v = qs.get("consistency_cross_violations", 0)
        st.markdown(f'<div style="display:flex;gap:12px;margin-bottom:20px;"><span class="pill pill-ok">Score: {qs["consistency"]*100:.1f}%</span><span class="pill">Weight: {DQ_WEIGHTS["consistency"]*100:.0f}%</span><span class="pill pill-warn">Duplicates: {qs["duplicate_pct"]}%</span><span class="pill pill-warn">Cross-col: {cross_v:,}</span></div>', unsafe_allow_html=True)
        dup = profile["duplicates"]
        dc1,dc2,dc3 = st.columns(3)
        dc1.metric("Duplicate Rows",  f"{dup['duplicate_count']:,}")
        dc2.metric("Duplicate %",     f"{dup['duplicate_pct']}%")
        dc3.metric("Consistency Score", f"{qs['consistency']*100:.1f}%")
        if dup["duplicate_count"] == 0:
            st.success("✅ No duplicate rows detected.")
        else:
            st.warning(f"⚠️ {dup['duplicate_count']:,} duplicate rows removed by self-healing.")
        combined = cr.get("combined", pd.DataFrame())
        if not combined.empty:
            st.markdown("**Cross-Column Rule Violations**")
            t2a, t2b = st.columns([1.2,1])
            with t2a:
                st.dataframe(combined, use_container_width=True, hide_index=True)
            with t2b:
                fig = chart_consistency(cr)
                if fig: st.plotly_chart(fig, use_container_width=True, key=f"consistency_tab_{name}")
        else:
            st.success("✅ No cross-column rule violations detected.")

    with tabs[3]:
        st.markdown(f'<div style="display:flex;gap:12px;margin-bottom:20px;"><span class="pill pill-ok">Score: {qs["accuracy"]*100:.1f}%</span><span class="pill">Weight: {DQ_WEIGHTS["accuracy"]*100:.0f}%</span><span class="pill pill-warn">Anomalies: {anoms.get("anomaly_pct",0)}%</span></div>', unsafe_allow_html=True)
        ac1,ac2,ac3 = st.columns(3)
        ac1.metric("Total Rows",  f"{anoms.get('total',0):,}")
        ac2.metric("Anomalies",   f"{anoms.get('anomalies',0):,}", f"{anoms.get('anomaly_pct',0)}%")
        ac3.metric("Normal Rows", f"{anoms.get('normal',0):,}")
        t3a, t3b = st.columns([1.2,1])
        with t3a:
            if not result["anomaly_col_scores"].empty:
                st.markdown("**Anomaly vs Normal — Column Means**")
                st.dataframe(result["anomaly_col_scores"], use_container_width=True, hide_index=True)
        with t3b:
            st.plotly_chart(chart_anomaly(anoms), use_container_width=True, key=f"anomaly_tab_{name}")

    with tabs[4]:
        st.markdown(f'<div style="display:flex;gap:12px;margin-bottom:20px;"><span class="pill pill-ok">Score: {qs["validity"]*100:.1f}%</span><span class="pill">Weight: {DQ_WEIGHTS["validity"]*100:.0f}%</span><span class="pill pill-warn">Violations: {vr.get("total_violations",0):,}</span></div>', unsafe_allow_html=True)
        vc1,vc2,vc3 = st.columns(3)
        vc1.metric("Rules Triggered",  vr.get("rules_triggered",0))
        vc2.metric("Total Violations", f"{vr.get('total_violations',0):,}")
        vc3.metric("Validity Score",   f"{qs['validity']*100:.1f}%")
        all_clean = vr["range_checks"].empty and vr["format_checks"].empty and vr["dtype_issues"].empty
        if all_clean:
            st.success("✅ All validity checks passed.")
        else:
            t4a, t4b = st.columns([1.2,1])
            with t4a:
                if not vr["range_checks"].empty:
                    st.markdown("**Range Violations**")
                    st.dataframe(vr["range_checks"], use_container_width=True, hide_index=True)
                if not vr["format_checks"].empty:
                    st.markdown("**Format Violations**")
                    st.dataframe(vr["format_checks"], use_container_width=True, hide_index=True)
                if not vr["dtype_issues"].empty:
                    st.markdown("**Type Inconsistencies**")
                    st.dataframe(vr["dtype_issues"], use_container_width=True, hide_index=True)
            with t4b:
                fig = chart_validity(vr)
                if fig: st.plotly_chart(fig, use_container_width=True, key=f"validity_tab_{name}")

    with tabs[5]:
        nd = ur.get("near_duplicates",{})
        st.markdown(f'<div style="display:flex;gap:12px;margin-bottom:20px;"><span class="pill pill-ok">Score: {qs["uniqueness"]*100:.1f}%</span><span class="pill">Weight: {DQ_WEIGHTS["uniqueness"]*100:.0f}%</span><span class="pill pill-warn">Near-Dups: {nd.get("near_duplicate_count",0):,}</span></div>', unsafe_allow_html=True)
        uc1,uc2,uc3 = st.columns(3)
        uc1.metric("Key Columns",     len(ur.get("key_columns",[])))
        uc2.metric("Near-Duplicates", f"{nd.get('near_duplicate_count',0):,}", f"{nd.get('near_duplicate_pct',0)}%")
        uc3.metric("Uniqueness Score",f"{qs['uniqueness']*100:.1f}%")
        kc = ur.get("key_columns",[])
        if kc:
            st.info(f"🔑 Detected key columns: **{', '.join(kc[:5])}**")
        t5a, t5b = st.columns([1,1.2])
        with t5a:
            if not ur["column_uniqueness"].empty:
                st.markdown("**Column Uniqueness Detail**")
                st.dataframe(ur["column_uniqueness"], use_container_width=True, hide_index=True)
        with t5b:
            fig = chart_uniqueness(ur.get("column_uniqueness", pd.DataFrame()))
            if fig: st.plotly_chart(fig, use_container_width=True, key=f"uniqueness_tab_{name}")

    with tabs[6]:
        t_status = qs.get("timeliness_status","N/A")
        applicable = qs.get("timeliness_applicable", True)
        st.markdown(f'<div style="display:flex;gap:12px;margin-bottom:20px;"><span class="pill {"pill-ok" if applicable else ""}">Score: {qs["timeliness"]*100:.1f}% {"" if applicable else "(N/A)"}</span><span class="pill">Weight: {DQ_WEIGHTS["timeliness"]*100:.0f}%</span><span class="pill">Status: {t_status}</span></div>', unsafe_allow_html=True)
        if tr.get("has_datetime_cols"):
            dt_cols = tr.get("datetime_columns",[])
            st.info(f"⏱ Datetime columns detected: **{', '.join(dt_cols)}**")
            t6a, t6b = st.columns([1.2,1])
            with t6a:
                if not tr["summary_df"].empty:
                    st.dataframe(tr["summary_df"], use_container_width=True, hide_index=True)
                for r in tr.get("column_results",[]):
                    fu = r.get("future",{})
                    if fu.get("future_count",0) > 0:
                        st.warning(f"⚠️ **{r['column']}**: {fu['future_count']} future dates ({fu['future_pct']}%) — possible data entry errors.")
            with t6b:
                fig = chart_timeliness(tr.get("column_results",[]))
                if fig: st.plotly_chart(fig, use_container_width=True, key=f"timeliness_tab_{name}")
        else:
            st.info("ℹ️ No datetime columns detected. Timeliness is excluded from the final score.")

    with tabs[7]:
        if dry_run:
            st.markdown('<div class="dry-run-banner">👁 Dry-run — these actions would be applied if dry-run is disabled.</div>', unsafe_allow_html=True)
        st.markdown("**Actions Applied**")
        for action in result["healing_actions"]:
            is_warn = "remov" in action.lower() or "anomal" in action.lower()
            cls = "pill-warn" if is_warn else "pill-ok"
            st.markdown(f'<span class="pill {cls}">{"👁" if dry_run else "✔"} {action}</span>', unsafe_allow_html=True)
        rules = result.get("rule_store_snapshot",{})
        if rules:
            st.markdown("<br>**Adaptive Rule Store** (persisted to exports/healing_rules.json)")
            rule_df = pd.DataFrame([{"column":k,"action":v["action"],"strategy":v["strategy"]} for k,v in rules.items()])
            st.dataframe(rule_df, use_container_width=True, hide_index=True)

    with tabs[8]:
        # ── Visual Report ──────────────────────────────────────────
        st.markdown(
            '<div style="font-size:0.68rem;font-weight:600;letter-spacing:2px;'
            'text-transform:uppercase;color:#4F8EF7;font-family:\'JetBrains Mono\','
            'monospace;margin-bottom:20px;">Visual Summary</div>',
            unsafe_allow_html=True,
        )

        # Row 1 — Score gauge + Radar
        rp1, rp2 = st.columns(2)
        with rp1:
            st.plotly_chart(chart_gauge(qs["final_score"]),
                            use_container_width=True, key=f"rpt_gauge_{name}")
        with rp2:
            st.plotly_chart(chart_radar(qs),
                            use_container_width=True, key=f"rpt_radar_{name}")

        # Row 2 — Dimension score bars (rendered via existing dim_score_rows)
        st.markdown(
            '<div style="font-size:0.75rem;font-weight:600;color:#64748B;'
            'margin:16px 0 8px 0;">6-Dimension Breakdown</div>',
            unsafe_allow_html=True,
        )
        st.markdown(dim_score_rows(qs), unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Row 3 — Missing | Anomaly
        rp3, rp4 = st.columns(2)
        with rp3:
            fig_m = chart_missing(profile["missing"])
            if fig_m:
                st.plotly_chart(fig_m, use_container_width=True, key=f"rpt_missing_{name}")
            else:
                st.success("✅ No missing values detected")
        with rp4:
            st.plotly_chart(chart_anomaly(anoms),
                            use_container_width=True, key=f"rpt_anomaly_{name}")

        # Row 4 — Validity | Uniqueness
        rp5, rp6 = st.columns(2)
        with rp5:
            fig_v = chart_validity(vr)
            if fig_v:
                st.plotly_chart(fig_v, use_container_width=True, key=f"rpt_validity_{name}")
            else:
                st.success("✅ No validity violations detected")
        with rp6:
            fig_u = chart_uniqueness(ur.get("column_uniqueness", pd.DataFrame()))
            if fig_u:
                st.plotly_chart(fig_u, use_container_width=True, key=f"rpt_uniqueness_{name}")
            else:
                st.success("✅ All columns are unique")

        # Row 5 — Consistency | Timeliness
        rp7, rp8 = st.columns(2)
        with rp7:
            fig_c = chart_consistency(cr)
            if fig_c:
                st.plotly_chart(fig_c, use_container_width=True, key=f"rpt_consistency_{name}")
            else:
                st.success("✅ No consistency violations detected")
        with rp8:
            fig_t = chart_timeliness(tr.get("column_results", []))
            if fig_t:
                st.plotly_chart(fig_t, use_container_width=True, key=f"rpt_timeliness_{name}")
            else:
                st.info("ℹ️ No datetime columns — timeliness N/A")

        # ── Text Report ────────────────────────────────────────────
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            '<div style="font-size:0.68rem;font-weight:600;letter-spacing:2px;'
            'text-transform:uppercase;color:#4F8EF7;font-family:\'JetBrains Mono\','
            'monospace;margin-bottom:12px;">Full Text Report</div>',
            unsafe_allow_html=True,
        )
        st.code(result["full_report"], language="")

        # ── PDF Download ────────────────────────────────────────────
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("⬇  Generate & Download PDF Report", key=f"pdf_btn_{name}",
                     use_container_width=True):
            with st.spinner("Rendering PDF with charts… this may take a few seconds"):
                try:
                    chart_fns = {
                        "gauge":       chart_gauge(qs["final_score"]),
                        "radar":       chart_radar(qs),
                        "missing":     chart_missing(profile["missing"]),
                        "anomaly":     chart_anomaly(anoms),
                        "validity":    chart_validity(vr),
                        "uniqueness":  chart_uniqueness(ur.get("column_uniqueness", pd.DataFrame())),
                        "consistency": chart_consistency(cr),
                        "timeliness":  chart_timeliness(tr.get("column_results", [])),
                    }
                    pdf_bytes = build_pdf(result, chart_fns)
                    st.download_button(
                        "📄  Click here to download PDF",
                        data=pdf_bytes,
                        file_name=f"{name}_dq_report.pdf",
                        mime="application/pdf",
                        key=f"pdf_dl_{name}",
                    )
                    st.success("✅ PDF generated successfully!")
                except Exception as e:
                    st.error(f"PDF generation failed: {e}")

    section("Cleaned Dataset")
    st.dataframe(result["cleaned_df"], use_container_width=True)
    buf = io.StringIO()
    result["cleaned_df"].to_csv(buf, index=False)
    st.download_button(
        f"⬇  Download Cleaned CSV — {name}",
        data=buf.getvalue().encode("utf-8"),
        file_name=f"{name}_cleaned.csv",
        mime="text/csv",
        key=f"dl_{name}",
    )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  MULTI-DATASET COMPARISON TABLE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def render_comparison_table(results):
    def chip(score_str):
        try:
            val = float(score_str.replace("%","")) / 100
        except Exception:
            return score_str
        c = SCORE_COLOR(val)
        return f'<span class="score-chip" style="background:{c}18;color:{c};border:1px solid {c}44;">{score_str}</span>'

    header = "<table class='compare-table'><thead><tr>"
    cols = ["Dataset","Rows","Completeness","Consistency","Accuracy","Validity","Uniqueness","Timeliness","Overall"]
    for c in cols:
        header += f"<th>{c}</th>"
    header += "</tr></thead><tbody>"

    rows_html = ""
    for n, r in results.items():
        qs = r["quality_scores"]
        final_score_str = f"{qs['final_score']*100:.1f}%"
        rows_html += "<tr>"
        rows_html += f"<td><b>{n}</b></td>"
        rows_html += f"<td>{r['original_shape'][0]:,}</td>"
        for key in ["completeness","consistency","accuracy","validity","uniqueness","timeliness"]:
            rows_html += f"<td>{chip(f'{qs[key]*100:.1f}%')}</td>"
        rows_html += f"<td>{chip(final_score_str)}</td>"
        rows_html += "</tr>"

    st.markdown(header + rows_html + "</tbody></table>", unsafe_allow_html=True)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  MAIN
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def main():
    contamination, dry_run = render_sidebar()

    # Hero
    has_results = "results" in st.session_state and st.session_state["results"]
    final_score_html = ""
    if has_results:
        scores = [r["quality_scores"]["final_score"] for r in st.session_state["results"].values()]
        avg = np.mean(scores)
        c   = SCORE_COLOR(avg)
        lbl, _ = SCORE_LABEL(avg)
        n_ds = len(scores)
        final_score_html = (
            '<div class="hero-right">'
            f'<div style="font-size:3.2rem;font-weight:700;color:{c};line-height:1;letter-spacing:-2px;">'
            f'{avg*100:.1f}<span style="font-size:1.4rem;font-weight:400;color:{c}88;">%</span></div>'
            f'<div style="font-size:0.7rem;color:{c}88;margin-top:4px;">{lbl}</div>'
            f'<div style="font-size:0.65rem;color:#334155;margin-top:6px;font-family:\'JetBrains Mono\',monospace;">'
            f'avg &middot; {n_ds} dataset{"s" if n_ds>1 else ""}</div>'
            '</div>'
        )

    chips = "".join([f'<div class="hero-dim-chip">{d}</div>' for d in DIM_COLORS])
    st.markdown(f"""
    <div class="hero">
        <div class="hero-left">
            <div class="hero-badge"><div class="dot"></div>Self-Healing Active</div>
            <h1>Auto<span>DQ</span>-AI</h1>
            <div class="hero-sub">
                Enterprise-grade Data Quality Framework<br>
                Isolation Forest · Cross-Column Consistency · Adaptive Rule Engine
            </div>
            <div class="hero-dims">{chips}</div>
        </div>
        {final_score_html}
    </div>""", unsafe_allow_html=True)

    if "results" not in st.session_state:
        st.session_state["results"] = {}

    # ── Upload section ──
    section("Upload Datasets")

    uploaded_files = st.file_uploader(
        "Drop your CSV or Excel files here",
        type=["csv", "xlsx", "xls", "xlsm"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if not uploaded_files and not has_results:
        st.markdown("""
        <div class="empty-state">
            <div class="icon">◈</div>
            <div class="title">No datasets loaded yet</div>
            <div class="sub">Upload your CSV / Excel files to begin</div>
        </div>""", unsafe_allow_html=True)
        return

    if uploaded_files:
        col_btn, col_info = st.columns([1, 4])
        with col_btn:
            run = st.button("▶ Run Pipeline", use_container_width=True)
        with col_info:
            st.caption(
                f'{len(uploaded_files)} file{"s" if len(uploaded_files)>1 else ""} ready · '
                f'Contamination: {contamination:.0%} · '
                f'Dry-run: {"ON" if dry_run else "OFF"}')

        if run:
            datasets, errors = {}, []
            for f in uploaded_files:
                try:
                    datasets[f.name] = load_file(f)
                except Exception as e:
                    errors.append(f"❌ {f.name}: {e}")
            for err in errors:
                st.error(err)
            if not datasets:
                st.error("No valid datasets could be loaded.")
                return

            results   = {}
            total     = len(datasets)
            prog      = st.progress(0, text="Running pipeline…")

            for i, (name, df) in enumerate(datasets.items(), 1):
                with st.spinner(f"Processing {name}…"):
                    results[name] = process_dataset(name, df, contamination, dry_run=dry_run)
                prog.progress(i / total, text=f"Done {i}/{total} — {name}")

            prog.empty()
            st.session_state["results"] = results
            st.rerun()

    # ── Results ──
    if has_results:
        results = st.session_state["results"]
        names   = list(results.keys())

        if len(results) > 1:
            section("Multi-Dataset Comparison")
            render_comparison_table(results)
            st.markdown("<br>", unsafe_allow_html=True)
            ds_tabs = st.tabs([f"  {n}  " for n in names])
            for tab, n in zip(ds_tabs, names):
                with tab:
                    render_dataset_result(results[n])
        else:
            render_dataset_result(results[names[0]])


if __name__ == "__main__":
    main()
