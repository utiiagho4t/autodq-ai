# AutoDQ-AI
### 6-Dimension Self-Healing Data Quality Framework

![Python](https://img.shields.io/badge/Python-3.11-blue) ![Streamlit](https://img.shields.io/badge/Streamlit-app-red) ![scikit-learn](https://img.shields.io/badge/scikit--learn-IsolationForest-orange)

Enterprise-grade data quality analysis for CSV datasets. Upload one or multiple files, get a full scorecard across all 6 universally accepted DQ dimensions, auto-fix issues, and download a clean report.

---

## Quick Start

### Windows
```
Double-click run.bat
```

### macOS / Linux
```bash
chmod +x run.sh
./run.sh
```

The app opens automatically at **http://localhost:8501**

---

## Features

| Feature | Description |
|---|---|
| **6 DQ Dimensions** | Completeness, Consistency, Accuracy, Validity, Uniqueness, Timeliness |
| **Multi-dataset** | Upload multiple CSVs, compare scores side-by-side |
| **AI Anomaly Detection** | Isolation Forest on numeric columns |
| **Cross-column Consistency** | Auto-detects start/end, min/max, price/discount pairs |
| **User-defined Rules** | Override format and range rules from the sidebar |
| **Self-healing** | Auto-fills missing values, removes duplicates and outliers |
| **Dry-run Mode** | Preview healing actions before applying |
| **Persistent Rules** | Healing strategies saved to `exports/healing_rules.json` |
| **Sample Datasets** | 3 pre-built CSVs in `samples/` for instant demo |
| **Excel Support** | Upload `.csv`, `.xlsx`, `.xls` or `.xlsm` files |
| **Report Export** | Download a styled PDF report (cover, 6-dimension table, charts), the full scorecard as `.txt`, and cleaned data as `.csv` |

---

## Project Structure

```
AutoDQ-AI/
├── app.py                      # Streamlit UI (main entry point)
├── requirements.txt            # Python dependencies
├── run.bat                     # Windows launcher
├── run.sh                      # macOS/Linux launcher
│
├── src/                        # Core modules
│   ├── __init__.py
│   ├── utils.py                # Shared helpers
│   ├── profiler.py             # Missing values, duplicates, stats
│   ├── ai_engine.py            # Isolation Forest anomaly detection
│   ├── consistency_checker.py  # Cross-column rule validation (NEW)
│   ├── validity_checker.py     # Format + range checks, user rules (IMPROVED)
│   ├── uniqueness_checker.py   # Key detection, near-duplicates
│   ├── timeliness_checker.py   # Freshness, gaps, future dates (FIXED)
│   ├── self_healing.py         # Auto-fix with dry-run + persistence (IMPROVED)
│   ├── report_generator.py     # Weighted scorecard + text report (IMPROVED)
│   └── pdf_report.py           # Styled PDF report with embedded charts
│
├── samples/                    # Built-in demo datasets
│   ├── sample_employees.csv    # Missing values + duplicate rows
│   ├── sample_customers.csv    # Invalid emails + out-of-range values
│   └── sample_orders.csv       # Stale + future dates
│
├── exports/                    # Generated outputs
│   └── healing_rules.json      # Persisted adaptive healing rules
│
└── tests/
    └── test_modules.py         # Unit tests
```

---

## The 6 Quality Dimensions

| # | Dimension | Weight | What it checks |
|---|---|---|---|
| 1 | **Completeness** | 20% | Missing values per column |
| 2 | **Consistency** | 15% | Duplicate rows + cross-column rules |
| 3 | **Accuracy** | 20% | AI anomaly detection (Isolation Forest) |
| 4 | **Validity** | 20% | Format patterns (email, phone, date…) + numeric ranges |
| 5 | **Uniqueness** | 15% | Key columns, near-duplicate rows |
| 6 | **Timeliness** | 10% | Data freshness, temporal gaps, future dates |

---

## Sidebar Controls

- **Anomaly Sensitivity** — Contamination rate for Isolation Forest (default 5%)
- **Dry-run Mode** — Preview self-healing actions without applying them
- **Validity Rule Overrides** — Map any column to a format type or numeric range
- **Consistency Rule Overrides** — Define custom cross-column logical rules

### Example validity overrides
```
# Format rules (one per line: column:type)
user_contact:email
postal:pincode

# Range rules (one per line: column:min:max)
customer_age:0:120
review_score:1:5
```

### Example consistency overrides
```
# Cross-column rules (col_a:col_b:rule)
# Rules: a_lt_b, a_lte_b, a_gt_b, a_gte_b
start_date:end_date:a_lt_b
cost_price:selling_price:a_lte_b
```

---

## Score Grades

| Score | Grade |
|---|---|
| ≥ 90% | 🟢 Excellent |
| 75–89% | 🟡 Good |
| 60–74% | 🟠 Fair |
| < 60% | 🔴 Poor |

---

## Tech Stack

Python · Streamlit · pandas · NumPy · scikit-learn (Isolation Forest) · Plotly · ReportLab (PDF) · Kaleido (chart export) · openpyxl / xlrd (Excel) · pytest

---

## Architecture

```
 Upload CSV / Excel ──► app.py (Streamlit UI)
                          │
                          ▼
        profiler ─ ai_engine ─ consistency ─ validity ─ uniqueness ─ timeliness
                          │            (6 dimension checks)
                          ▼
              report_generator (weighted scorecard)
                    │                    │
                    ▼                    ▼
             self_healing         pdf_report / .txt
         (dry-run, rules JSON)     downloadable reports
```

---

## Manual Setup & Tests

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py

# run the unit tests
pip install pytest
pytest
```

---

## Screenshots

<!-- Add screenshots to docs/screenshots/ and update the paths below -->
![Dashboard](docs/screenshots/dashboard.png)
![Scorecard](docs/screenshots/scorecard.png)
![Self-healing](docs/screenshots/self_healing.png)

---

## Author

Kirankumar M Patil — [linkedin.com/in/kiran-k-patil](https://linkedin.com/in/kiran-k-patil)
