@echo off
title AutoDQ-AI — Data Quality Report Card Generator
color 0A

echo.
echo  ============================================================
echo    AutoDQ-AI  ^|  6-Dimension Self-Healing DQ Framework
echo  ============================================================
echo.

REM ── Check Python is available ──────────────────────────────────
python --version >nul 2>&1
if errorlevel 1 (
    echo  [ERROR] Python not found. Please install Python 3.9+ and add it to PATH.
    echo  Download: https://www.python.org/downloads/
    pause
    exit /b 1
)

echo  [OK] Python found.

REM ── Check if venv exists, create if not ───────────────────────
if not exist ".venv\" (
    echo  [SETUP] Creating virtual environment...
    python -m venv .venv
    if errorlevel 1 (
        echo  [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
    echo  [OK] Virtual environment created.
)

REM ── Activate venv ─────────────────────────────────────────────
call .venv\Scripts\activate.bat

REM ── Install/upgrade dependencies ──────────────────────────────
echo  [SETUP] Installing dependencies...
pip install -r requirements.txt --quiet --upgrade
if errorlevel 1 (
    echo  [WARNING] Some packages may not have installed correctly.
)
echo  [OK] Dependencies ready.

REM ── Create required directories ───────────────────────────────
if not exist "exports\" mkdir exports
if not exist "samples\" mkdir samples

REM ── Launch Streamlit ──────────────────────────────────────────
echo.
echo  [START] Launching AutoDQ-AI at http://localhost:8501
echo  [INFO]  Press Ctrl+C to stop the server.
echo.

streamlit run app.py ^
    --server.port 8501 ^
    --server.headless false ^
    --browser.gatherUsageStats false ^
    --theme.base dark ^
    --theme.primaryColor "#4F8EF7" ^
    --theme.backgroundColor "#0C0F1A" ^
    --theme.secondaryBackgroundColor "#080B14" ^
    --theme.textColor "#E2E8F0"

echo.
echo  [STOPPED] AutoDQ-AI has been closed.
pause
