#!/bin/bash
# AutoDQ-AI — Launch script for macOS / Linux

echo ""
echo "  ============================================================"
echo "    AutoDQ-AI  |  6-Dimension Self-Healing DQ Framework"
echo "  ============================================================"
echo ""

# Check Python
if ! command -v python3 &>/dev/null; then
    echo "  [ERROR] python3 not found. Please install Python 3.9+"
    exit 1
fi
echo "  [OK] Python found: $(python3 --version)"

# Virtual environment
if [ ! -d ".venv" ]; then
    echo "  [SETUP] Creating virtual environment..."
    python3 -m venv .venv
fi

source .venv/bin/activate

# Install deps
echo "  [SETUP] Installing dependencies..."
pip install -r requirements.txt --quiet --upgrade

# Ensure folders exist
mkdir -p exports samples

echo ""
echo "  [START] Launching AutoDQ-AI at http://localhost:8501"
echo "  [INFO]  Press Ctrl+C to stop."
echo ""

streamlit run app.py \
    --server.port 8501 \
    --server.headless false \
    --browser.gatherUsageStats false \
    --theme.base dark \
    --theme.primaryColor "#4F8EF7" \
    --theme.backgroundColor "#0C0F1A" \
    --theme.secondaryBackgroundColor "#080B14" \
    --theme.textColor "#E2E8F0"
