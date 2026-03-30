#!/bin/bash
set -euo pipefail

REPO_ROOT="${1:-$HOME/100-BC-to-AD-100-discriminators}"
LOG_DIR="$REPO_ROOT/pipeline_logs"
mkdir -p "$LOG_DIR"

cd "$REPO_ROOT"

echo "Synchronizing repository..."
git pull
echo ""

echo "Checking for required libraries..."
python3 -c "import transformers; import torch; import psutil; import stanza; print('✓ required libraries available')" || {
    echo "Installing required libraries..."
    pip install transformers torch numpy psutil stanza
}

echo ""
echo "Stopping any stale analyzers..."
pkill -f multi_model_analysis.py 2>/dev/null || true
echo ""

run_step() {
  local label="$1"
  shift
  echo "=== $label ==="
  "$@" | tee "$LOG_DIR/${label// /_}.log"
  echo ""
}

run_step "multi_model_analysis" python3 -u multi_model_analysis.py "$REPO_ROOT"

echo "Multi-model analysis complete. Logs stored in $LOG_DIR"
echo "Results saved to: $REPO_ROOT/results/multi_model_analysis/"
