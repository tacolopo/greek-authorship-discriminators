#!/bin/bash
set -euo pipefail

REPO_ROOT="${1:-$HOME/100-BC-to-AD-100-discriminators}"
LOG_DIR="$REPO_ROOT/pipeline_logs"
mkdir -p "$LOG_DIR"

cd "$REPO_ROOT"

echo "Synchronizing repository..."
git pull
echo ""

echo "Stopping any stale analyzers..."
pkill -f authorship_analysis.py 2>/dev/null || true
pkill -f paul_vs_single_authors.py 2>/dev/null || true
pkill -f paul_vs_plato_analysis.py 2>/dev/null || true
pkill -f extract_all_author_features.py 2>/dev/null || true
pkill -f test_discriminators_robustness.py 2>/dev/null || true
echo ""

run_step() {
  local label="$1"
  shift
  echo "=== $label ==="
  "$@" | tee "$LOG_DIR/${label// /_}.log"
  echo ""
}

run_step "authorship_analysis" python3 -u authorship_analysis.py
run_step "paul_vs_single_authors" python3 -u "Paul versus single authors"/paul_vs_single_authors.py
run_step "paul_no_hebrews_vs_single_authors" python3 -u "Paul no Hebrews vs single authors"/paul_no_hebrews_vs_authors.py
run_step "paul_vs_plato" python3 -u paul_vs_plato_analysis.py "$REPO_ROOT"
run_step "extract_all_author_features" python3 -u extract_all_author_features.py "$REPO_ROOT"
run_step "plato_robustness_test" python3 -u test_discriminators_robustness.py "$REPO_ROOT"

echo "Pipeline complete. Logs stored in $LOG_DIR"
