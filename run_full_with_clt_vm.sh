#!/bin/bash
# Full Analysis Pipeline with CLT-Informed Analysis for Google Cloud VM
#
# This script runs:
# 1. Main authorship analysis (generates discriminative features)
# 2. Paul vs single authors comparison
# 3. Paul vs Plato comparison  
# 4. CLT-informed analysis on Paul's letters
#
# Usage:
#   ./run_full_with_clt_vm.sh [repo_path]
#
# Output:
#   - results/                    : Main discriminative features
#   - clt_results/                : CLT visualizations (PNG files)
#   - clt_analysis_Paul.json      : Detailed CLT statistics
#   - pipeline_logs/              : Logs from each step

set -euo pipefail

REPO_URL="https://github.com/tacolopo/100-BC-to-AD-100-discriminators.git"
REPO_ROOT="${1:-$HOME/100-BC-to-AD-100-discriminators}"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

echo "========================================================"
echo "FULL AUTHORSHIP ANALYSIS PIPELINE WITH CLT"
echo "========================================================"
echo "Repository: $REPO_ROOT"
echo "Timestamp: $TIMESTAMP"
echo "========================================================"
echo ""

# Clone repo if it doesn't exist, otherwise pull latest
if [ ! -d "$REPO_ROOT" ]; then
    echo "Cloning repository..."
    git clone "$REPO_URL" "$REPO_ROOT"
    echo ""
else
    echo "Synchronizing repository..."
    cd "$REPO_ROOT"
    git pull
    echo ""
fi

cd "$REPO_ROOT"

# Create all output directories
echo "Creating output directories..."
mkdir -p "$REPO_ROOT/results"
mkdir -p "$REPO_ROOT/results documentation"
mkdir -p "$REPO_ROOT/clt_results"
mkdir -p "$REPO_ROOT/pipeline_logs"
echo ""

LOG_DIR="$REPO_ROOT/pipeline_logs"
echo "Log directory: $LOG_DIR"
echo ""

echo "Stopping any stale processes..."
pkill -f authorship_analysis.py 2>/dev/null || true
pkill -f paul_vs_single_authors.py 2>/dev/null || true
pkill -f paul_vs_plato_analysis.py 2>/dev/null || true
pkill -f clt_authorship_analysis.py 2>/dev/null || true
sleep 2
echo ""

run_step() {
    local label="$1"
    local logfile="$LOG_DIR/${label// /_}_$TIMESTAMP.log"
    shift
    echo "========================================================"
    echo "STEP: $label"
    echo "Started: $(date)"
    echo "Log: $logfile"
    echo "========================================================"
    
    if "$@" 2>&1 | tee "$logfile"; then
        echo ""
        echo "✓ $label completed successfully"
    else
        echo ""
        echo "✗ $label failed with exit code $?"
        echo "Check log: $logfile"
    fi
    echo ""
}

echo "========================================================"
echo "PHASE 1: MAIN AUTHORSHIP ANALYSIS"
echo "========================================================"
echo "This generates the discriminative features needed for subsequent analyses."
echo ""

run_step "authorship_analysis" python3 -u authorship_analysis.py

if [ ! -f "$REPO_ROOT/results/best_discriminative_features.json" ]; then
    echo "ERROR: Discriminative features not generated. Cannot continue."
    exit 1
fi

echo "========================================================"
echo "PHASE 2: PAUL COMPARISONS"
echo "========================================================"
echo ""

run_step "paul_vs_single_authors" python3 -u "Paul versus single authors/paul_vs_single_authors.py"
run_step "paul_no_hebrews" python3 -u "Paul no Hebrews vs single authors/paul_no_hebrews_vs_authors.py"
run_step "paul_vs_plato" python3 -u paul_vs_plato_analysis.py "$REPO_ROOT"

echo "========================================================"
echo "PHASE 3: CLT-INFORMED ANALYSIS"
echo "========================================================"
echo "Applying Central Limit Theorem principles:"
echo "  - Sliding window sampling (500 words, 250 step)"
echo "  - Bootstrap confidence intervals (1000 iterations)"
echo "  - Z-score hypothesis testing vs population"
echo "  - CI overlap comparisons with all authors"
echo ""

PAUL_DIR="$REPO_ROOT/Paul versus all authors/pauline_letters"
CLT_LOG="$LOG_DIR/clt_analysis_$TIMESTAMP.log"

echo "Target: Paul's letters ($PAUL_DIR)"
echo "Log: $CLT_LOG"
echo ""

python3 -u clt_authorship_analysis.py "$PAUL_DIR" "Paul" "$REPO_ROOT" 2>&1 | tee "$CLT_LOG"

echo ""
echo "========================================================"
echo "PIPELINE COMPLETE"
echo "========================================================"
echo "Finished: $(date)"
echo ""
echo "OUTPUT FILES:"
echo "========================================================"
echo ""
echo "Main Analysis Results:"
echo "  $REPO_ROOT/results/best_discriminative_features.json"
echo "  $REPO_ROOT/results/author_info.json"
echo "  $REPO_ROOT/results documentation/analysis_report.md"
echo ""
echo "Paul Comparison Results:"
echo "  $REPO_ROOT/Paul versus single authors/paul_vs_authors_analysis.json"
echo "  $REPO_ROOT/Paul no Hebrews vs single authors/paul_no_hebrews_analysis.json"
echo "  $REPO_ROOT/paul_vs_plato_results.json"
echo ""
echo "CLT Analysis Results:"
echo "  $REPO_ROOT/clt_analysis_Paul.json           <- Full statistical data (JSON)"
echo "  $REPO_ROOT/clt_analysis_Paul_REPORT.md      <- DETAILED FINDINGS REPORT"
echo "  $REPO_ROOT/clt_results/                     <- Visualizations"
echo "    - z_score_distribution.png"
echo "    - feature_comparison.png"
echo "    - ci_overlap_heatmap.png"
echo "    - effect_sizes.png"
echo ""
echo "Logs:"
echo "  $LOG_DIR/"
echo ""
echo "========================================================"
echo "KEY CLT FINDINGS (from log):"
echo "========================================================"
grep -A 50 "RESULTS:" "$CLT_LOG" 2>/dev/null | head -60 || echo "(See full log for results)"
echo ""
