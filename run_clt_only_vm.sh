#!/bin/bash
# CLT-Only Analysis for Google Cloud VM
# Self-contained - does NOT require main authorship analysis
#
# Usage:
#   ./run_clt_only_vm.sh [repo_path]

set -euo pipefail

REPO_URL="https://github.com/tacolopo/100-BC-to-AD-100-discriminators.git"
REPO_ROOT="${1:-$HOME/100-BC-to-AD-100-discriminators}"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

echo "========================================================"
echo "CLT-INFORMED AUTHORSHIP ANALYSIS (STANDALONE)"
echo "========================================================"
echo "Repository: $REPO_ROOT"
echo "Timestamp: $TIMESTAMP"
echo "========================================================"
echo ""

# Clone repo if it doesn't exist, otherwise pull latest
if [ ! -d "$REPO_ROOT" ]; then
    echo "Cloning repository..."
    git clone "$REPO_URL" "$REPO_ROOT"
else
    echo "Updating repository..."
    cd "$REPO_ROOT"
    git pull
fi

cd "$REPO_ROOT"

# Create output directories
echo "Creating output directories..."
mkdir -p "$REPO_ROOT/clt_results"
mkdir -p "$REPO_ROOT/pipeline_logs"
echo ""

PAUL_DIR="$REPO_ROOT/Paul versus all authors/pauline_letters"
CLT_LOG="$REPO_ROOT/pipeline_logs/clt_analysis_$TIMESTAMP.log"

echo "========================================================"
echo "Running CLT Analysis on Paul's Letters"
echo "========================================================"
echo "Target: $PAUL_DIR"
echo "Log: $CLT_LOG"
echo ""
echo "Features being analyzed:"
echo "  - 19 particle frequencies"
echo "  - 9 case ending frequencies"
echo "  - 4 verb ending frequencies"
echo "  - 28 phonetic features (vowels, clusters, diphthongs)"
echo "  - 8 vocabulary metrics"
echo "  - 25 word length features"
echo "  - 50 top character 2-grams (discovered from corpus)"
echo "  - 50 top character 3-grams (discovered from corpus)"
echo "  - 50 top character 4-grams (discovered from corpus)"
echo "  - 30 top word 2-grams (discovered from corpus)"
echo "  - 30 top word 3-grams (discovered from corpus)"
echo "  = 303 TOTAL FEATURES"
echo ""

python3 -u clt_authorship_analysis.py "$PAUL_DIR" "Paul" "$REPO_ROOT" 2>&1 | tee "$CLT_LOG"

echo ""
echo "========================================================"
echo "CLT ANALYSIS COMPLETE"
echo "========================================================"
echo "Finished: $(date)"
echo ""
echo "OUTPUT FILES:"
echo "  $REPO_ROOT/clt_analysis_Paul.json           <- Full statistical data"
echo "  $REPO_ROOT/clt_analysis_Paul_REPORT.md      <- DETAILED FINDINGS REPORT"
echo "  $REPO_ROOT/clt_results/"
echo "    - z_score_distribution.png"
echo "    - feature_comparison.png"
echo "    - ci_overlap_heatmap.png"
echo "    - effect_sizes.png"
echo ""
echo "Log: $CLT_LOG"
echo "========================================================"
