#!/bin/bash
# CLT-Informed Authorship Analysis Runner
#
# Usage:
#   ./run_clt_analysis.sh [target_author_directory] [author_name]
#
# Example:
#   ./run_clt_analysis.sh  # Uses default: Paul's letters
#   ./run_clt_analysis.sh "./Paul versus all authors/pauline_letters" Paul
#   ./run_clt_analysis.sh "./Clement of Rome" "Clement"
#
# This script runs the Central Limit Theorem-informed analysis which:
# 1. Divides texts into sliding windows to create sample distributions
# 2. Computes bootstrap confidence intervals for each feature
# 3. Tests target author vs. population using z-scores and p-values
# 4. Compares confidence interval overlaps with reference authors
# 5. Generates visualizations and detailed JSON results

BASE_PATH="$(dirname "$(readlink -f "$0")")"

# Default to Paul's letters if no arguments provided
TARGET_DIR="${1:-$BASE_PATH/Paul versus all authors/pauline_letters}"
AUTHOR_NAME="${2:-Paul}"

echo "=============================================="
echo "CLT-Informed Authorship Analysis"
echo "=============================================="
echo "Target directory: $TARGET_DIR"
echo "Author name: $AUTHOR_NAME"
echo "Base path: $BASE_PATH"
echo "=============================================="
echo ""

python3 clt_authorship_analysis.py "$TARGET_DIR" "$AUTHOR_NAME" "$BASE_PATH"
