#!/bin/bash
set -euo pipefail

REPO_ROOT="${1:-$HOME/100-BC-to-AD-100-discriminators}"
LOG_DIR="$REPO_ROOT/pipeline_logs"
LOG_FILE="$LOG_DIR/run_all_vm.log"
mkdir -p "$LOG_DIR"

# Mirror all stdout/stderr to a rolling log so disconnections won't lose output
exec > >(tee -a "$LOG_FILE") 2>&1

cd "$REPO_ROOT"

echo "[run_all_vm] Starting combined pipeline at $(date)"

# Activate or create venv
if [ -d "$HOME/venv" ]; then
  source "$HOME/venv/bin/activate"
else
  python3 -m venv "$HOME/venv"
  source "$HOME/venv/bin/activate"
fi

python3 -m pip install -q --upgrade pip
python3 -m pip install -q transformers torch stanza cltk numpy pandas scikit-learn matplotlib seaborn scipy psutil

# Pre-download stanza grc_proiel models (tokenize,pos)
python3 - <<'PYCODE'
import stanza
stanza.download('grc', package='proiel', processors='tokenize,pos', verbose=False)
PYCODE

# Ensure env vars for non-interactive CLTK
export CLTK_INTERACTIVE=FALSE

# Sync repo
git fetch origin
if [ -n "$(git status --porcelain)" ]; then
    echo "WARNING: Uncommitted changes detected. Stashing..."
    git stash
fi
git pull

run_step() {
  local label="$1"; shift
  echo "[run_all_vm] === $label ==="
  "$@" | tee "$LOG_DIR/${label// /_}.log"
  echo ""
}

# Core CLTK pipeline
run_step "authorship_pipeline" bash run_full_pipeline_vm.sh

# Multi-model pipeline (embedding + tagger + classical features)
run_step "multi_model_analysis" bash run_multi_model_analysis.sh

echo "[run_all_vm] Completed at $(date)"
