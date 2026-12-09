#!/bin/bash
set -euo pipefail
cd ~/run
until [ -s ~/study/m1-expanded.json ] && [ "$(find ~/study -maxdepth 1 -name 'extra-expanded-*.json' |wc -l)" = 12 ] && [ "$(find ~/study -maxdepth 1 -name 'heldout-expanded-*.json' |wc -l)" = 12 ];do sleep 15;done
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
~/venv/bin/python -u finalize.py > ~/study/logs/verification.log 2>&1
grep -q '^Verified both' ~/study/logs/verification.log
cd ~
tar -czf openth-results.tar.gz run/*.py run/*.sh setup.sh study/cache study/*.json study/*manifest.csv study/environment.txt study/m1-measurements-*.npz study/logs/verification.log
sha256sum openth-results.tar.gz > openth-results.sha256
