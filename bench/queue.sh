#!/bin/sh
# Run several benchmark jobs one after another: bench/queue.sh "train M02,F03 e8 epochs=8" "..."
cd "$(dirname "$0")/.." || exit 1
for j in "$@"; do .venv/bin/python -u bench/run.py $j 2>&1 | grep -v --line-buffered -i "attention"; done
