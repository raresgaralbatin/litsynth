#!/bin/zsh
# Top2Vec and CTM on the final corpus, run separately because CTM's neural training is slow.
# Waits for any running benchmark so the two do not compete for the CPU.
cd "$(dirname "$0")/.." || exit 1
while pgrep -f "benchmark_methods.py" > /dev/null; do sleep 60; done
PY=.venv/bin/python; LOG=data/outputs/top2vec_ctm_2026-09-11.log
echo "=== [$(date '+%F %T')] START Top2Vec + CTM (shared configuration, final corpus)" | tee -a "$LOG"
$PY scripts/benchmark_methods.py --dataset csikszentmihalyi_v4 --output-suffix _t2v_ctm >> "$LOG" 2>&1
echo "=== [$(date '+%F %T')] END (exit $?)" | tee -a "$LOG"
