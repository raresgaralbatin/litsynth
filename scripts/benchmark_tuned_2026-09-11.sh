#!/bin/zsh
# Per-encoder tuned benchmark with the seed-aware tuner (20 cells x 5 seeds per encoder,
# then 30 seeds at the chosen cell). Waits for the Top2Vec/CTM run to finish first.
cd "$(dirname "$0")/.." || exit 1
while pgrep -f "top2vec_ctm_2026-09-11.sh|benchmark_methods.py" > /dev/null; do sleep 60; done
PY=.venv/bin/python; LOG=data/outputs/benchmark_tuned_2026-09-11.log
echo "=== [$(date '+%F %T')] START tuned per encoder, seed-aware" | tee -a "$LOG"
$PY scripts/benchmark_methods.py --dataset csikszentmihalyi_v4 --tune-per-embedding --output-suffix _tuned >> "$LOG" 2>&1
echo "=== [$(date '+%F %T')] END (exit $?)" | tee -a "$LOG"
