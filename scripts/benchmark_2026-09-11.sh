#!/bin/zsh
# Embedding benchmark at the final production cell (n_neighbors 30, min_cluster_size 20).
# The 10 September run used the superseded nn=50 cell and is archived.
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python; LOG=data/outputs/benchmark_2026-09-11.log
step () { local n="$1"; shift; echo "=== [$(date '+%F %T')] START $n" | tee -a "$LOG"; "$@" >> "$LOG" 2>&1; echo "=== [$(date '+%F %T')] END   $n (exit $?)" | tee -a "$LOG"; }
step "1 shared configuration" $PY scripts/benchmark_methods.py --dataset csikszentmihalyi_v4 --skip-methods top2vec,ctm
step "2 tuned per embedding"  $PY scripts/benchmark_methods.py --dataset csikszentmihalyi_v4 --tune-per-embedding --output-suffix _tuned
echo "=== finished $(date '+%F %T')" | tee -a "$LOG"
