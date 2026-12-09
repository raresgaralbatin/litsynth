#!/bin/zsh
# Re-run of the embedding benchmark after aligning its BERTopic fits with production
# (single-threaded UMAP/HDBSCAN, production vectoriser, outlier reassignment, cached SPECTER).
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python; LOG=data/outputs/experiments_2026-09-10b.log
step () { local n="$1"; shift; echo "=== [$(date '+%F %T')] START $n" | tee -a "$LOG"; "$@" >> "$LOG" 2>&1; echo "=== [$(date '+%F %T')] END   $n (exit $?)" | tee -a "$LOG"; }
step "1 embedding benchmark, shared configuration (aligned)" $PY scripts/benchmark_methods.py --dataset csikszentmihalyi_v4 --skip-methods top2vec,ctm
step "2 embedding benchmark, tuned per embedding (aligned)"  $PY scripts/benchmark_methods.py --dataset csikszentmihalyi_v4 --tune-per-embedding --output-suffix _tuned
echo "=== finished $(date '+%F %T')" | tee -a "$LOG"
