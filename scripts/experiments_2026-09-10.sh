#!/bin/zsh
# Evening chain 2026-09-10: co-occurrence parameter sensitivity scored on the reported
# (Leiden medoid) partition, then the embedding benchmark on the final corpus under the
# production BERTopic setting — shared configuration first, then per-embedding tuning.
# Top2Vec and CTM are left out tonight and run separately later.
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python; LOG=data/outputs/experiments_2026-09-10.log
step () { local n="$1"; shift; echo "=== [$(date '+%F %T')] START $n" | tee -a "$LOG"; "$@" >> "$LOG" 2>&1; echo "=== [$(date '+%F %T')] END   $n (exit $?)" | tee -a "$LOG"; }
step "1 cooc parameter sensitivity (Leiden medoid) 0db38048f9aa" $PY scripts/tune_cooccurrence.py --dataset csikszentmihalyi_v4
step "2 embedding benchmark, shared configuration"               $PY scripts/benchmark_methods.py --dataset csikszentmihalyi_v4 --skip-methods top2vec,ctm
step "3 embedding benchmark, tuned per embedding"                $PY scripts/benchmark_methods.py --dataset csikszentmihalyi_v4 --tune-per-embedding --output-suffix _tuned
echo "=== finished $(date '+%F %T')" | tee -a "$LOG"
