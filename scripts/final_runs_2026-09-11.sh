#!/bin/zsh
# Final runs after the embedding-cache fix and the seed-aware setting choice.
# Flow first (new run id from the changed bertopic.yaml), then its sweep; Wilden follows
# in a second script once its own tuning has been done.
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python; LOG=data/outputs/final_runs_2026-09-11.log
step () { local n="$1"; shift; echo "=== [$(date '+%F %T')] START $n" | tee -a "$LOG"; "$@" >> "$LOG" 2>&1; echo "=== [$(date '+%F %T')] END   $n (exit $?)" | tee -a "$LOG"; }
step "1 flow pipeline, nn=30/mc=20" $PY scripts/run_pipeline.py --dataset csikszentmihalyi_v4
step "2 flow seed sweep"            $PY scripts/bertopic_stability_sweep.py --dataset csikszentmihalyi_v4 --grid "30:20,20:20,15:20"
step "3 wilden seed-aware tuning"   $PY scripts/tune_bertopic_seedaware.py --dataset wilden_scopus --seeds 5
echo "=== finished $(date '+%F %T')" | tee -a "$LOG"
