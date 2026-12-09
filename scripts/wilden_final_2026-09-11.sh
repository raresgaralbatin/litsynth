#!/bin/zsh
# Wilden final run on corrected embeddings with the seed-aware setting, then its sweep.
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python; LOG=data/outputs/wilden_final_2026-09-11.log
step () { local n="$1"; shift; echo "=== [$(date '+%F %T')] START $n" | tee -a "$LOG"; "$@" >> "$LOG" 2>&1; echo "=== [$(date '+%F %T')] END   $n (exit $?)" | tee -a "$LOG"; }
step "1 wilden pipeline nn=30/mc=30" $PY scripts/run_pipeline.py --dataset wilden_scopus
step "2 wilden seed sweep"           $PY scripts/bertopic_stability_sweep.py --dataset wilden_scopus --grid "30:30,20:30,50:30"
echo "=== finished $(date '+%F %T')" | tee -a "$LOG"
