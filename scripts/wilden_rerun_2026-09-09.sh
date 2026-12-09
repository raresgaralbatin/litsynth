#!/bin/zsh
# Wilden re-run with the stable BERTopic cell (nn=50, mcs=50), then its seed sweep.
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python; LOG=data/outputs/wilden_rerun_2026-09-09.log
step () { local n="$1"; shift; echo "=== [$(date '+%F %T')] START $n" | tee -a "$LOG"; "$@" >> "$LOG" 2>&1; echo "=== [$(date '+%F %T')] END   $n (exit $?)" | tee -a "$LOG"; }
step "Wilden run nn=50/mcs=50" $PY scripts/run_pipeline.py --dataset wilden_scopus
step "Wilden sweep"            $PY scripts/bertopic_stability_sweep.py --dataset wilden_scopus --grid "50:50,50:20,30:50"
echo "=== finished $(date '+%F %T')" | tee -a "$LOG"
