#!/bin/zsh
# Regenerate the co-occurrence step of the two final runs so that
# community_membership.csv exists and the paper index uses the reported partition.
# classical/ and bertopic/ are left in place and are skipped by the pipeline's resume logic.
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python; LOG=data/outputs/regen_cooc_2026-09-10.log
step () { local n="$1"; shift; echo "=== [$(date '+%F %T')] START $n" | tee -a "$LOG"; "$@" >> "$LOG" 2>&1; echo "=== [$(date '+%F %T')] END   $n (exit $?)" | tee -a "$LOG"; }
rm -rf data/outputs/0db38048f9aa/cooccurrence
step "flow 0db38048f9aa cooc regen"   $PY scripts/run_pipeline.py --dataset csikszentmihalyi_v4
rm -rf data/outputs/5e16a7b09676/cooccurrence
step "wilden 5e16a7b09676 cooc regen" $PY scripts/run_pipeline.py --dataset wilden_scopus
echo "=== finished $(date '+%F %T')" | tee -a "$LOG"
