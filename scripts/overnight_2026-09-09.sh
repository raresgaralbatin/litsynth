#!/bin/zsh
# Overnight chain, 2026-09-09 (approved by the user). Sequential on purpose: the
# single-thread determinism of BERTopic and the timings only hold when nothing
# else competes for the CPU. Every step logs its exit code; a failure does not
# stop the later steps. Log: data/outputs/overnight_2026-09-09.log
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
LOG=data/outputs/overnight_2026-09-09.log
step () {
  local name="$1"; shift
  echo "=== [$(date '+%F %T')] START $name" | tee -a "$LOG"
  "$@" >> "$LOG" 2>&1
  local rc=$?
  echo "=== [$(date '+%F %T')] END   $name (exit $rc)" | tee -a "$LOG"
}
echo "=== overnight chain started $(date '+%F %T')" | tee -a "$LOG"
step "1 flow final run (csikszentmihalyi_v4 → 0db38048f9aa)"   $PY scripts/run_pipeline.py --dataset csikszentmihalyi_v4
step "2 BERTopic seed sweep on the final flow run"              $PY scripts/bertopic_stability_sweep.py --dataset csikszentmihalyi_v4
step "3 tokeniser ablation on the final corpus"                 $PY scripts/benchmark_tokenizers.py --dataset csikszentmihalyi_v4
step "4 Wilden run (wilden_scopus → 70448d0de81c)"              $PY scripts/run_pipeline.py --dataset wilden_scopus
step "5 BERTopic seed sweep on the Wilden run"                  $PY scripts/bertopic_stability_sweep.py --dataset wilden_scopus --grid "30:50,50:20,50:50"
echo "=== overnight chain finished $(date '+%F %T')" | tee -a "$LOG"
