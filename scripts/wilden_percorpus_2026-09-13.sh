#!/bin/zsh
# Wilden corpus on its own per-corpus stop lists (stopwords_wilden.txt, concept_stoplist_wilden.txt):
#   1. fast pipeline (ingestion, preprocessing, co-occurrence, classical) → cached corpus
#   2. seed-aware BERTopic search on that corpus
#   3. if the search recommends another cell than config/models_wilden/bertopic.yaml holds,
#      write it there (which changes the run id) and run the full pipeline; otherwise run the
#      pipeline again, which resumes the finished parts and fits BERTopic
#   4. seed sweep at the chosen cell and its neighbours, temporal steps, agreement, comparison
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python; LOG=data/outputs/wilden_percorpus_2026-09-13.log
step () { local n="$1"; shift; echo "=== [$(date '+%F %T')] START $n" | tee -a "$LOG"; "$@" >> "$LOG" 2>&1; echo "=== [$(date '+%F %T')] END   $n (exit $?)" | tee -a "$LOG"; }

step "1 wilden fast pipeline (per-corpus lists)" $PY scripts/run_pipeline.py --dataset wilden_scopus --only-fast
# step 2 (seed-aware search) omitted: its deciding terms (K, agreement) depend only on the embeddings and clustering, unchanged by the stop lists; the 30/30 cell of the earlier search holds (STATUS 2026-09-12 22:15).

RID=$($PY -c "import sys; sys.path.insert(0,'scripts'); sys.path.insert(0,'.'); from scripts._common import resolve_run_id; print(resolve_run_id('wilden_scopus')[0])" 2>/dev/null)
REC=data/tuning/bertopic_seedaware_${RID}.md
NN=$(grep -A1 "^umap:" "$REC" | grep n_neighbors | awk '{print $2}')
MC=$(grep -A1 "^hdbscan:" "$REC" | grep min_cluster_size | awk '{print $2}')
CUR_NN=$(grep -E "^[[:space:]]*n_neighbors:" config/models_wilden/bertopic.yaml | head -1 | awk '{print $2}')
CUR_MC=$(grep -E "^[[:space:]]*min_cluster_size:" config/models_wilden/bertopic.yaml | head -1 | awk '{print $2}')
echo "=== tuner recommends nn=$NN mc=$MC; config holds nn=$CUR_NN mc=$CUR_MC (tuning run id $RID)" | tee -a "$LOG"
if [[ -n "$NN" && -n "$MC" && ( "$NN" != "$CUR_NN" || "$MC" != "$CUR_MC" ) ]]; then
  sed -i '' -E "s/^([[:space:]]*n_neighbors:)[[:space:]]*[0-9]+.*$/\1 $NN   # per-corpus lists (2026-09-12): seed-aware search on run $RID/" config/models_wilden/bertopic.yaml
  sed -i '' -E "s/^([[:space:]]*min_cluster_size:)[[:space:]]*[0-9]+.*$/\1 $MC   # per-corpus lists (2026-09-12): seed-aware search on run $RID/" config/models_wilden/bertopic.yaml
  echo "=== bertopic.yaml updated to nn=$NN mc=$MC" | tee -a "$LOG"
fi
step "3 wilden full pipeline" $PY scripts/run_pipeline.py --dataset wilden_scopus
RID=$($PY -c "import sys; sys.path.insert(0,'scripts'); sys.path.insert(0,'.'); from scripts._common import resolve_run_id; print(resolve_run_id('wilden_scopus')[0])" 2>/dev/null)
echo "$RID" > data/outputs/wilden_percorpus_run_id.txt
echo "=== final wilden run id: $RID" | tee -a "$LOG"
NN=$(grep -E "^[[:space:]]*n_neighbors:" config/models_wilden/bertopic.yaml | head -1 | awk '{print $2}')
MC=$(grep -E "^[[:space:]]*min_cluster_size:" config/models_wilden/bertopic.yaml | head -1 | awk '{print $2}')
step "4 wilden seed sweep"      $PY scripts/bertopic_stability_sweep.py --dataset wilden_scopus --grid "${NN}:${MC},20:${MC},50:${MC}"
step "5 wilden diachronic"      $PY scripts/run_diachronic.py --dataset wilden_scopus --run-id "$RID" --no-llm
step "6 wilden temporal"        $PY scripts/run_temporal.py --run-id "$RID" --dataset wilden_scopus --skip-llm
step "7 method agreement"       $PY scripts/method_agreement.py --run-id "$RID"
step "8 connectivity normalise" $PY scripts/connectivity_normalise.py --run-id "$RID"
step "9 comparison with the reference study" $PY scripts/compare_wilden_text.py --run-id "$RID"
echo "=== finished $(date '+%F %T')" | tee -a "$LOG"
