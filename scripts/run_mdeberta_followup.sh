#!/bin/zsh
# Second encoder control (mDeBERTa-v3-base), queued after run_extra_gpu_chain.sh because the
# GPU must never be shared. Same config/split/seeds as repair-paired-v1. Re-runs both final
# evaluations afterwards so they include mDeBERTa. Resumable via --skip-existing.
set -u
export PYTHONPATH=src
PY=.venv312/bin/python
LOG=reports/extra-systems/logs
while pgrep -f run_extra_gpu_chain.sh > /dev/null; do sleep 120; done
step() {
  local name=$1; shift
  echo "[chain] start $name $(date '+%F %T')"
  "$@" > $LOG/$name.log 2>&1
  echo "[chain] end $name rc=$? $(date '+%F %T')"
}
step mdeberta $PY scripts/run_multiseed_experiments.py --input data/processed/joint_reviews.article30k.jsonl \
  --config configs/model.article30k.mdeberta-v1.yaml --output-root models/multiseed/mdeberta-v1 \
  --report-dir reports/multiseed/mdeberta-v1 --models multitask --train-seeds 11 21 42 --split-seed 42 \
  --skip-existing --python $PY
step eval_fresh_final $PY scripts/evaluate_fresh_test.py
step entity_recurrence_final $PY scripts/analyze_entity_recurrence.py
echo "MDEBERTA_FOLLOWUP_DONE $(date '+%F %T')"
