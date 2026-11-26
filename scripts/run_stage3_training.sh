#!/bin/zsh
# Stage 3 training chain (resumable via --skip-existing). Run from repository root.
set -euo pipefail
export PYTHONPATH=src
PY=.venv312/bin/python
for v in v1 v2; do
  if [ $v = v1 ]; then IN=data/processed/joint_reviews.article30k.jsonl; else IN=data/processed/joint_reviews.article30k.v2.jsonl; fi
  $PY scripts/run_multiseed_experiments.py --input $IN --config configs/model.article30k.repair-paired.yaml \
    --output-root models/multiseed/repair-paired-$v --report-dir reports/multiseed/repair-paired-$v \
    --models multitask --train-seeds 11 21 42 --split-seed 42 --skip-existing --python $PY
done
$PY scripts/run_multiseed_experiments.py --input data/processed/joint_reviews.article30k.v2.matched-both-labels.jsonl \
  --config configs/model.article30k.matched-fresh.yaml \
  --split-dir reports/group-heldout/article30k-v2-common-label-product-seed42 \
  --output-root models/multiseed/matched-fresh --report-dir reports/multiseed/matched-fresh \
  --models multitask single-task-sentiment single-task-authenticity --train-seeds 11 21 42 \
  --split-seed 42 --skip-existing --skip-test-evaluation --python $PY
echo STAGE3_DONE
