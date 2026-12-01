#!/bin/zsh
# Extra comparison systems (blocks 2-5) + final evaluations. Waits for the stage-3 chain
# to finish, then uses the GPU alone. Each step logs to reports/extra-systems/logs/<step>.log;
# a failed step is reported and the chain continues. Resumable: probes reuse cached
# embeddings, the LLM resumes from its outputs file, mBERT uses --skip-existing.
# Run from repository root:  caffeinate -i ./scripts/run_extra_gpu_chain.sh >> reports/extra-systems/logs/chain.log 2>&1
set -u
export PYTHONPATH=src
PY=.venv312/bin/python
LOG=reports/extra-systems/logs
mkdir -p $LOG

while pgrep -f run_stage3_training.sh > /dev/null; do sleep 120; done
echo "[chain] stage3 not running any more $(date '+%F %T')"

step() {
  local name=$1; shift
  echo "[chain] start $name $(date '+%F %T')"
  "$@" > $LOG/$name.log 2>&1
  echo "[chain] end $name rc=$? $(date '+%F %T')"
}

# repair-paired-v1 seed-11 (first run) was trained while smoke tests shared the GPU: its
# epoch-2 train loss rose 0.353 -> 0.387 (historical runs: ~0.215), so it is quarantined
# and retrained alone. --skip-existing makes the stage-3 script redo only missing runs
# and refresh the aggregate summaries.
BAD=models/multiseed/repair-paired-v1/multitask/seed-11
if [ -f $BAD/train_report.json ] && [ ! -f $BAD/.retrained_alone ]; then
  mkdir -p models/multiseed/_quarantine
  mv $BAD models/multiseed/_quarantine/repair-paired-v1-seed-11-gpu-shared-$(date +%Y%m%d%H%M)
  step stage3_rerun ./scripts/run_stage3_training.sh
  [ -f $BAD/train_report.json ] && touch $BAD/.retrained_alone
fi

step mps_stability $PY scripts/check_mps_encoder_stability.py
step probe_e5 $PY scripts/run_extra_baselines.py probe --encoder e5 --device mps --batch-size 64
step probe_bge $PY scripts/run_extra_baselines.py probe --encoder bge --device mps --batch-size 32
step detectors $PY scripts/run_zero_shot_detectors.py --device mps
step llm_run .venv-mlx/bin/python scripts/run_llm_zero_shot.py run
step llm_collect $PY scripts/run_llm_zero_shot.py collect
step mbert $PY scripts/run_multiseed_experiments.py --input data/processed/joint_reviews.article30k.jsonl \
  --config configs/model.article30k.mbert-v1.yaml --output-root models/multiseed/mbert-v1 \
  --report-dir reports/multiseed/mbert-v1 --models multitask --train-seeds 11 21 42 --split-seed 42 \
  --skip-existing --python $PY
step eval_fresh $PY scripts/evaluate_fresh_test.py
step entity_recurrence $PY scripts/analyze_entity_recurrence.py
echo "EXTRA_CHAIN_DONE $(date '+%F %T')"
