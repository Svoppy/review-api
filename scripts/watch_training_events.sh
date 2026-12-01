#!/bin/zsh
# Emits one line per notable event in the stage-3 / extra chains (new finished run, chain step, error, chain done).
cd "$(dirname "$0")/.."
state=/tmp/reviewguard_watch_state; touch $state.reports $state.chain
while true; do
  find models/multiseed/repair-paired-v1 models/multiseed/repair-paired-v2 models/multiseed/matched-fresh models/multiseed/mbert-v1 models/multiseed/mdeberta-v1 -name train_report.json 2>/dev/null | sort > $state.reports.new
  comm -13 $state.reports $state.reports.new | sed 's/^/RUN_DONE /'; mv $state.reports.new $state.reports
  grep -h "^\[chain\]\|EXTRA_CHAIN_DONE\|MDEBERTA_FOLLOWUP_DONE" reports/extra-systems/logs/chain.log 2>/dev/null > $state.chain.new
  comm -13 $state.chain $state.chain.new; mv $state.chain.new $state.chain
  for f in $(find models/multiseed/repair-paired-v1 models/multiseed/repair-paired-v2 models/multiseed/matched-fresh models/multiseed/mbert-v1 models/multiseed/mdeberta-v1 -name run.log -mmin -2 2>/dev/null); do grep -l -E "Traceback|Error:|failed assertion" $f >/dev/null && echo "ERROR_IN $f"; done
  pgrep -f run_stage3_training.sh >/dev/null || [ -f $state.s3done ] || { echo "STAGE3_CHAIN_EXITED"; touch $state.s3done; }
  sleep 60
done
