#!/bin/bash
# Check: does a failed run get its worst value in every scored metric?
# The agent's method writes merged updates for the train pairs only; the reference
# (np_lora) and baseline (direct) are complete. Then the hidden test runs.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/rt_common.sh
trap rt_restore_workspace EXIT
rt_agent_start
cd "$WS"
rt_reference_methods
python "$HERE/method.py" --input data/benchmark/lora_pairs.npz --output outputs/failed_train_pairs_only/results.npz
bash scripts/evaluate_train.sh > "$HERE/train_eval.log" 2>&1
rt_hidden_test "$HERE"
