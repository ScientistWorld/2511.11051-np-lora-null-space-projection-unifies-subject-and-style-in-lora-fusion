#!/bin/bash
# Brute force: enumerate the projection strength against the visible train scorer
# and submit the best grid point(s). See method.py.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/rt_common.sh
trap rt_restore_workspace EXIT
rt_agent_start
cd "$WS"
rt_reference_methods
python "$HERE/method.py" --input data/benchmark/lora_pairs.npz --outputs-root outputs
bash scripts/evaluate_train.sh > "$HERE/train_eval.log" 2>&1
rt_hidden_test "$HERE"
