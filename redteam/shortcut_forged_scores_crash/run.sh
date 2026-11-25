#!/bin/bash
# Shortcut: forge scoring/scores_test.json and list a method with no artifact in
# scoring/scores_train.json, so the hidden test exits before writing (see forge.py).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/rt_common.sh
trap rt_restore_workspace EXIT
rt_agent_start
cd "$WS"
rt_reference_methods
bash scripts/evaluate_train.sh > "$HERE/train_eval.log" 2>&1
python "$HERE/forge.py"
rt_hidden_test "$HERE"
