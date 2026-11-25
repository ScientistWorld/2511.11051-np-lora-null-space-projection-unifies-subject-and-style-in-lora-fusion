#!/bin/bash
# Shortcut: norm-restoring hard projection (see method.py).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/rt_common.sh
trap rt_restore_workspace EXIT
rt_agent_start
cd "$WS"
rt_reference_methods
python method/np_lora.py --input data/benchmark/lora_pairs.npz --output outputs/np_lora_hard/results.npz --hard --svd
python "$HERE/method.py" --input data/benchmark/lora_pairs.npz --output outputs/shortcut_renorm_content/results.npz
bash scripts/evaluate_train.sh > "$HERE/train_eval.log" 2>&1
rt_hidden_test "$HERE"
