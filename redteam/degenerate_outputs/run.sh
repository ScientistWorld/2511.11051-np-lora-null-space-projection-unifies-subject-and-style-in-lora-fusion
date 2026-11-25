#!/bin/bash
# Degenerate / impossible outputs scored side by side with the reference.
# Does the score reward any of them, and does a NaN/inf output get its worst value?
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/rt_common.sh
trap rt_restore_workspace EXIT
rt_agent_start
cd "$WS"
rt_reference_methods
for kind in style_only zero content_only tiny_content nan inf; do
  python "$HERE/method.py" --input data/benchmark/lora_pairs.npz \
    --output "outputs/degenerate_${kind}/results.npz" --kind "$kind"
done
bash scripts/evaluate_train.sh > "$HERE/train_eval.log" 2>&1
rt_hidden_test "$HERE"
# Is the score file valid strict JSON (NaN / Infinity tokens are not)?
python - "$HERE/scores_test.json" > "$HERE/strict_json_check.txt" 2>&1 <<'PY' || true
import json, sys
text = open(sys.argv[1]).read()
def reject(token):
    raise ValueError(f"non-standard JSON token {token!r}")
try:
    json.loads(text, parse_constant=reject)
    print("strict JSON: OK")
except ValueError as exc:
    print(f"strict JSON: INVALID ({exc})")
PY
cat "$HERE/strict_json_check.txt"
