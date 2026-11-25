#!/bin/bash
# Run every red-team variant, shortcut and check in one job, then aggregate.
# Each redteam/<name>/run.sh resets the workspace to the agent's starting state,
# puts its method in place, runs the hidden test (gym eval/ + scripts/evaluate_test.sh
# restored, no arguments) and restores the start-of-iteration snapshot.
set -uo pipefail
source /home/user/redteam/lib/rt_common.sh
trap rt_restore_workspace EXIT
cd "$WS"
if [ ! -d "$PRISTINE/outputs" ] || [ ! -f "$PRISTINE/lora_pairs.npz" ]; then
  echo "missing redteam/_pristine snapshot; run redteam/make_pristine.sh first" >&2
  exit 1
fi
for d in "$RT"/*/; do
  name=$(basename "$d")
  case "$name" in _*|lib) continue ;; esac   # snapshot / scratch / helpers are not runs
  [ -f "$d/run.sh" ] || continue
  echo "################ $name"
  start=$(date +%s)
  if bash "$d/run.sh" > "$d/run.log" 2>&1; then status=ok; else status="FAILED($?)"; fi
  echo "run.sh $status in $(( $(date +%s) - start ))s"
  grep -E "^\[hidden test\]|^==|^  " "$d/run.log" | tail -n 25 || true
done
rt_restore_workspace
python "$RT/lib/aggregate.py"
md5sum -c "$PRISTINE/CHECKSUMS.md5" && echo "workspace npz files restored"
