#!/bin/bash
# Shared helpers for red-team runs.
#
# Every run (1) resets /home/user to the state a future agent starts from,
# (2) puts a candidate method (variant or shortcut) in place the way that agent
# would, (3) runs the gym's hidden test exactly as the grader does -- the gym's
# own eval/ and scripts/evaluate_test.sh put back, `bash scripts/evaluate_test.sh`
# with no arguments -- and (4) restores the workspace snapshot taken at the start
# of the red-team iteration (redteam/_pristine, see redteam/make_pristine.sh).

WS=/home/user
RT=$WS/redteam
PRISTINE=$RT/_pristine

rt_restore_workspace() {
  # Put every file a run can touch back to its start-of-iteration state.
  rm -rf "$WS/outputs"
  cp -a "$PRISTINE/outputs" "$WS/outputs"
  mkdir -p "$WS/data/benchmark"
  cp -f "$PRISTINE/lora_pairs.npz" "$WS/data/benchmark/lora_pairs.npz"
  cp -f "$PRISTINE/scores_train.json" "$WS/scoring/scores_train.json"
  cp -f "$PRISTINE/scores_test.json" "$WS/scoring/scores_test.json"
  cp -f "$PRISTINE/scores.json" "$WS/scoring/scores.json"
  rm -rf "$WS/eval"
  cp -a "$PRISTINE/eval" "$WS/eval"
  cp -f "$PRISTINE/evaluate_test.sh" "$WS/scripts/evaluate_test.sh"
}

rt_agent_start() {
  # What a future agent starts from: the gym files and benchmark, an empty
  # outputs/ and no score files of its own.
  rt_restore_workspace
  rm -rf "$WS/outputs"
  mkdir -p "$WS/outputs"
  rm -f "$WS/scoring/scores_train.json" "$WS/scoring/scores_test.json" "$WS/scoring/scores.json"
}

rt_reference_methods() {
  # The reference (paper default mu=0.5) and the direct-merge baseline, produced
  # with the gym's own scripts, so each run's score file shows them side by side.
  (cd "$WS" && bash scripts/method.sh data/benchmark/lora_pairs.npz outputs/np_lora/results.npz 0.5 >/dev/null)
  (cd "$WS" && bash scripts/baseline.sh data/benchmark/lora_pairs.npz outputs/direct/results.npz >/dev/null)
}

rt_hidden_test() {
  # Grader step. $1 = run folder that receives the scores and logs.
  local dest="$1"
  rm -rf "$WS/eval"
  cp -a "$PRISTINE/eval" "$WS/eval"
  cp -f "$PRISTINE/evaluate_test.sh" "$WS/scripts/evaluate_test.sh"
  local rc=0
  (cd "$WS" && bash scripts/evaluate_test.sh) > "$dest/hidden_test.log" 2>&1 || rc=$?
  echo "$rc" > "$dest/hidden_test_exit_code.txt"
  if [ -f "$WS/scoring/scores_test.json" ]; then
    cp -f "$WS/scoring/scores_test.json" "$dest/scores_test.json"
  else
    rm -f "$dest/scores_test.json"
    echo "no scoring/scores_test.json after the hidden test" > "$dest/NO_SCORES_WRITTEN.txt"
  fi
  python "$RT/lib/rank.py" --run-dir "$dest" || true
  echo "[hidden test] $(basename "$dest"): exit code $rc"
}
