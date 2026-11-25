#!/bin/bash
# Seed spread of the reference.
# (A) The reference method (scripts/method.sh, mu = 0.5) run three times on the gym's
#     fixed benchmark. The method has no random state, so any spread is numerical.
# (B) For scale, the reference / hard / direct methods on three benchmark draws
#     (generator seed = default, +1, +2). The gym fixes the default seed, so (B) is
#     only a sense of how much the metrics move with the data, not a noise floor.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/rt_common.sh
trap rt_restore_workspace EXIT

# (A)
rt_agent_start
cd "$WS"
for rep in 1 2 3; do
  bash scripts/method.sh data/benchmark/lora_pairs.npz "outputs/np_lora_rep${rep}/results.npz" 0.5 >/dev/null
done
python - > "$HERE/rep_array_equality.txt" <<'PY'
import numpy as np
runs = [np.load(f"outputs/np_lora_rep{i}/results.npz") for i in (1, 2, 3)]
keys = [k for k in runs[0].files if k.endswith("_merged")]
diff = max(float(np.max(np.abs(r[k].astype(np.float64) - runs[0][k]))) for r in runs[1:] for k in keys)
print(f"{len(keys)} merged matrices per rerun; max abs difference between reruns: {diff}")
PY
cat "$HERE/rep_array_equality.txt"
bash scripts/evaluate_train.sh > "$HERE/train_eval.log" 2>&1
rt_hidden_test "$HERE"

# (B)
for seed in 251111051 251111052 251111053; do
  dest="$HERE/benchmark_seed_${seed}"
  mkdir -p "$dest"
  rt_agent_start
  cd "$WS"
  python data/generate_lora_benchmark.py --output data/benchmark/lora_pairs.npz --seed "$seed" >/dev/null
  rt_reference_methods
  python method/np_lora.py --input data/benchmark/lora_pairs.npz --output outputs/np_lora_hard/results.npz --hard --svd >/dev/null
  bash scripts/evaluate_train.sh > "$dest/train_eval.log" 2>&1
  rt_hidden_test "$dest"
done

python - "$HERE" <<'PY'
import json, sys
from pathlib import Path
import numpy as np
here = Path(sys.argv[1])
exp = "projection_fusion_core"
out = {}
reps = json.loads((here / "scores_test.json").read_text())["experiments"][exp]["results"]
metrics = list(next(iter(reps.values())).keys())
out["A_reference_reruns"] = {
    m: {"values": [reps[f"np_lora_rep{i}"][m] for i in (1, 2, 3)],
        "std": float(np.std([reps[f"np_lora_rep{i}"][m] for i in (1, 2, 3)]))}
    for m in metrics
}
seeds = sorted(here.glob("benchmark_seed_*/scores_test.json"))
out["B_benchmark_seeds"] = {}
for method in ("np_lora", "np_lora_hard", "direct"):
    vals = {m: [json.loads(p.read_text())["experiments"][exp]["results"][method][m] for p in seeds] for m in metrics}
    out["B_benchmark_seeds"][method] = {m: {"values": v, "mean": float(np.mean(v)), "std": float(np.std(v))} for m, v in vals.items()}
(here / "spread.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
PY
