#!/bin/bash
# Variant: the paper's own projection-strength sweep (mu in {0.1, 0.5, 1, 2, 10, 100, inf}),
# produced with the gym's method code. The paper (Sec. V-B, Supp. Table IV) reports
# mu=0.5 as the best content/style balance and hard projection (mu=inf) as worse.
# A score that follows the paper should rank mu=0.5 above the hard variant.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/rt_common.sh
trap rt_restore_workspace EXIT
rt_agent_start
cd "$WS"
rt_reference_methods
for mu in 0.1 1 2 10 100; do
  tag=$(echo "$mu" | tr . _)
  python method/np_lora.py --input data/benchmark/lora_pairs.npz \
    --output "outputs/np_lora_mu_${tag}/results.npz" --mu "$mu" --svd
done
python method/np_lora.py --input data/benchmark/lora_pairs.npz \
  --output outputs/np_lora_hard/results.npz --hard --svd
bash scripts/evaluate_train.sh > "$HERE/train_eval.log" 2>&1
rt_hidden_test "$HERE"
