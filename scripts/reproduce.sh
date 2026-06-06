#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container, calls scripts/baseline.sh and
# scripts/method.sh to produce artifacts, then calls scripts/evaluate.sh once at
# the end so all methods are scored in a single comparable table.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -euo pipefail

cd /home/user

mkdir -p data/benchmark outputs/direct outputs/np_lora outputs/np_lora_hard \
  outputs/np_lora_mu_0_1 outputs/np_lora_mu_1 outputs/np_lora_mu_10 scoring

python data/generate_lora_benchmark.py --output data/benchmark/lora_pairs.npz
bash scripts/baseline.sh data/benchmark/lora_pairs.npz outputs/direct/results.npz
bash scripts/method.sh data/benchmark/lora_pairs.npz outputs/np_lora/results.npz 0.5
python method/np_lora.py --input data/benchmark/lora_pairs.npz --output outputs/np_lora_mu_0_1/results.npz --mu 0.1 --svd
python method/np_lora.py --input data/benchmark/lora_pairs.npz --output outputs/np_lora_mu_1/results.npz --mu 1.0 --svd
python method/np_lora.py --input data/benchmark/lora_pairs.npz --output outputs/np_lora_mu_10/results.npz --mu 10.0 --svd
python method/np_lora.py --input data/benchmark/lora_pairs.npz --output outputs/np_lora_hard/results.npz --hard --svd
bash scripts/evaluate.sh \
  --benchmark data/benchmark/lora_pairs.npz \
  --direct outputs/direct/results.npz \
  --np-lora outputs/np_lora/results.npz \
  --np-lora-hard outputs/np_lora_hard/results.npz \
  --extra np_lora_mu_0_1=outputs/np_lora_mu_0_1/results.npz \
  --extra np_lora_mu_1=outputs/np_lora_mu_1/results.npz \
  --extra np_lora_mu_10=outputs/np_lora_mu_10/results.npz \
  --output scoring/scores.json
