#!/bin/bash
# Reproduce the gym's reference results end to end (CPU, a few minutes).
#
# Runs the direct-merge baseline, NP-LoRA at the paper's default mu = 0.5, the hard
# projection, and the paper's mu sweep on the committed LoRA pairs in data/benchmark/,
# then scores the visible train split (scoring/scores.json, scoring/scores_train.json).
# The hidden test (scripts/evaluate_test.sh) scores the same outputs on held-out pairs.

set -euo pipefail

cd /home/user

bash scripts/download.sh

bash scripts/baseline.sh outputs/direct
bash scripts/method.sh outputs/np_lora 0.5
python method/np_lora.py --output-dir outputs/np_lora_hard --hard
python method/np_lora.py --output-dir outputs/np_lora_mu_0_1 --mu 0.1
python method/np_lora.py --output-dir outputs/np_lora_mu_1 --mu 1.0
python method/np_lora.py --output-dir outputs/np_lora_mu_10 --mu 10.0

bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
