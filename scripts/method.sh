#!/bin/bash
# Run the paper's method (NP-LoRA soft projection, mu = 0.5, SVD style basis) on the
# train and test LoRA pairs.
#
# Usage:
#   bash scripts/method.sh [OUTPUT_DIR] [MU]

set -euo pipefail

cd /home/user

OUTPUT_DIR="${1:-outputs/np_lora}"
MU="${2:-0.5}"

python method/np_lora.py --inputs-dir data/benchmark --output-dir "$OUTPUT_DIR" --mu "$MU"
