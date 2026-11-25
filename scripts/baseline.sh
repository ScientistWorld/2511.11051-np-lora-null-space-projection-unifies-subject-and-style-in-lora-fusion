#!/bin/bash
# Run the paper's direct-merge baseline (Delta W_m = Delta W_s + Delta W_c) on the
# train and test LoRA pairs.
#
# Usage:
#   bash scripts/baseline.sh [OUTPUT_DIR]

set -euo pipefail

cd /home/user

OUTPUT_DIR="${1:-outputs/direct}"

python baseline/direct_merge.py --inputs-dir data/benchmark --output-dir "$OUTPUT_DIR"
