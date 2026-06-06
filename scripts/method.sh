#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -euo pipefail

cd /home/user

INPUT="${1:-data/benchmark/lora_pairs.npz}"
OUTPUT="${2:-outputs/np_lora/results.npz}"
MU="${3:-0.5}"

python method/np_lora.py --input "$INPUT" --output "$OUTPUT" --mu "$MU" --svd
