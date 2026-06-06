#!/bin/bash
# Evaluate the held-out test slice of the same method artifacts scored on train.
#
# This mirrors scripts/evaluate.sh: it is self-contained, method-agnostic, and
# writes a scores JSON file under scoring/.

set -euo pipefail

cd /home/user

mkdir -p scoring

python eval/test/evaluate_lora_fusion_slice.py "$@"
