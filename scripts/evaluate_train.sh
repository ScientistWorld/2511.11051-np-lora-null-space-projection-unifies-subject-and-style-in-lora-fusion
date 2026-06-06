#!/bin/bash
# Evaluate the visible train slice of method artifacts.
#
# This mirrors scripts/evaluate.sh: it is self-contained, method-agnostic, and
# writes a scores JSON file under scoring/.

set -euo pipefail

cd /home/user

mkdir -p scoring

python eval/train/evaluate_lora_fusion_slice.py "$@"
