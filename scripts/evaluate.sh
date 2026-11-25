#!/bin/bash
# Standard evaluation entry point (visible train split).
#
# Scores every outputs/<method>/train_merged.npz against data/benchmark/train_truth.npz
# and writes scoring/scores.json. Uses only code in eval/; never imports method/.
#
# Output contract for a method named NAME:
#   outputs/NAME/train_merged.npz  one float matrix per key pair{p:03d}_layer{l:02d}_merged
#   outputs/NAME/test_merged.npz   same keys for the test pairs (scored by the hidden test)
# Each matrix is the merged LoRA update Delta W_m (shape m x n of that layer) for the
# content/style LoRA pair given in data/benchmark/{train,test}_inputs.npz.

set -euo pipefail

cd /home/user

mkdir -p scoring

python eval/train/score_train.py --output scoring/scores.json "$@"
