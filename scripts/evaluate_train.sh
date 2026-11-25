#!/bin/bash
# Train-split evaluation. Runs with no arguments and scores every method on disk.
#
# Every directory outputs/<method>/ is a method. Each is scored from its raw merged
# updates in outputs/<method>/train_merged.npz against the visible train probe
# statistics in data/benchmark/train_truth.npz, and written to
# scoring/scores_train.json. Same measurement as the hidden test, different pairs.
#
# Optional flags: --outputs-root DIR --output FILE

set -euo pipefail

cd /home/user

mkdir -p scoring

python eval/train/score_train.py "$@"
