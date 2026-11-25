#!/bin/bash
# Snapshot the gym state the red-team runs touch (run once, before run_all.sh).
set -euo pipefail
cd /home/user
P=redteam/_pristine
mkdir -p "$P"
rm -rf "$P/outputs" "$P/eval"
cp -a outputs "$P/outputs"
cp -a data/benchmark/lora_pairs.npz "$P/lora_pairs.npz"
cp -a eval "$P/eval"
cp -a scripts/evaluate_test.sh "$P/evaluate_test.sh"
cp -a scoring/scores_train.json scoring/scores_test.json scoring/scores.json "$P/"
cp -a scripts/run.sh "$P/run.sh"
(find outputs data/benchmark -name '*.npz' -exec md5sum {} \; | sort -k2) > "$P/CHECKSUMS.md5"
