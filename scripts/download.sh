#!/bin/bash
# Download all data and models needed for this environment.
#
# Estimated total download size: 0 GB
# Estimated disk usage after extraction: 0 GB
#
# Nothing is fetched from external sources. The benchmark is synthetic and its LoRA
# pairs and train probe statistics are committed to git under data/benchmark/
# (about 11.5 MB; the hidden test keeps its own truth in eval/test/). This script only
# checks that they are present; it is idempotent and
# writes nothing.

set -euo pipefail

cd /home/user

for f in data/benchmark/train_inputs.npz data/benchmark/train_truth.npz data/benchmark/test_inputs.npz; do
  if [ ! -f "$f" ]; then
    echo "missing $f: it is tracked in git; restore it with 'git checkout -- $f'" >&2
    exit 1
  fi
done
echo "benchmark files present in data/benchmark/ (no external downloads required)"
