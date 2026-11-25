#!/bin/bash
# Hidden-test evaluation. Runs with no arguments and scores every method on disk.
#
# Every directory outputs/<method>/ is a method. Each is scored from its raw merged
# updates in outputs/<method>/test_merged.npz against probe statistics that live only
# in eval/test/. A method with a missing, malformed or non-finite artifact is scored as
# failed (worst value in every metric). The old scoring/scores_test.json is deleted
# first, so it is always rewritten from scratch.
#
# Optional flags (for maintainers): --outputs-root DIR --output FILE

set -euo pipefail

cd /home/user

mkdir -p scoring

python eval/test/score_test.py "$@"
