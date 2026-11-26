#!/bin/bash
# Maintainer tool (needs the hidden eval/test/): rebuild the benchmark from scratch and
# rerun the hardening evidence. Not needed to use the gym; the benchmark files are
# committed under data/benchmark/ and eval/test/.
#
#   1. eval/test/select_config.py   choose the generator setup on a separate selection split
#   2. eval/test/build_benchmark.py train the adapters; write data/benchmark/* and test truth
#   3. scripts/run.sh               reproduce the reference, hidden test, validation
#   4. notes/hardening/run_checks.py variants, shortcuts and seed spread through the scorers
#   5. eval/test/calibrate.py       sensitivity of the conclusions to the generator setup
# CPU only, about 40 minutes on one core.

set -euo pipefail

cd /home/user

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1

python eval/test/select_config.py
python eval/test/build_benchmark.py
bash scripts/run.sh
python notes/hardening/run_checks.py
bash scripts/evaluate_train.sh > /dev/null
bash scripts/evaluate_test.sh > /dev/null
python eval/test/calibrate.py
