#!/bin/bash
# Reproduce the gym's reference end to end (CPU, a few minutes): baseline + NP-LoRA and
# its mu sweep on the committed benchmark, train scores, hidden-test scores, validation.

set -euo pipefail

cd /home/user

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1

rm -rf outputs
bash scripts/reproduce.sh
bash scripts/evaluate_test.sh
python validate.py --compare
