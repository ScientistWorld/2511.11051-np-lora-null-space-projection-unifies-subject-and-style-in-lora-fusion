#!/bin/bash
# Hardening check job: build the functional benchmark, reproduce the reference, run the
# hidden test, then the hardening checks (variants, shortcuts, seed spread).

set -euo pipefail

cd /home/user

python -c "import numpy, sys; print('numpy', numpy.__version__, 'python', sys.version.split()[0])"
rm -rf outputs tmp/hardening
SECONDS=0
python eval/test/build_benchmark.py
echo "[time] build ${SECONDS}s"
python eval/test/calibrate.py
echo "[time] calibrate ${SECONDS}s"
bash scripts/reproduce.sh
bash scripts/evaluate_test.sh
echo "[time] reproduce + hidden test ${SECONDS}s"
python notes/hardening/run_checks.py
echo "[time] hardening checks ${SECONDS}s"
bash scripts/evaluate_train.sh > /dev/null
bash scripts/evaluate_test.sh
python validate.py --compare || true
ls -la data/benchmark eval/test
