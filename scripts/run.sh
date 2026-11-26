#!/bin/bash
# Hardening check job: select the generator setup on a separate selection split, build
# the functional benchmark, reproduce the reference, run the hidden test, the hardening
# checks (variants, shortcuts, seed spread), then the generator-sensitivity calibration.

set -euo pipefail

cd /home/user

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1

python -c "import numpy, sys; print('numpy', numpy.__version__, 'python', sys.version.split()[0])"
rm -rf outputs tmp/hardening
SECONDS=0
python eval/test/select_config.py
echo "[time] select ${SECONDS}s"
python eval/test/build_benchmark.py
echo "[time] build ${SECONDS}s"
bash scripts/reproduce.sh > /dev/null
bash scripts/evaluate_test.sh
echo "[time] reproduce + hidden test ${SECONDS}s"
python notes/hardening/run_checks.py
echo "[time] hardening checks ${SECONDS}s"
bash scripts/evaluate_train.sh > /dev/null
bash scripts/evaluate_test.sh > /dev/null
python eval/test/calibrate.py
echo "[time] calibrate ${SECONDS}s"
python validate.py --compare || true
