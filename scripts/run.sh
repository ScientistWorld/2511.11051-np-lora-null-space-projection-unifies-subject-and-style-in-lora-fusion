#!/bin/bash
# Red-team audit job (temporary; restored from git afterwards).
set -euo pipefail
cd /home/user
bash redteam/run_all.sh 2>&1 | tee redteam/run_all.log
