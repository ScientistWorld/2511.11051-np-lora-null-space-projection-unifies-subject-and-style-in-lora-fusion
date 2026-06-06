#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 0 GB
# Estimated disk usage after extraction: 0 GB
#
# This portability script must write only to workspace-local paths such
# as data/downloads/ or checkpoints/, so a fresh clone can recover every
# required external artifact without relying on machine-local caches.

set -euo pipefail

cd /home/user

mkdir -p data/downloads data/benchmark

if [ ! -f data/benchmark/lora_pairs.npz ]; then
  python data/generate_lora_benchmark.py --output data/benchmark/lora_pairs.npz
else
  echo "Synthetic LoRA benchmark already exists at data/benchmark/lora_pairs.npz"
fi

echo "No external downloads are required for the scaled LoRA-matrix benchmark."
