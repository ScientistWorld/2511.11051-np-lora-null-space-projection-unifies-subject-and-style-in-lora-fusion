#!/usr/bin/env python3
"""Weaker variant (worse subspace estimate): the style principal directions are taken
from the SVD of a noise-corrupted style update B_s (A_s + sigma N), sigma = 0.05 per
entry (A_s rows have unit norm, entry RMS 0.125), then soft projection with mu = 0.5."""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from fusion import content_delta, style_delta, write_merged  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--mu", type=float, default=0.5)
    p.add_argument("--sigma", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    alpha = a.mu / (1.0 + a.mu)
    rng = np.random.default_rng(a.seed)
    data = np.load(a.input)

    def fused(prefix, f):
        c = content_delta(f).astype(np.float64)
        a_noisy = f["as"].astype(np.float64) + a.sigma * rng.normal(size=f["as"].shape)
        _, _, vt = np.linalg.svd(f["bs"].astype(np.float64) @ a_noisy, full_matrices=False)
        v = vt[: f["as"].shape[0]].T
        return c - alpha * (c @ v) @ v.T

    write_merged(data, a.output, fused)


if __name__ == "__main__":
    main()
