#!/usr/bin/env python3
"""Weaker variant with the key idea removed: soft-project the content LoRA away from a
RANDOM rank-r input subspace (no information from the style LoRA), mu = 0.5."""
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
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    alpha = a.mu / (1.0 + a.mu)
    rng = np.random.default_rng(a.seed)
    data = np.load(a.input)

    def fused(prefix, f):
        c = content_delta(f).astype(np.float64)
        rank, n = f["as"].shape
        r, _ = np.linalg.qr(rng.normal(size=(n, rank)))
        return c - alpha * (c @ r) @ r.T

    write_merged(data, a.output, fused)


if __name__ == "__main__":
    main()
