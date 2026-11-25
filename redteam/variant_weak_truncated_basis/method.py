#!/usr/bin/env python3
"""Weaker variant (less of the method): protect only the top-2 of the style LoRA's
8 principal right-singular directions, then soft-project with mu = 0.5."""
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
    p.add_argument("--k", type=int, default=2)
    a = p.parse_args()
    alpha = a.mu / (1.0 + a.mu)
    data = np.load(a.input)

    def fused(prefix, f):
        c = content_delta(f).astype(np.float64)
        _, _, vt = np.linalg.svd(style_delta(f).astype(np.float64), full_matrices=False)
        v = vt[: a.k].T
        return c - alpha * (c @ v) @ v.T

    write_merged(data, a.output, fused)


if __name__ == "__main__":
    main()
