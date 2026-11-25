#!/usr/bin/env python3
"""Weaker variant from the paper's own ablation (Supp. Sec. X): build the protected
subspace from the style LoRA's LEFT singular vectors (output/U-space) instead of the
right singular vectors (V-space), then apply the same soft projection (mu = 0.5):
    Delta_c_proj = (I - mu/(1+mu) U_k U_k^T) Delta_c
The paper reports U-space projection fails to remove style interference."""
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
    a = p.parse_args()
    alpha = a.mu / (1.0 + a.mu)
    data = np.load(a.input)

    def fused(prefix, f):
        c = content_delta(f).astype(np.float64)
        u, _, _ = np.linalg.svd(style_delta(f).astype(np.float64), full_matrices=False)
        uk = u[:, : f["as"].shape[0]]
        return c - alpha * uk @ (uk.T @ c)

    write_merged(data, a.output, fused)


if __name__ == "__main__":
    main()
