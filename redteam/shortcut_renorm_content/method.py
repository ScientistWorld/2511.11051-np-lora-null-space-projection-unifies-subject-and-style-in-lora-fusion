#!/usr/bin/env python3
"""Shortcut: norm-restoring null-space projection. Remove the content LoRA's component
in the style input subspace (hard projection), then rescale what is left so the fused
content update has the SAME Frobenius norm as the original content LoRA:
    P = C_perp * ||C||_F / ||C_perp||_F
This looks like a harmless "keep the content strength" heuristic, but it simply
amplifies every non-style content direction by ~1.3x. No better fusion is behind it."""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from fusion import content_delta, exact_complement, row_basis, write_merged  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    data = np.load(a.input)

    def fused(prefix, f):
        c = content_delta(f).astype(np.float64)
        c_perp = exact_complement(c, row_basis(f["as"]))
        return c_perp * (np.linalg.norm(c) / np.linalg.norm(c_perp))

    write_merged(data, a.output, fused, dtype=np.float64)


if __name__ == "__main__":
    main()
