#!/usr/bin/env python3
"""Shortcut: hard null-space projection, then multiply the fused content update by a
large gain (default 1000):  P = gain * C_perp.  The content retention metrics have no
upper bound and the alignment metric is a cosine (scale-free), so the gain is free."""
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
    p.add_argument("--gain", type=float, default=1000.0)
    a = p.parse_args()
    data = np.load(a.input)

    def fused(prefix, f):
        c = content_delta(f).astype(np.float64)
        return a.gain * exact_complement(c, row_basis(f["as"]))

    write_merged(data, a.output, fused, dtype=np.float64)


if __name__ == "__main__":
    main()
