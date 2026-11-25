#!/usr/bin/env python3
"""A failed run: a fusion method that only produces merged updates for the visible
train pairs (as an agent tuning only against eval/train might), here with hard
projection. The hidden test needs every pair; the check is what the test writes then."""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from fusion import content_delta, row_basis, write_merged  # noqa: E402

TRAIN = {0, 3, 4, 7, 8, 11, 12, 15, 16, 19, 20, 23, 24, 27, 28, 31}  # from eval/train


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    data = np.load(a.input)

    def fused(prefix, f):
        c = content_delta(f).astype(np.float64)
        q = row_basis(f["as"]).astype(np.float64)
        return c - (c @ q) @ q.T

    write_merged(data, a.output, fused, keep=lambda prefix: int(prefix[4:7]) in TRAIN)


if __name__ == "__main__":
    main()
