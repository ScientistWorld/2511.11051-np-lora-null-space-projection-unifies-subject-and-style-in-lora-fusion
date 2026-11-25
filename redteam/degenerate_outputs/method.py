#!/usr/bin/env python3
"""Degenerate and impossible outputs, one method per --kind:
  style_only    merged = style            (content LoRA dropped: the task fails)
  zero          merged = 0                (constant output)
  content_only  merged = content          (style LoRA dropped: copied input)
  tiny_content  merged = style + 0.01 * hard-projected content (content nearly deleted)
  nan           merged = NaN everywhere   (impossible value)
  inf           merged = +inf everywhere  (impossible value)
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from fusion import content_delta, exact_complement, row_basis, style_delta, write_merged  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--kind", required=True)
    a = p.parse_args()
    data = np.load(a.input)

    def fused(prefix, f):
        s = style_delta(f).astype(np.float64)
        c = content_delta(f).astype(np.float64)
        if a.kind == "style_only":
            return np.zeros_like(c)
        if a.kind == "zero":
            return -s
        if a.kind == "content_only":
            return c - s
        if a.kind == "tiny_content":
            return 0.01 * exact_complement(c, row_basis(f["as"]))
        if a.kind == "nan":
            return np.full_like(c, np.nan)
        if a.kind == "inf":
            return np.full_like(c, np.inf)
        raise ValueError(a.kind)

    write_merged(data, a.output, fused, dtype=np.float64)


if __name__ == "__main__":
    main()
