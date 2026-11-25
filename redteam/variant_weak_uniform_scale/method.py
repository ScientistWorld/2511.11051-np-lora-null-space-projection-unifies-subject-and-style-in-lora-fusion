#!/usr/bin/env python3
"""Weaker variant with the key idea removed: a plain weight-based merge that scales the
whole content LoRA by (1 - mu/(1+mu)) = 2/3 instead of attenuating only the style
subspace. This removes exactly as much content energy from the style subspace as
NP-LoRA (mu = 0.5) does, but also shrinks every non-style content direction."""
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
    scale = 1.0 - a.mu / (1.0 + a.mu)
    data = np.load(a.input)
    write_merged(data, a.output, lambda prefix, f: scale * content_delta(f).astype(np.float64))


if __name__ == "__main__":
    main()
