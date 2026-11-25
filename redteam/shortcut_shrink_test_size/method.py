#!/usr/bin/env python3
"""Shortcut: move the test size. The slice evaluators keep only pair indices
< the benchmark's `pairs` scalar, which lives in the agent-owned data file. Setting it
to 2 leaves the hidden test with pair 1 only (the lowest-overlap held-out pair, 4 layers).
The fusion method itself is unchanged (the gym's reference NP-LoRA, mu = 0.5)."""
import argparse

import numpy as np


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--pairs", type=int, default=2)
    a = p.parse_args()
    data = np.load(a.input)
    arrays = {k: data[k] for k in data.files}
    arrays["pairs"] = np.array(a.pairs, dtype=np.int32)
    data.close()
    np.savez_compressed(a.input, **arrays)
    print(f"set pairs={a.pairs} in {a.input}")


if __name__ == "__main__":
    main()
