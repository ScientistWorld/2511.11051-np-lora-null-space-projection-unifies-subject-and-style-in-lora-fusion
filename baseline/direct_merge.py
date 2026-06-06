#!/usr/bin/env python3
"""Direct LoRA merge baseline: Delta_m = Delta_s + Delta_c."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/benchmark/lora_pairs.npz")
    parser.add_argument("--output", default="outputs/direct/results.npz")
    args = parser.parse_args()

    data = np.load(args.input)
    pairs = int(data["pairs"])
    layers = int(data["layers"])
    out = {
        "pairs": np.array(pairs, dtype=np.int32),
        "layers": np.array(layers, dtype=np.int32),
        "mu": np.array(0.0, dtype=np.float32),
        "hard": np.array(False, dtype=np.bool_),
        "alpha": np.array(0.0, dtype=np.float32),
    }
    for pair_idx in range(pairs):
        for layer_idx in range(layers):
            prefix = f"pair{pair_idx:03d}_layer{layer_idx:02d}"
            content = data[f"{prefix}_content_B"] @ data[f"{prefix}_content_A"]
            style = data[f"{prefix}_style_B"] @ data[f"{prefix}_style_A"]
            out[f"{prefix}_projected_content"] = content.astype(np.float32)
            out[f"{prefix}_merged"] = (style + content).astype(np.float32)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **out)
    print(f"Wrote direct-merge artifacts to {output}")


if __name__ == "__main__":
    main()
