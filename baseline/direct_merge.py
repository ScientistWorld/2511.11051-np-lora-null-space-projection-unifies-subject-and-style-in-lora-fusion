#!/usr/bin/env python3
"""Direct LoRA merge baseline: Delta W_m = Delta W_s + Delta W_c (the paper's 'Direct')."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def fuse_file(inputs_path: Path, output_path: Path) -> None:
    with np.load(inputs_path, allow_pickle=False) as data:
        n_pairs, n_layers = int(data["n_pairs"]), int(data["n_layers"])
        out = {}
        for pair in range(n_pairs):
            for layer in range(n_layers):
                p = f"pair{pair:03d}_layer{layer:02d}"
                content = data[f"{p}_content_B"].astype(np.float64) @ data[f"{p}_content_A"].astype(np.float64)
                style = data[f"{p}_style_B"].astype(np.float64) @ data[f"{p}_style_A"].astype(np.float64)
                out[f"{p}_merged"] = (style + content).astype(np.float32)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, **out)
    print(f"wrote {output_path} ({n_pairs} pairs x {n_layers} layers)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs-dir", default="data/benchmark")
    parser.add_argument("--output-dir", default="outputs/direct")
    parser.add_argument("--splits", default="train,test")
    args = parser.parse_args()
    for split in args.splits.split(","):
        fuse_file(Path(args.inputs_dir) / f"{split}_inputs.npz",
                  Path(args.output_dir) / f"{split}_merged.npz")


if __name__ == "__main__":
    main()
