#!/usr/bin/env python3
"""Generate a small, deterministic benchmark of content/style LoRA factors.

The paper evaluates on SDXL LoRAs trained from DreamBooth and StyleDrop images.
Those image-level experiments require large diffusion checkpoints and visual
encoders. This benchmark keeps the LoRA-fusion problem itself intact: each item
contains independently trained-style low-rank factors whose input subspaces
partly overlap, so a direct parameter merge injects content energy into the
protected style subspace.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def orthonormal(rng: np.random.Generator, rows: int, cols: int) -> np.ndarray:
    q, _ = np.linalg.qr(rng.normal(size=(rows, cols)))
    return q[:, :cols]


def make_pair(rng: np.random.Generator, m: int, n: int, rank: int, overlap: float):
    style_v = orthonormal(rng, n, rank)
    off_v = orthonormal(rng, n, rank)
    off_v = off_v - style_v @ (style_v.T @ off_v)
    off_v, _ = np.linalg.qr(off_v)
    off_v = off_v[:, :rank]

    style_u = orthonormal(rng, m, rank)
    content_u = orthonormal(rng, m, rank)

    style_s = np.linspace(2.0, 0.7, rank)
    content_s = np.linspace(1.7, 0.5, rank)

    # Content directions mix protected style-space components with independent
    # components. The overlap makes the direct-merge baseline non-trivial.
    content_v = overlap * style_v + np.sqrt(max(1.0 - overlap**2, 0.0)) * off_v
    content_v, _ = np.linalg.qr(content_v)
    content_v = content_v[:, :rank]

    # LoRA convention: Delta W = B @ A, where B is m x r and A is r x n.
    b_style = style_u * style_s[None, :]
    a_style = style_v.T
    b_content = content_u * content_s[None, :]
    a_content = content_v.T
    return b_content, a_content, b_style, a_style


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/benchmark/lora_pairs.npz")
    parser.add_argument("--pairs", type=int, default=32)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--m", type=int, default=48)
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--seed", type=int, default=251111051)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    arrays = {}
    overlaps = np.linspace(0.35, 0.85, args.pairs)
    for pair_idx, overlap in enumerate(overlaps):
        for layer_idx in range(args.layers):
            jitter = float(np.clip(overlap + rng.normal(0.0, 0.035), 0.2, 0.92))
            bc, ac, bs, a_s = make_pair(rng, args.m, args.n, args.rank, jitter)
            prefix = f"pair{pair_idx:03d}_layer{layer_idx:02d}"
            arrays[f"{prefix}_content_B"] = bc.astype(np.float32)
            arrays[f"{prefix}_content_A"] = ac.astype(np.float32)
            arrays[f"{prefix}_style_B"] = bs.astype(np.float32)
            arrays[f"{prefix}_style_A"] = a_s.astype(np.float32)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        pairs=np.array(args.pairs, dtype=np.int32),
        layers=np.array(args.layers, dtype=np.int32),
        m=np.array(args.m, dtype=np.int32),
        n=np.array(args.n, dtype=np.int32),
        rank=np.array(args.rank, dtype=np.int32),
        seed=np.array(args.seed, dtype=np.int64),
        **arrays,
    )
    print(f"Wrote {output} with {args.pairs} pairs x {args.layers} layers")


if __name__ == "__main__":
    main()
