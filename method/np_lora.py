#!/usr/bin/env python3
"""NP-LoRA fusion for low-rank LoRA factors.

Implements the paper's V-space null-space projection:
    Delta_c_proj = Delta_c (I - alpha Q Q^T)
    Delta_m = Delta_s + Delta_c_proj
where Q spans the right singular subspace of the style LoRA. For LoRA factors
Delta_s = B_s A_s, the paper's supplement shows Q can be obtained by a thin QR
decomposition of A_s.T, avoiding a large SVD.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def delta(b: np.ndarray, a: np.ndarray) -> np.ndarray:
    return b @ a


def style_basis_from_a(style_a: np.ndarray, rank: int | None = None) -> np.ndarray:
    q, _ = np.linalg.qr(style_a.T)
    if rank is None:
        rank = style_a.shape[0]
    return q[:, :rank]


def style_basis_from_delta(style_delta: np.ndarray, rank: int) -> np.ndarray:
    _, _, vt = np.linalg.svd(style_delta, full_matrices=False)
    return vt[:rank].T


def project_content(
    content_delta: np.ndarray,
    style_a: np.ndarray,
    mu: float | None,
    hard: bool = False,
    use_svd: bool = False,
    style_delta: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    if hard:
        alpha = 1.0
    else:
        if mu is None or mu < 0:
            raise ValueError("mu must be non-negative for soft projection")
        alpha = mu / (1.0 + mu)

    if use_svd:
        if style_delta is None:
            raise ValueError("style_delta is required when use_svd=True")
        q = style_basis_from_delta(style_delta, style_a.shape[0])
    else:
        q = style_basis_from_a(style_a)

    projected = content_delta - alpha * ((content_delta @ q) @ q.T)
    return projected, q, alpha


def run(args: argparse.Namespace) -> None:
    data = np.load(args.input)
    pairs = int(data["pairs"])
    layers = int(data["layers"])

    out = {
        "pairs": np.array(pairs, dtype=np.int32),
        "layers": np.array(layers, dtype=np.int32),
        "mu": np.array(args.mu, dtype=np.float32),
        "hard": np.array(bool(args.hard), dtype=np.bool_),
        "alpha": np.array(1.0 if args.hard else args.mu / (1.0 + args.mu), dtype=np.float32),
    }
    for pair_idx in range(pairs):
        for layer_idx in range(layers):
            prefix = f"pair{pair_idx:03d}_layer{layer_idx:02d}"
            bc = data[f"{prefix}_content_B"]
            ac = data[f"{prefix}_content_A"]
            bs = data[f"{prefix}_style_B"]
            a_s = data[f"{prefix}_style_A"]
            content = delta(bc, ac)
            style = delta(bs, a_s)
            projected, _, _ = project_content(
                content, a_s, mu=args.mu, hard=args.hard, use_svd=args.svd, style_delta=style
            )
            out[f"{prefix}_projected_content"] = projected.astype(np.float32)
            out[f"{prefix}_merged"] = (style + projected).astype(np.float32)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **out)
    print(f"Wrote NP-LoRA artifacts to {output}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/benchmark/lora_pairs.npz")
    parser.add_argument("--output", default="outputs/np_lora/results.npz")
    parser.add_argument("--mu", type=float, default=0.5)
    parser.add_argument("--hard", action="store_true")
    parser.add_argument("--svd", action="store_true", help="Use full SVD instead of QR basis")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
