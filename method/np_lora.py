#!/usr/bin/env python3
"""NP-LoRA: null-space projection fusion of a content LoRA and a style LoRA.

Implements the paper's method layer by layer (Sec. IV, Eqs. 4, 9-11, 17-21; Supp. IX):

  1. Style principal directions: right singular vectors of Delta W_s = B_s A_s.
     The top-k vectors (k = 8, the LoRA rank, as in the paper) span V_k. The
     supplement's equivalent thin-QR route (Q from A_s^T) is available with --qr.
  2. Soft projection of the content update (Tikhonov relaxation, Woodbury closed form):
       Delta W_c^proj = Delta W_c (I - mu/(1+mu) V_k V_k^T)
     mu = 0.5 is the paper's default; --hard gives mu -> infinity (Eq. 11).
  3. Merge: Delta W_m = Delta W_s + Delta W_c^proj.

The projector acts on the right (input/V-space) side, which is the dimensionally
consistent reading of the paper's Eq. 10/11 and of its QR supplement.

Reads data/benchmark/{train,test}_inputs.npz and writes
outputs/<name>/{train,test}_merged.npz with one ``pair{p:03d}_layer{l:02d}_merged``
matrix per pair and layer.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def style_basis_svd(style_delta: np.ndarray, k: int) -> np.ndarray:
    _, _, vt = np.linalg.svd(style_delta, full_matrices=False)
    return vt[:k].T


def style_basis_qr(style_a: np.ndarray) -> np.ndarray:
    q, _ = np.linalg.qr(style_a.T)
    return q


def np_lora_merge(bc: np.ndarray, ac: np.ndarray, bs: np.ndarray, a_s: np.ndarray,
                  mu: float, hard: bool = False, use_qr: bool = False) -> np.ndarray:
    content = bc @ ac
    style = bs @ a_s
    if hard:
        alpha = 1.0
    else:
        if mu < 0:
            raise ValueError("mu must be non-negative")
        alpha = mu / (1.0 + mu)
    q = style_basis_qr(a_s) if use_qr else style_basis_svd(style, a_s.shape[0])
    projected = content - alpha * (content @ q) @ q.T
    return style + projected


def fuse_file(inputs_path: Path, output_path: Path, mu: float, hard: bool, use_qr: bool) -> None:
    with np.load(inputs_path, allow_pickle=False) as data:
        n_pairs, n_layers = int(data["n_pairs"]), int(data["n_layers"])
        out = {}
        for pair in range(n_pairs):
            for layer in range(n_layers):
                p = f"pair{pair:03d}_layer{layer:02d}"
                merged = np_lora_merge(
                    data[f"{p}_content_B"].astype(np.float64), data[f"{p}_content_A"].astype(np.float64),
                    data[f"{p}_style_B"].astype(np.float64), data[f"{p}_style_A"].astype(np.float64),
                    mu=mu, hard=hard, use_qr=use_qr)
                out[f"{p}_merged"] = merged.astype(np.float32)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, **out)
    print(f"wrote {output_path} ({n_pairs} pairs x {n_layers} layers)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs-dir", default="data/benchmark")
    parser.add_argument("--output-dir", default="outputs/np_lora")
    parser.add_argument("--mu", type=float, default=0.5)
    parser.add_argument("--hard", action="store_true")
    parser.add_argument("--qr", action="store_true", help="use the supplement's QR basis instead of SVD")
    parser.add_argument("--splits", default="train,test")
    args = parser.parse_args()
    for split in args.splits.split(","):
        fuse_file(Path(args.inputs_dir) / f"{split}_inputs.npz",
                  Path(args.output_dir) / f"{split}_merged.npz", args.mu, args.hard, args.qr)


if __name__ == "__main__":
    main()
