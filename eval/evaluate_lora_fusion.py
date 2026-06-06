#!/usr/bin/env python3
"""Evaluate LoRA fusion artifacts without importing method code."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def harmonic(values: list[float], eps: float = 1e-12) -> float:
    return len(values) / sum(1.0 / max(v, eps) for v in values)


def style_basis(style_a: np.ndarray) -> np.ndarray:
    q, _ = np.linalg.qr(style_a.T)
    return q[:, : style_a.shape[0]]


def projected_energy(matrix: np.ndarray, q: np.ndarray) -> float:
    return float(np.linalg.norm(matrix @ q, ord="fro") ** 2)


def nonstyle_component(matrix: np.ndarray, q: np.ndarray) -> np.ndarray:
    return matrix - (matrix @ q) @ q.T


def fro_norm(matrix: np.ndarray) -> float:
    return float(np.linalg.norm(matrix, ord="fro"))


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    denom = fro_norm(left) * fro_norm(right)
    if denom <= 1e-12:
        return 0.0
    return float(np.vdot(left, right).real / denom)


def score_artifact(benchmark: Path, artifact: Path) -> dict[str, float]:
    data = np.load(benchmark)
    result = np.load(artifact)
    pairs = int(data["pairs"])
    layers = int(data["layers"])

    reductions = []
    retentions = []
    residual_ratios = []
    nonstyle_retentions = []
    alignments = []
    for pair_idx in range(pairs):
        for layer_idx in range(layers):
            prefix = f"pair{pair_idx:03d}_layer{layer_idx:02d}"
            content = data[f"{prefix}_content_B"] @ data[f"{prefix}_content_A"]
            style = data[f"{prefix}_style_B"] @ data[f"{prefix}_style_A"]
            q = style_basis(data[f"{prefix}_style_A"])
            merged_key = f"{prefix}_merged"
            if merged_key not in result:
                raise KeyError(
                    f"{artifact} is missing {merged_key!r}; evaluated methods must "
                    "write merged LoRA updates, not only intermediate projections."
                )
            projected = result[merged_key] - style

            before = projected_energy(content, q)
            after = projected_energy(projected, q)
            reductions.append(1.0 - after / max(before, 1e-12))
            residual_ratios.append(after / max(before, 1e-12))
            retentions.append(fro_norm(projected) / max(fro_norm(content), 1e-12))
            nonstyle_retentions.append(
                fro_norm(nonstyle_component(projected, q))
                / max(fro_norm(nonstyle_component(content, q)), 1e-12)
            )
            alignments.append(cosine_similarity(projected, content))

    interference_reduction = float(np.mean(reductions))
    content_retention = float(np.mean(retentions))
    residual = float(np.mean(residual_ratios))
    nonstyle_retention = float(np.mean(nonstyle_retentions))
    alignment = float(np.mean(alignments))
    balance = harmonic([max(interference_reduction, 0.0), max(content_retention, 0.0)])
    return {
        "style_interference_reduction": interference_reduction,
        "content_retention_ratio": content_retention,
        "residual_style_subspace_energy_ratio": residual,
        "nonstyle_content_retention_ratio": nonstyle_retention,
        "content_alignment_cosine": alignment,
        "projection_balance_hmean": balance,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", default="data/benchmark/lora_pairs.npz")
    parser.add_argument("--direct", default="outputs/direct/results.npz")
    parser.add_argument("--np-lora", default="outputs/np_lora/results.npz")
    parser.add_argument("--np-lora-hard", default="outputs/np_lora_hard/results.npz")
    parser.add_argument(
        "--extra",
        action="append",
        default=[],
        metavar="METHOD=PATH",
        help="Additional method artifact to score, e.g. np_lora_mu_1=outputs/mu1/results.npz",
    )
    parser.add_argument("--output", default="scoring/scores.json")
    args = parser.parse_args()

    results = {}
    if Path(args.direct).exists():
        results["direct"] = score_artifact(Path(args.benchmark), Path(args.direct))
    if Path(args.np_lora).exists():
        results["np_lora"] = score_artifact(Path(args.benchmark), Path(args.np_lora))
    if Path(args.np_lora_hard).exists():
        results["np_lora_hard"] = score_artifact(Path(args.benchmark), Path(args.np_lora_hard))
    for item in args.extra:
        if "=" not in item:
            raise ValueError(f"--extra must be METHOD=PATH, got {item!r}")
        method, path = item.split("=", 1)
        if Path(path).exists():
            results[method] = score_artifact(Path(args.benchmark), Path(path))
    if not results:
        raise FileNotFoundError(
            "No method artifacts found; expected at least one results.npz path from "
            "--direct, --np-lora, --np-lora-hard, or --extra."
        )

    scores = {"experiments": {"projection_fusion_core": {"results": results}}}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
