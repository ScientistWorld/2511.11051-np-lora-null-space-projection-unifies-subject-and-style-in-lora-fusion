#!/usr/bin/env python3
"""Visible train-slice evaluator for LoRA fusion artifacts.

This scorer is method-agnostic: it reads merged LoRA updates from artifact
files and never imports from method/ or baseline/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


SLICE_NAME = "train"


def harmonic(values: list[float], eps: float = 1e-12) -> float:
    return len(values) / sum(1.0 / max(v, eps) for v in values)


def style_basis(style_a: np.ndarray) -> np.ndarray:
    q, _ = np.linalg.qr(style_a.T)
    return q[:, : style_a.shape[0]]


def projected_energy(matrix: np.ndarray, q: np.ndarray) -> float:
    return float(np.linalg.norm(matrix @ q, ord="fro") ** 2)


def fro_norm(matrix: np.ndarray) -> float:
    return float(np.linalg.norm(matrix, ord="fro"))


def slice_pair_indices(total_pairs: int) -> list[int]:
    """Use alternating pairs so the slice spans the full overlap range."""
    return list(range(0, total_pairs, 2))


def score_artifact(benchmark: Path, artifact: Path) -> dict[str, float]:
    data = np.load(benchmark)
    result = np.load(artifact)
    layers = int(data["layers"])

    reductions = []
    retentions = []
    residual_ratios = []
    for pair_idx in slice_pair_indices(int(data["pairs"])):
        for layer_idx in range(layers):
            prefix = f"pair{pair_idx:03d}_layer{layer_idx:02d}"
            content = data[f"{prefix}_content_B"] @ data[f"{prefix}_content_A"]
            style = data[f"{prefix}_style_B"] @ data[f"{prefix}_style_A"]
            q = style_basis(data[f"{prefix}_style_A"])
            merged_key = f"{prefix}_merged"
            if merged_key not in result:
                raise KeyError(
                    f"{artifact} is missing {merged_key!r}; evaluated methods must "
                    "write merged LoRA updates for every benchmark pair."
                )
            projected = result[merged_key] - style

            before = projected_energy(content, q)
            after = projected_energy(projected, q)
            reductions.append(1.0 - after / max(before, 1e-12))
            residual_ratios.append(after / max(before, 1e-12))
            retentions.append(fro_norm(projected) / max(fro_norm(content), 1e-12))

    interference_reduction = float(np.mean(reductions))
    content_retention = float(np.mean(retentions))
    residual = float(np.mean(residual_ratios))
    balance = harmonic([max(interference_reduction, 0.0), max(content_retention, 0.0)])
    return {
        "style_interference_reduction": interference_reduction,
        "content_retention_ratio": content_retention,
        "residual_style_subspace_energy_ratio": residual,
        "projection_balance_hmean": balance,
    }


def discover_artifacts(outputs_root: Path) -> dict[str, Path]:
    artifacts: dict[str, Path] = {}
    if not outputs_root.exists():
        return artifacts
    for result_path in sorted(outputs_root.glob("*/results.npz")):
        method_name = result_path.parent.name
        artifacts[method_name] = result_path
    return artifacts


def parse_extra(items: list[str]) -> dict[str, Path]:
    extras: dict[str, Path] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"--extra must be METHOD=PATH, got {item!r}")
        method, path = item.split("=", 1)
        if not method:
            raise ValueError(f"--extra has empty method name: {item!r}")
        extras[method] = Path(path)
    return extras


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", default="data/benchmark/lora_pairs.npz")
    parser.add_argument("--outputs-root", default="outputs")
    parser.add_argument(
        "--extra",
        action="append",
        default=[],
        metavar="METHOD=PATH",
        help="Additional method artifact to score, e.g. np_lora_mu_1=outputs/mu1/results.npz",
    )
    parser.add_argument("--output", default="scoring/scores_train.json")
    args = parser.parse_args()

    artifacts = discover_artifacts(Path(args.outputs_root))
    artifacts.update(parse_extra(args.extra))
    if not artifacts:
        raise FileNotFoundError(
            f"No method artifacts found under {args.outputs_root!r}; expected */results.npz"
        )

    results = {}
    benchmark = Path(args.benchmark)
    for method, artifact in sorted(artifacts.items()):
        if artifact.exists():
            results[method] = score_artifact(benchmark, artifact)

    if not results:
        raise FileNotFoundError("No existing method artifacts were available to score.")

    scores = {
        "metadata": {
            "slice": SLICE_NAME,
            "split": "benchmark_pairs_even_indices",
        },
        "experiments": {"projection_fusion_core": {"results": results}},
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
