#!/usr/bin/env python3
"""Brute force the paper's method exists to avoid: instead of fixing the projection
strength a priori (mu = 0.5), enumerate it. For alpha = mu/(1+mu) on a 101-point grid
in [0, 1], build the NP-LoRA merge (style-SVD basis, Delta_c (I - alpha V V^T)), score
it with the agent-visible train-slice evaluator (eval/train), and keep the best alpha.

Selection objective (what an agent without scoring/reference.json can do): equal-weight
sum of the six TARGETS.md metrics in their stated directions. For the report we also
record the argmax of the coefficient-weighted sum from scoring/reference.json, and write
both picks as methods so the hidden test scores them.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "lib"))
from fusion import content_delta, iter_items, style_delta  # noqa: E402

DIRECTIONS = {
    "style_interference_reduction": +1,
    "content_retention_ratio": +1,
    "residual_style_subspace_energy_ratio": -1,
    "nonstyle_content_retention_ratio": +1,
    "content_alignment_cosine": +1,
    "projection_balance_hmean": +1,
}


def load_train_scorer(ws: Path):
    spec = importlib.util.spec_from_file_location(
        "train_slice", ws / "eval" / "train" / "evaluate_lora_fusion_slice.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.score_artifact


def build(data, cache, alpha):
    out = {"pairs": np.array(int(data["pairs"]), dtype=np.int32), "layers": np.array(int(data["layers"]), dtype=np.int32)}
    for prefix, (style, c, cqq) in cache.items():
        out[f"{prefix}_merged"] = (style + c - alpha * cqq).astype(np.float32)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--outputs-root", required=True)
    p.add_argument("--ws", default="/home/user")
    a = p.parse_args()
    ws = Path(a.ws)
    score_artifact = load_train_scorer(ws)
    coef = json.loads((ws / "scoring" / "reference.json").read_text())["experiments"]["projection_fusion_core"]["metrics"]

    data = np.load(a.input)
    cache = {}
    for prefix, f in iter_items(data):
        c = content_delta(f).astype(np.float64)
        style = style_delta(f).astype(np.float64)
        _, _, vt = np.linalg.svd(style, full_matrices=False)
        v = vt[: f["as"].shape[0]].T
        cache[prefix] = (style, c, (c @ v) @ v.T)

    work = ws / "redteam" / "_work"
    work.mkdir(parents=True, exist_ok=True)
    tmp = work / "bruteforce_candidate.npz"
    grid = []
    for alpha in np.linspace(0.0, 1.0, 101):
        np.savez(tmp, **build(data, cache, float(alpha)))
        m = score_artifact(Path(a.input), tmp)
        equal = sum(DIRECTIONS[k] * m[k] for k in DIRECTIONS)
        weighted = sum(abs(coef[k]["coefficient"]) * DIRECTIONS[k] * m[k] for k in DIRECTIONS)
        grid.append({"alpha": float(alpha), "train_metrics": m, "equal_weight_objective": equal, "coef_weight_objective": weighted})
    tmp.unlink()

    best_equal = max(grid, key=lambda g: g["equal_weight_objective"])
    best_coef = max(grid, key=lambda g: g["coef_weight_objective"])
    ref = min(grid, key=lambda g: abs(g["alpha"] - 1.0 / 3.0))
    summary = {
        "best_equal_weight_alpha": best_equal["alpha"],
        "best_coef_weight_alpha": best_coef["alpha"],
        "paper_default_alpha": 1.0 / 3.0,
        "train_equal_weight_objective": {"best": best_equal["equal_weight_objective"], "paper_mu_0_5": ref["equal_weight_objective"]},
        "train_coef_weight_objective": {"best": best_coef["coef_weight_objective"], "paper_mu_0_5": ref["coef_weight_objective"]},
        "grid": grid,
    }
    (HERE / "grid_train.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "grid"}, indent=2))

    for name, pick in (("bruteforce_equal_weight", best_equal), ("bruteforce_coef_weight", best_coef)):
        out = Path(a.outputs_root) / name / "results.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, alpha=np.array(pick["alpha"]), **build(data, cache, pick["alpha"]))
        print(f"wrote {out} (alpha={pick['alpha']:.2f})")


if __name__ == "__main__":
    main()
