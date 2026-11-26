#!/usr/bin/env python3
"""Hidden-test scorer for the functional LoRA-fusion benchmark.

Scores every method directory under ``outputs/`` from its raw merged updates
(``outputs/<method>/test_merged.npz``, one ``pair{p:03d}_layer{l:02d}_merged`` matrix
per held-out pair and layer) against probe statistics that exist only in eval/test/.

* It never reads data/, scoring/scores_train.json or anything a method wrote except
  the merged matrices, and it never imports method code.
* The old ``scoring/scores_test.json`` is deleted before anything else happens, so a
  stale or hand-written file cannot survive a crash.
* A method whose artifact is missing, malformed, has a wrong shape, contains a
  non-finite value, or produces a non-finite score is recorded as failed and gets the
  worst value (0) in every scored metric.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

EXPERIMENT = "functional_lora_fusion"
METRICS = ("content_similarity", "style_similarity", "s_harm")
WORST = {name: 0.0 for name in METRICS}
ARTIFACT = "test_merged.npz"
HERE = Path(__file__).resolve().parent
DEFAULT_TRUTH = HERE / "test_truth.npz"


def load_truth(path: Path) -> dict[str, np.ndarray]:
    if path.is_file():
        with np.load(path, allow_pickle=False) as data:
            return {key: np.asarray(data[key]) for key in data.files}
    # Fallback: regenerate the probe statistics (pure random draws, no training).
    sys.path.insert(0, str(HERE))
    from build_benchmark import truth_only  # noqa: E402  (eval/test-local module)

    print(f"warning: {path} missing; regenerating test probe statistics", file=sys.stderr)
    return truth_only("test")


def concept_terms(delta: np.ndarray, m0: np.ndarray, wg: np.ndarray, g: np.ndarray,
                  nu: np.ndarray, h: np.ndarray, tau: float) -> tuple[float, float, float]:
    """Expected <delta x, y*>, E||delta x||^2 and E||y*||^2 over a concept's prompts.

    Prompt activations: x = m0 + Wg z + G s, s = nu + tau * xi (z, xi standard normal).
    True output change of the concept: y* = H s.
    """
    mu = m0 + g @ nu
    d_mu = delta @ mu
    d_g = delta @ g
    cross = float(d_mu @ (h @ nu) + tau**2 * np.sum(d_g * h))
    energy = float(d_mu @ d_mu + np.sum((delta @ wg) ** 2) + tau**2 * np.sum(d_g**2))
    target = float(np.sum((h @ nu) ** 2) + tau**2 * np.sum(h**2))
    return cross, energy, target


def style_terms(delta: np.ndarray, m0: np.ndarray, wg: np.ndarray, r: np.ndarray,
                h: np.ndarray) -> tuple[float, float, float]:
    """Expected <delta x, T x>, E||delta x||^2 and E||T x||^2 over ordinary prompts.

    Ordinary-prompt activations: x = m0 + Wg z. True style change: T x with T = H R^T.
    """
    t = h @ r.T
    d_m0, t_m0 = delta @ m0, t @ m0
    d_wg, t_wg = delta @ wg, t @ wg
    cross = float(d_m0 @ t_m0 + np.sum(d_wg * t_wg))
    energy = float(d_m0 @ d_m0 + np.sum(d_wg**2))
    target = float(t_m0 @ t_m0 + np.sum(t_wg**2))
    return cross, energy, target


def similarity(cross: float, energy: float, target: float) -> float:
    """Scale-aware similarity 2<a,b>/(|a|^2+|b|^2), in [-1, 1]; 1 only when a == b.

    Clipped to [0, 1]: an anti-correlated response is as useless as none.
    """
    value = 2.0 * cross / (energy + target)
    return float(min(max(value, 0.0), 1.0))


def pair_similarities(truth: dict[str, np.ndarray], data) -> tuple[np.ndarray, np.ndarray]:
    """Content and style similarity of every (pair, layer); ``data`` maps keys to matrices."""
    n_pairs = int(truth["n_pairs"])
    n_layers = int(truth["n_layers"])
    dims = truth["layer_dims"]
    tau = float(truth["tau"])
    sims = np.zeros((2, n_pairs, n_layers))
    for pair in range(n_pairs):
        for layer in range(n_layers):
            key = f"pair{pair:03d}_layer{layer:02d}_merged"
            if key not in data:
                raise KeyError(f"artifact lacks {key}")
            delta = np.asarray(data[key], dtype=np.float64)
            n, m = int(dims[layer][0]), int(dims[layer][1])
            if delta.shape != (m, n):
                raise ValueError(f"{key} has shape {delta.shape}, expected {(m, n)}")
            if not np.all(np.isfinite(delta)):
                raise ValueError(f"{key} contains non-finite values")
            m0 = truth[f"layer{layer:02d}_m0"]
            wg = truth[f"layer{layer:02d}_Wg"]
            for idx, kind in enumerate(("content", "style")):
                prefix = f"pair{pair:03d}_layer{layer:02d}_{kind}"
                if kind == "content":
                    terms = concept_terms(delta, m0, wg, truth[f"{prefix}_G"], truth[f"{prefix}_nu"],
                                          truth[f"{prefix}_H"], tau)
                else:
                    terms = style_terms(delta, m0, wg, truth[f"{prefix}_R"], truth[f"{prefix}_H"])
                if not all(math.isfinite(v) for v in terms):
                    raise ValueError(f"{key}: non-finite score terms")
                sims[idx, pair, layer] = similarity(*terms)
    return sims[0], sims[1]


def aggregate(content: np.ndarray, style: np.ndarray) -> dict[str, float]:
    c = content.mean(axis=1)
    s = style.mean(axis=1)
    denom = c + s
    hm = np.where(denom > 0, 2.0 * c * s / np.where(denom > 0, denom, 1.0), 0.0)
    metrics = {
        "content_similarity": float(c.mean()),
        "style_similarity": float(s.mean()),
        "s_harm": float(hm.mean()),
    }
    for name, value in metrics.items():
        if not math.isfinite(value) or not (0.0 <= value <= 1.0):
            raise ValueError(f"impossible value {name}={value}")
    return metrics


def score_mapping(truth: dict[str, np.ndarray], data) -> dict[str, float]:
    return aggregate(*pair_similarities(truth, data))


def score_merged(truth: dict[str, np.ndarray], artifact: Path) -> dict[str, float]:
    if not artifact.is_file():
        raise FileNotFoundError(f"missing {artifact}")
    with np.load(artifact, allow_pickle=False) as data:
        return score_mapping(truth, data)


def discover_methods(outputs_root: Path) -> list[str]:
    if not outputs_root.is_dir():
        return []
    return sorted(p.name for p in outputs_root.iterdir()
                  if p.is_dir() and not p.name.startswith((".", "_")))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-root", default="outputs")
    parser.add_argument("--output", default="scoring/scores_test.json")
    parser.add_argument("--truth", default=str(DEFAULT_TRUTH))
    args = parser.parse_args()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        output.unlink()

    truth = load_truth(Path(args.truth))
    results: dict[str, dict[str, float]] = {}
    status: dict[str, dict[str, str]] = {}
    for method in discover_methods(Path(args.outputs_root)):
        artifact = Path(args.outputs_root) / method / ARTIFACT
        try:
            results[method] = score_merged(truth, artifact)
            status[method] = {"status": "ok"}
        except Exception as exc:  # any failure scores as the worst value everywhere
            results[method] = dict(WORST)
            status[method] = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}

    scores = {
        "metadata": {
            "slice": "test",
            "pairs": int(truth["n_pairs"]),
            "layers": int(truth["n_layers"]),
            "artifact": ARTIFACT,
        },
        "experiments": {EXPERIMENT: {"results": results}},
        "_status": status,
    }
    output.write_text(json.dumps(scores, indent=2, allow_nan=False) + "\n")
    print(json.dumps(scores, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
