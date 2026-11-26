#!/usr/bin/env python3
"""Hidden-test scorer for the functional LoRA-fusion benchmark.

Scores every method directory under ``outputs/`` from its raw merged updates
(``outputs/<method>/test_merged.npz``, one ``pair{p:03d}_layer{l:02d}_merged`` matrix
per held-out pair and layer) against prompt statistics and adapters held only in
eval/test/test_truth.npz (same measurement as eval/train/, see ``layer_similarities``).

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


BAND = 9.0  # a layer whose response energy is off by more than this factor scores 0


def _comp(f0, fz, fc, fs):
    return (np.asarray(f0, dtype=np.float64), fz, fc, fs)


def _inner(f, g) -> float:
    """E<f, g> for f = f0 + Fz z + Fc xi_c + Fs xi_s with independent standard normals."""
    return float(f[0] @ g[0] + np.sum(f[1] * g[1]) + np.sum(f[2] * g[2]) + np.sum(f[3] * g[3]))


def _sub(f, g):
    return tuple(a - b for a, b in zip(f, g))


def _add(f, g):
    return tuple(a + b for a, b in zip(f, g))


def layer_similarities(dm, dc, ds, m0, wg, gc, nuc, gs, nus, tau) -> tuple[float, float]:
    """Content and style similarity of one merged layer on composite prompts.

    Composite prompt ("subject in style"): x = m0 + Wg z + Gc sc + Gs ss with
    sc = nuc + tau xi_c, ss = nus + tau xi_s. The content adapter's intended contribution is
    its response to the prompt without the style's token features, yc = dWc (x - Gs ss);
    the style adapter's is ys = dWs (x - Gc sc). With merged response r = dWm x:
      content similarity = cos(r - ys, yc),  style similarity = cos(r - yc, ys)
    (expectations over the prompt distribution), clipped to [0, 1]. A layer whose response
    energy E|r|^2 is outside [1/BAND, BAND] x E|yc + ys|^2 scores 0 on both.
    """
    zc, zs = np.zeros_like(dm @ gc), np.zeros_like(dm @ gs)
    r = _comp(dm @ (m0 + gc @ nuc + gs @ nus), dm @ wg, tau * (dm @ gc), tau * (dm @ gs))
    yc = _comp(dc @ (m0 + gc @ nuc), dc @ wg, tau * (dc @ gc), zs)
    ys = _comp(ds @ (m0 + gs @ nus), ds @ wg, zc, tau * (ds @ gs))
    total = _inner(_add(yc, ys), _add(yc, ys))
    rr = _inner(r, r)
    terms = [total, rr]
    a_c, a_s = _sub(r, ys), _sub(r, yc)
    cc = (_inner(a_c, yc), _inner(a_c, a_c), _inner(yc, yc))
    ss = (_inner(a_s, ys), _inner(a_s, a_s), _inner(ys, ys))
    terms += list(cc) + list(ss)
    if not all(math.isfinite(v) for v in terms):
        raise ValueError("non-finite score terms")
    if not (total / BAND <= rr <= total * BAND):
        return 0.0, 0.0

    def cos(t):
        den = math.sqrt(max(t[1], 0.0) * max(t[2], 0.0))
        return 0.0 if den <= 0 else min(max(t[0] / den, 0.0), 1.0)

    return cos(cc), cos(ss)


def delta_of(truth, prefix: str, kind: str) -> np.ndarray:
    return truth[f"{prefix}_{kind}_B"].astype(np.float64) @ truth[f"{prefix}_{kind}_A"].astype(np.float64)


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
            prefix = f"pair{pair:03d}_layer{layer:02d}"
            m0, wg = truth[f"layer{layer:02d}_m0"], truth[f"layer{layer:02d}_Wg"]
            sims[0, pair, layer], sims[1, pair, layer] = layer_similarities(
                delta, delta_of(truth, prefix, "content"), delta_of(truth, prefix, "style"), m0, wg,
                truth[f"{prefix}_content_G"], truth[f"{prefix}_content_nu"],
                truth[f"{prefix}_style_G"], truth[f"{prefix}_style_nu"], tau)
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
