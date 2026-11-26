#!/usr/bin/env python3
"""Sensitivity of the benchmark's conclusions to the generator settings (maintainer tool).

For the default configuration and a few deliberately shifted ones (style- or
content-dominant adapters, low or high subspace overlap) it builds a fresh 24-pair
split and reports the projection-strength sweep (direct, mu in 0.1..10, hard), the
adapters' own similarity, and how much a per-pair choice of the projection strength
(an oracle that knows the truth) could add. Writes eval/test/calibration.json.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_benchmark as bb  # noqa: E402
import score_test as st  # noqa: E402

CAL_SEED = 123457
ALPHAS = {"direct": 0.0, "mu_0.1": 0.1 / 1.1, "mu_0.25": 0.2, "mu_0.5": 1 / 3, "mu_1": 0.5,
          "mu_2": 2 / 3, "mu_4": 0.8, "mu_10": 10 / 11, "hard": 1.0}


def merged(inputs: dict, alpha: float, which: str = "merge") -> dict:
    out = {}
    for pair in range(int(inputs["n_pairs"])):
        for layer in range(int(inputs["n_layers"])):
            p = f"pair{pair:03d}_layer{layer:02d}"
            g = lambda s: inputs[f"{p}_{s}"].astype(np.float64)  # noqa: E731
            dc, ds = g("content_B") @ g("content_A"), g("style_B") @ g("style_A")
            if which == "content_only":
                out[f"{p}_merged"] = dc
                continue
            if which == "style_only":
                out[f"{p}_merged"] = ds
                continue
            if which == "scale_content":
                out[f"{p}_merged"] = ds + alpha * dc
                continue
            _, _, vt = np.linalg.svd(ds, full_matrices=False)
            q = vt[: g("style_A").shape[0]].T
            out[f"{p}_merged"] = ds + dc - alpha * (dc @ q) @ q.T
    return out


def evaluate(cfg: bb.Config, n_pairs: int = 24) -> dict:
    inputs, truth, fit = bb.build_split("test", cfg, n_pairs=n_pairs, split_seed=CAL_SEED)
    res = {"lora_train_residual": fit}
    per_pair = {}
    for name, alpha in ALPHAS.items():
        c, s = st.pair_similarities(truth, merged(inputs, alpha))
        res[name] = st.aggregate(c, s)
        cp, sp = c.mean(axis=1), s.mean(axis=1)
        per_pair[name] = 2 * cp * sp / np.maximum(cp + sp, 1e-12)
    for scale in (0.5, 0.67, 0.8):
        c, s = st.pair_similarities(truth, merged(inputs, scale, "scale_content"))
        res[f"weighted_content_x{scale}"] = st.aggregate(c, s)
    stack = np.stack([per_pair[k] for k in ALPHAS])
    res["oracle_per_pair_alpha_s_harm"] = float(stack.max(axis=0).mean())
    res["best_alpha_share"] = {k: float(np.mean(stack.argmax(axis=0) == i)) for i, k in enumerate(ALPHAS)}
    c, _ = st.pair_similarities(truth, merged(inputs, 0.0, "content_only"))
    _, s = st.pair_similarities(truth, merged(inputs, 0.0, "style_only"))
    res["content_lora_alone_content_similarity"] = float(c.mean())
    res["style_lora_alone_style_similarity"] = float(s.mean())
    return res


def main() -> None:
    base = bb.default_config()
    configs = {
        "default": base,
        "narrow_strength": replace(base, content_energy=(0.7, 1.5)),
        "style_dominant": replace(base, content_energy=(0.25, 0.6)),
        "symmetric_strength": replace(base, content_energy=(0.35, 2.8)),
        "strongly_content_dominant": replace(base, content_energy=(2.0, 6.0)),
        "low_overlap": replace(base, overlap=(0.05, 0.4)),
        "high_overlap": replace(base, overlap=(0.7, 0.95)),
        "with_prior_preservation": replace(base, prior_shots=32, prior_weight=1.0),
        "fewer_samples_per_target": replace(base, samples_per_image=max(1, base.samples_per_image // 4)),
        "more_targets": replace(base, content_images=2 * base.content_images,
                                style_images=2 * base.style_images),
        "higher_mean_activation": replace(base, mean_energy=4 * base.mean_energy),
    }
    report = {}
    for name, cfg in configs.items():
        report[name] = {"config": asdict(cfg), "results": evaluate(cfg)}
        r = report[name]["results"]
        row = "  ".join(f"{k}={r[k]['s_harm']:.4f}" for k in ALPHAS)
        print(f"[{name}] s_harm: {row}")
        print(f"[{name}] content/style: " + "  ".join(
            f"{k}=({r[k]['content_similarity']:.3f},{r[k]['style_similarity']:.3f})" for k in ALPHAS))
        print(f"[{name}] weighted merges s_harm: " + "  ".join(
            f"{k}={r[k]['s_harm']:.4f}" for k in r if k.startswith("weighted_content")))
        print(f"[{name}] oracle per-pair alpha s_harm={r['oracle_per_pair_alpha_s_harm']:.4f}; "
              f"adapters alone: content {r['content_lora_alone_content_similarity']:.3f}, "
              f"style {r['style_lora_alone_style_similarity']:.3f}; train residual {r['lora_train_residual']:.3f}")
        print(f"[{name}] best alpha share: {json.dumps(r['best_alpha_share'])}", flush=True)
        (HERE / "calibration.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
