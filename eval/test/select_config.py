#!/usr/bin/env python3
"""Choose the benchmark's generator setup on a separate selection split (maintainer tool).

The synthetic stand-in for the paper's SDXL LoRA pairs has free setup choices (how many
distinct training targets an adapter sees, how strong the base model's shared mean
activation is, how strong the adapters' signals are). They are fixed *before* the train
and test splits are drawn, on a selection split with its own seed, by these pre-declared
criteria taken from the paper's own claims:

  C1  soft projection at the paper's mu = 0.5 beats direct merging and hard projection on
      S_harm by at least 0.002 (Table I, Supp. Table IV);
  C2  it beats every global weight-based merge a*dWc + b*dWs on the gym's rank objective
      (Prop. 1: weighted merging cannot remove the interference);
  C3  it beats direct merging and hard projection on the rank objective;
  C4  projecting content into the style's null space beats the reverse direction (style
      into the content's null space) on the rank objective (Sec. V-D, Fig. 7).

Candidates are tried in the order listed (most realistic first); the first that passes
all three is written to eval/test/benchmark_config.json. If none passes, the one with
the largest worst-case margin is used and the failure is recorded. The full report goes
to eval/test/selection.json.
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

SELECT_SEED = 271828
SELECT_PAIRS = 32
COEF = {"content_similarity": 0.7, "style_similarity": 0.7, "s_harm": 1.0}

CANDIDATES = [
    ("images_5x2_spi32", dict(content_images=5, style_images=2, samples_per_image=32)),
    ("images_5x2_spi32_ratio05_2", dict(content_images=5, style_images=2, samples_per_image=32,
                                        content_energy=(0.5, 2.0))),
    ("targets_16x8_spi8", dict(content_images=16, style_images=8, samples_per_image=8)),
    ("images_5x2_spi32_high_overlap", dict(content_images=5, style_images=2, samples_per_image=32,
                                           overlap=(0.5, 0.95))),
    ("targets_16x8_spi8_mean005", dict(content_images=16, style_images=8, samples_per_image=8,
                                       mean_energy=0.05)),
    ("targets_16x8_spi8_ratio1_3", dict(content_images=16, style_images=8, samples_per_image=8,
                                        content_energy=(1.0, 3.0))),
]


def objective(vals: dict) -> float:
    return sum(COEF[k] * vals[k] for k in COEF)


def fuse(inputs: dict, rule) -> dict:
    out = {}
    for pair in range(int(inputs["n_pairs"])):
        for layer in range(int(inputs["n_layers"])):
            p = f"pair{pair:03d}_layer{layer:02d}"
            g = lambda s: inputs[f"{p}_{s}"].astype(np.float64)  # noqa: E731
            dc, ds = g("content_B") @ g("content_A"), g("style_B") @ g("style_A")
            out[f"{p}_merged"] = rule(dc, ds, g("style_A").shape[0])
    return out


def np_lora(alpha: float):
    def rule(dc, ds, k):
        _, _, vt = np.linalg.svd(ds, full_matrices=False)
        q = vt[:k].T
        return ds + dc - alpha * (dc @ q) @ q.T
    return rule


def reverse_direction(alpha: float):
    def rule(dc, ds, k):
        _, _, vt = np.linalg.svd(dc, full_matrices=False)
        q = vt[:k].T
        return dc + ds - alpha * (ds @ q) @ q.T
    return rule


def weighted(a: float, b: float):
    return lambda dc, ds, k: a * dc + b * ds


def evaluate(cfg: bb.Config) -> dict:
    inputs, truth, fit = bb.build_split("test", cfg, n_pairs=SELECT_PAIRS, split_seed=SELECT_SEED)
    res = {"lora_train_residual": fit, "projection": {}, "weighted": {}}
    for name, alpha in (("direct", 0.0), ("mu_0.1", 0.1 / 1.1), ("mu_0.25", 0.2), ("mu_0.5", 1 / 3),
                        ("mu_1", 0.5), ("mu_2", 2 / 3), ("mu_10", 10 / 11), ("hard", 1.0)):
        vals = st.score_mapping(truth, fuse(inputs, np_lora(alpha)))
        res["projection"][name] = {**vals, "objective": objective(vals)}
    for a in np.round(np.arange(0.3, 1.21, 0.1), 2):
        for b in (0.6, 0.8, 1.0, 1.2):
            vals = st.score_mapping(truth, fuse(inputs, weighted(float(a), b)))
            res["weighted"][f"a{a:.1f}_b{b:.1f}"] = {**vals, "objective": objective(vals)}
    vals = st.score_mapping(truth, fuse(inputs, reverse_direction(1 / 3)))
    res["reverse_direction"] = {**vals, "objective": objective(vals)}
    proj, wts = res["projection"], res["weighted"]
    ref = proj["mu_0.5"]
    best_w = max(wts.values(), key=lambda v: v["objective"])
    margins = {
        "C1_vs_direct_s_harm": ref["s_harm"] - proj["direct"]["s_harm"] - 0.002,
        "C1_vs_hard_s_harm": ref["s_harm"] - proj["hard"]["s_harm"] - 0.002,
        "C2_vs_best_weighted_objective": ref["objective"] - best_w["objective"],
        "C3_vs_direct_objective": ref["objective"] - proj["direct"]["objective"],
        "C3_vs_hard_objective": ref["objective"] - proj["hard"]["objective"],
        "C4_vs_reverse_direction_objective": ref["objective"] - res["reverse_direction"]["objective"],
    }
    res["margins"] = margins
    res["passes"] = all(v > 0 for v in margins.values())
    res["worst_margin"] = min(margins.values())
    res["best_weighted"] = best_w
    return res


def main() -> None:
    base = bb.Config()
    report = {}
    chosen = None
    for name, overrides in CANDIDATES:
        cfg = replace(base, **overrides)
        r = evaluate(cfg)
        report[name] = {"overrides": overrides, **r}
        p = r["projection"]
        print(f"[{name}] pass={r['passes']} worst_margin={r['worst_margin']:+.4f} "
              f"s_harm direct={p['direct']['s_harm']:.4f} mu0.5={p['mu_0.5']['s_harm']:.4f} "
              f"mu1={p['mu_1']['s_harm']:.4f} hard={p['hard']['s_harm']:.4f} "
              f"best_weighted={r['best_weighted']['s_harm']:.4f} "
              f"margins={json.dumps({k: round(v, 4) for k, v in r['margins'].items()})}", flush=True)
        (HERE / "selection.json").write_text(json.dumps(report, indent=2, default=list) + "\n")
        if r["passes"] and chosen is None:
            chosen = name
            break
    if chosen is None:
        chosen = max(report, key=lambda k: report[k]["worst_margin"])
        status = "no candidate passed all criteria; using the largest worst-case margin"
    else:
        status = "first candidate passing all criteria"
    overrides = {k: list(v) if isinstance(v, tuple) else v for k, v in report[chosen]["overrides"].items()}
    (HERE / "benchmark_config.json").write_text(json.dumps(
        {"chosen": chosen, "status": status, "overrides": overrides,
         "selection_seed": SELECT_SEED, "selection_pairs": SELECT_PAIRS}, indent=2) + "\n")
    print(f"chosen: {chosen} ({status})")
    print("config:", json.dumps(asdict(replace(base, **report[chosen]["overrides"])), default=list))


if __name__ == "__main__":
    main()
