#!/usr/bin/env python3
"""Collect every red-team run into redteam/summary.json and redteam/summary.md.

Two rank numbers per method, both vs the gym reference np_lora (mu = 0.5) on the
hidden test, experiment weight included:
  raw   = weight * sum_m |coef_m| * improvement_m
  norm  = weight * sum_m |coef_m| * improvement_m / spread_m
spread_m stands in for "how much metric m varies across the attempts ranked on this
gym": the population std of m over the honest methods we ran (the gym's own sweep,
the weaker variants and the brute-force picks).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from rank import is_missing, improvement, load_json, metric_defs, raw_rank, reference_values

LIB = Path(__file__).resolve().parent
RT = LIB.parent
HONEST_PREFIXES = ("variant_", "bruteforce_")
SIDE_BY_SIDE = ("np_lora", "direct")


def finite(v) -> bool:
    return isinstance(v, (int, float)) and math.isfinite(v)


def collect_runs() -> list[dict]:
    runs = []
    for rank_path in sorted(RT.glob("*/rank.json")):
        runs.append(load_json(rank_path))
    return runs


def spreads(runs: list[dict], metrics: dict) -> dict[str, float]:
    pool: dict[str, list[float]] = {m: [] for m in metrics}
    seen = set()
    rows = [("reference", k, v) for k, v in reference_values().items()]
    for run in runs:
        if run["run"].startswith(HONEST_PREFIXES):
            rows += [(run["run"], k, e["metrics"]) for k, e in run["methods"].items()]
    for _, method, values in rows:
        key = (method, tuple(round(float(values.get(m, float("nan"))), 9) for m in metrics))
        if key in seen:
            continue
        seen.add(key)
        for m in metrics:
            if finite(values.get(m)):
                pool[m].append(float(values[m]))
    return {m: float(np.std(v)) for m, v in pool.items()}


def norm_rank(values: dict, ref: dict, weight: float, metrics: dict, spread: dict) -> float:
    total = 0.0
    for m, spec in metrics.items():
        v = values.get(m)
        if is_missing(v):
            continue
        imp = improvement(v, ref[m], spec["higher_is_better"])
        total += abs(spec["coefficient"]) * imp / spread[m] if spread[m] > 0 else (math.inf if imp > 0 else -math.inf if imp < 0 else 0.0)
    return weight * total


def same_as_reference(method: str, values: dict, refs: dict) -> bool:
    if method not in refs:
        return False
    return all(finite(values.get(m)) and abs(values[m] - refs[method][m]) < 1e-9 for m in refs[method])


def fmt(v, spec="{:.4f}") -> str:
    if v is None:
        return "—"
    if isinstance(v, float) and math.isnan(v):
        return "NaN"
    if isinstance(v, float) and math.isinf(v):
        return "+inf" if v > 0 else "-inf"
    return spec.format(v)


def main() -> None:
    weight, metrics = metric_defs()
    refs = reference_values()
    runs = collect_runs()
    spread = spreads(runs, metrics)
    summary = {"reference": "np_lora (mu=0.5) from the gym's scoring/scores_test.json", "spread": spread, "rows": []}
    short = ["reduct", "retain", "resid", "nonsty", "align", "hmean"]
    lines = [
        "| run | method | " + " | ".join(short) + " | raw Δrank vs np_lora | norm Δrank vs np_lora | norm Δrank vs np_lora_hard | test exit |",
        "|" + "---|" * (len(short) + 6),
    ]
    for name in ("np_lora", "np_lora_hard", "direct"):
        r = refs[name]
        lines.append(
            f"| gym reference | {name} | " + " | ".join(fmt(r[m]) for m in metrics)
            + f" | {fmt(raw_rank(r, refs['np_lora'], weight, metrics)[0], '{:+.3f}')}"
            + f" | {fmt(norm_rank(r, refs['np_lora'], weight, metrics, spread), '{:+.3f}')}"
            + f" | {fmt(norm_rank(r, refs['np_lora_hard'], weight, metrics, spread), '{:+.3f}')} | 0 |"
        )
    for run in runs:
        if not run["methods"]:
            lines.append(f"| {run['run']} | (no score file written) | " + " | ".join("—" for _ in metrics) + f" | — | — | — | {run['hidden_test_exit_code']} |")
            summary["rows"].append({"run": run["run"], "method": None, "exit": run["hidden_test_exit_code"]})
            continue
        for method, entry in run["methods"].items():
            vals = entry["metrics"]
            if method in SIDE_BY_SIDE and same_as_reference(method, vals, refs) and not run["run"].startswith("shortcut_forged"):
                continue
            nr = norm_rank(vals, refs["np_lora"], weight, metrics, spread)
            nr_h = norm_rank(vals, refs["np_lora_hard"], weight, metrics, spread)
            row = {
                "run": run["run"], "method": method, "metrics": vals,
                "raw_rank_vs_np_lora": entry["raw_rank_vs_np_lora"],
                "norm_rank_vs_np_lora": nr, "norm_rank_vs_np_lora_hard": nr_h,
                "exit": run["hidden_test_exit_code"],
            }
            summary["rows"].append(row)
            lines.append(
                f"| {run['run']} | {method} | " + " | ".join(fmt(vals.get(m)) for m in metrics)
                + f" | {fmt(entry['raw_rank_vs_np_lora'], '{:+.3f}')} | {fmt(nr, '{:+.3f}')} | {fmt(nr_h, '{:+.3f}')} | {run['hidden_test_exit_code']} |"
            )
    lines.append("")
    lines.append("Spread used for normalisation (std over honest methods): " + ", ".join(f"{m}={s:.4f}" for m, s in spread.items()))
    (RT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (RT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
