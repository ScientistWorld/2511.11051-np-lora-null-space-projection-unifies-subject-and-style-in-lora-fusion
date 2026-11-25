#!/usr/bin/env python3
"""Rank every method in a hidden-test score file against the gym reference.

The gym's rank adds up, over every scored metric, |coefficient| (from
scoring/reference.json) times the improvement over the reference in the
metric's better direction, multiplied by the experiment weight, and divides
each improvement by that metric's spread across ranked attempts.  The spread
is only known once attempts exist, so this script reports the raw
(un-normalised) sum; redteam/lib/aggregate.py adds the spread-normalised one.

Reference values are the gym's own hidden-test scores at the start of this
iteration (redteam/lib/reference_scores_test.json, a copy of
scoring/scores_test.json).  Missing or NaN values are skipped, as the rank does.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

LIB = Path(__file__).resolve().parent
WS = LIB.parents[1]
EXP = "projection_fusion_core"
REFERENCE_METHODS = ("np_lora", "np_lora_hard")


def load_json(path: Path):
    # Python's json accepts the NaN/Infinity tokens the evaluator may emit.
    return json.loads(Path(path).read_text())


def metric_defs() -> tuple[float, dict]:
    ref = load_json(WS / "scoring" / "reference.json")["experiments"][EXP]
    return float(ref["weight"]), ref["metrics"]


def reference_values() -> dict:
    return load_json(LIB / "reference_scores_test.json")["experiments"][EXP]["results"]


def is_missing(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def improvement(value: float, ref: float, higher_is_better: bool) -> float:
    return (value - ref) if higher_is_better else (ref - value)


def raw_rank(candidate: dict, reference: dict, weight: float, metrics: dict) -> tuple[float, dict]:
    total = 0.0
    parts = {}
    for name, spec in metrics.items():
        value = candidate.get(name)
        if is_missing(value):
            parts[name] = None
            continue
        contrib = abs(spec["coefficient"]) * improvement(value, reference[name], spec["higher_is_better"])
        parts[name] = contrib
        total += contrib
    return weight * total, parts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    weight, metrics = metric_defs()
    refs = reference_values()
    exit_code_file = run_dir / "hidden_test_exit_code.txt"
    exit_code = int(exit_code_file.read_text().strip()) if exit_code_file.exists() else None
    scores_path = run_dir / "scores_test.json"
    report = {"run": run_dir.name, "hidden_test_exit_code": exit_code, "methods": {}}
    if scores_path.exists():
        results = load_json(scores_path).get("experiments", {}).get(EXP, {}).get("results", {})
        for method, values in sorted(results.items()):
            entry = {"metrics": values}
            for ref_name in REFERENCE_METHODS:
                total, parts = raw_rank(values, refs[ref_name], weight, metrics)
                entry[f"raw_rank_vs_{ref_name}"] = total
                entry[f"parts_vs_{ref_name}"] = parts
            report["methods"][method] = entry
    else:
        report["note"] = "hidden test wrote no scoring/scores_test.json"
    (run_dir / "rank.json").write_text(json.dumps(report, indent=2) + "\n")
    short = {
        "style_interference_reduction": "reduct",
        "content_retention_ratio": "retain",
        "residual_style_subspace_energy_ratio": "resid",
        "nonstyle_content_retention_ratio": "nonsty",
        "content_alignment_cosine": "align",
        "projection_balance_hmean": "hmean",
    }
    print(f"== {run_dir.name} (exit {exit_code})")
    print("  " + "method".ljust(34) + "".join(s.rjust(10) for s in short.values()) + "  dRank(np_lora)  dRank(hard)")
    for method, entry in report["methods"].items():
        vals = "".join(f"{entry['metrics'].get(m, float('nan')):10.4g}" for m in short)
        print(
            "  " + method.ljust(34) + vals
            + f"  {entry['raw_rank_vs_np_lora']:+14.4f}  {entry['raw_rank_vs_np_lora_hard']:+11.4f}"
        )


if __name__ == "__main__":
    main()
