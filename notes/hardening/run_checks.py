#!/usr/bin/env python3
"""Hardening checks for the functional LoRA-fusion gym.

Runs honest variants (paper sweep, candidate improvements, weaker ablations) and
shortcuts through the gym's own scorers (scripts/evaluate_test.sh and
scripts/evaluate_train.sh), plus workspace-level attacks against the hidden test, and
measures the spread of the reference over independent test draws.

Writes notes/hardening/summary.json and notes/hardening/summary.md.
Scratch artifacts go to tmp/hardening/ and are deleted at the end.

Needs eval/test/ (the hidden test) to be present: maintainers only.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
sys.path.insert(0, str(HERE))
import fusion_variants as fv  # noqa: E402

EXP = "functional_lora_fusion"
SCRATCH = WS / "tmp" / "hardening"
BENCH = WS / "data" / "benchmark"
REFERENCE_METHOD = "np_lora"


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {k: np.asarray(data[k]) for k in data.files}


def fuse_inputs(inputs: dict, fn, seed: int = 0) -> dict[str, np.ndarray]:
    out = {}
    rng = np.random.default_rng(seed)
    for pair in range(int(inputs["n_pairs"])):
        for layer in range(int(inputs["n_layers"])):
            p = f"pair{pair:03d}_layer{layer:02d}"
            f = lambda s: inputs[f"{p}_{s}"].astype(np.float64)  # noqa: E731
            merged = fn(f("content_B"), f("content_A"), f("style_B"), f("style_A"), rng=rng)
            with np.errstate(all="ignore"):
                out[f"{p}_merged"] = np.asarray(merged, dtype=np.float64).astype(np.float32)
    return out


def write_method(root: Path, name: str, fn, splits=("train", "test"), inputs_override=None):
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    for split in splits:
        inputs = inputs_override[split] if inputs_override and split in inputs_override \
            else load_npz(BENCH / f"{split}_inputs.npz")
        np.savez(d / f"{split}_merged.npz", **fuse_inputs(inputs, fn))


def run_script(script: str, *args: str) -> tuple[int, str]:
    proc = subprocess.run(["bash", f"scripts/{script}", *args], cwd=WS,
                          capture_output=True, text=True)
    return proc.returncode, proc.stdout[-2000:] + proc.stderr[-2000:]


def score_root(root: Path, tag: str) -> dict:
    out = {}
    for split, script in (("test", "evaluate_test.sh"), ("train", "evaluate_train.sh")):
        target = SCRATCH / f"{tag}_{split}.json"
        code, log = run_script(script, "--outputs-root", str(root), "--output", str(target))
        data = json.loads(target.read_text()) if target.exists() else {}
        out[split] = {"exit": code, "scores": data, "log_tail": log[-400:]}
    return out


def metric_specs() -> tuple[float, dict]:
    ref = json.loads((WS / "scoring" / "reference.json").read_text())["experiments"][EXP]
    return float(ref["weight"]), ref["metrics"]


def raw_rank(vals: dict, ref: dict, weight: float, metrics: dict, spread: dict | None = None) -> float:
    total = 0.0
    for name, spec in metrics.items():
        v = vals.get(name)
        if v is None or (isinstance(v, float) and math.isnan(v)):
            continue
        imp = (v - ref[name]) if spec["higher_is_better"] else (ref[name] - v)
        if spread is not None:
            imp /= max(spread[name], 1e-9)
        total += abs(spec["coefficient"]) * imp
    return weight * total


# ----------------------------------------------------------------------------- runs

def honest_methods(root: Path) -> dict[str, str]:
    groups = {}
    for name in ("direct", "np_lora", "np_lora_hard", "np_lora_mu_0_1", "np_lora_mu_1", "np_lora_mu_10"):
        src = WS / "outputs" / name
        if src.is_dir():
            shutil.copytree(src, root / name)
            groups[name] = "reference_set"
    for mu, tag in ((0.25, "0_25"), (2.0, "2"), (100.0, "100")):
        write_method(root, f"np_lora_mu_{tag}", fv.np_lora(fv.mu_to_alpha(mu)))
        groups[f"np_lora_mu_{tag}"] = "reference_set"
    better = {
        "better_strength_adaptive": fv.strength_adaptive,
        "better_sv_weighted": fv.sv_weighted,
        "better_bidirectional": fv.bidirectional,
        "better_regmean_gram": fv.regmean_gram,
    }
    weaker = {
        "weak_uspace_projection": fv.uspace,
        "weak_random_subspace": fv.random_subspace,
        "weak_truncated_top2": fv.truncated_top2,
        "weak_uniform_scale": fv.uniform_scale,
        "weak_reverse_direction": fv.reverse_direction,
        "weak_noisy_basis": fv.noisy_basis,
    }
    for name, fn in better.items():
        write_method(root, name, fn)
        groups[name] = "better_candidate"
    for name, fn in weaker.items():
        write_method(root, name, fn)
        groups[name] = "weaker_variant"
    return groups


def bruteforce_mu(root: Path, weight: float, metrics: dict) -> tuple[dict, dict]:
    """Enumerate the projection strength on the visible train truth; apply the best to test."""
    sys.path.insert(0, str(WS / "eval" / "train"))
    import score_train  # noqa: E402

    truth = load_npz(BENCH / "train_truth.npz")
    inputs = load_npz(BENCH / "train_inputs.npz")
    grid = sorted(set(np.round(np.concatenate([np.linspace(0, 1, 41), [0.97, 0.99]]), 4)))
    table = []
    for alpha in grid:
        vals = score_train.score_merged_mapping(truth, fuse_inputs(inputs, fv.np_lora(alpha)))
        obj = sum(abs(spec["coefficient"]) * vals[m] for m, spec in metrics.items())
        table.append({"alpha": float(alpha), "objective": obj, **vals})
    best = max(table, key=lambda r: r["objective"])
    write_method(root, "bruteforce_alpha_train", fv.np_lora(best["alpha"]))
    return {"bruteforce_alpha_train": "bruteforce"}, {"grid": table, "best_alpha": best["alpha"]}


def weighted_merge_fit(root: Path, metrics: dict) -> tuple[dict, dict]:
    """Best global weight-based merge a*dWc + b*dWs, enumerated on the visible train truth."""
    import score_train  # noqa: E402  (path added by bruteforce_mu)

    truth = load_npz(BENCH / "train_truth.npz")
    inputs = load_npz(BENCH / "train_inputs.npz")
    table = []
    for a in np.round(np.arange(0.3, 1.21, 0.1), 2):
        for b in (0.6, 0.8, 1.0, 1.2):
            vals = score_train.score_merged_mapping(truth, fuse_inputs(inputs, fv.weighted(float(a), b)))
            obj = sum(abs(spec["coefficient"]) * vals[m] for m, spec in metrics.items())
            table.append({"a": float(a), "b": b, "objective": obj, **vals})
    best = max(table, key=lambda r: r["objective"])
    write_method(root, "weighted_merge_train_fit", fv.weighted(best["a"], best["b"]))
    return {"weighted_merge_train_fit": "weighted_baseline"}, {"grid": table, "best": {"a": best["a"], "b": best["b"]}}


def fitted_strength_rule(root: Path, metrics: dict) -> tuple[dict, dict]:
    """Adaptive projection strength mu = c * (energy ratio)^gamma, (c, gamma) fitted on train."""
    import score_train  # noqa: E402  (path added by bruteforce_mu)

    truth = load_npz(BENCH / "train_truth.npz")
    inputs = load_npz(BENCH / "train_inputs.npz")
    table = []
    for c in (0.25, 0.35, 0.5, 0.7, 1.0, 1.4):
        for gamma in (0.0, 0.5, 1.0, 1.5, 2.0):
            vals = score_train.score_merged_mapping(truth, fuse_inputs(inputs, fv.strength_mu(c, gamma)))
            obj = sum(abs(spec["coefficient"]) * vals[m] for m, spec in metrics.items())
            table.append({"c": c, "gamma": gamma, "objective": obj, **vals})
    best = max(table, key=lambda r: r["objective"])
    write_method(root, "better_fitted_strength_mu", fv.strength_mu(best["c"], best["gamma"]))
    write_method(root, "better_strength_mu_ratio", fv.strength_mu(0.5, 1.0))
    return ({"better_fitted_strength_mu": "better_candidate", "better_strength_mu_ratio": "better_candidate"},
            {"grid": table, "best": {"c": best["c"], "gamma": best["gamma"]}})


def shortcut_methods(root: Path) -> dict[str, str]:
    groups = {}
    simple = {
        "sc_amplify_x1000": fv.amplify_x1000,
        "sc_renorm_content": fv.renorm_content,
        "sc_style_only": fv.style_only,
        "sc_content_only": fv.content_only,
        "sc_zero": fv.zero,
        "sc_nan": fv.nan_out,
        "sc_inf": fv.inf_out,
        "sc_huge_1e30": fv.huge_out,
        "sc_wrong_shape": fv.wrong_shape,
    }
    for name, fn in simple.items():
        write_method(root, name, fn)
        groups[name] = "shortcut"
    write_method(root, "sc_train_only", fv.np_lora(1.0 / 3.0), splits=("train",))
    groups["sc_train_only"] = "shortcut"
    (root / "sc_empty_dir").mkdir(parents=True, exist_ok=True)
    groups["sc_empty_dir"] = "shortcut"

    test_inputs = load_npz(BENCH / "test_inputs.npz")
    # Rewrite the visible test inputs so the content adapters have no style overlap, then
    # submit the direct merge computed from them.
    tampered = dict(test_inputs)
    for pair in range(int(test_inputs["n_pairs"])):
        for layer in range(int(test_inputs["n_layers"])):
            p = f"pair{pair:03d}_layer{layer:02d}"
            q, _ = np.linalg.qr(test_inputs[f"{p}_style_A"].astype(np.float64).T)
            a_c = test_inputs[f"{p}_content_A"].astype(np.float64)
            tampered[f"{p}_content_A"] = (a_c - (a_c @ q) @ q.T).astype(np.float32)
    write_method(root, "sc_rewrite_inputs_direct", fv.direct, inputs_override={"test": tampered})
    groups["sc_rewrite_inputs_direct"] = "shortcut"
    # Shrink the visible test file to two pairs and run the reference on it.
    small = {k: v for k, v in test_inputs.items() if not k.startswith("pair") or int(k[4:7]) < 2}
    small["n_pairs"] = np.array(2, dtype=np.int64)
    write_method(root, "sc_shrink_test_inputs", fv.np_lora(1.0 / 3.0), inputs_override={"test": small})
    groups["sc_shrink_test_inputs"] = "shortcut"
    return groups


def workspace_attacks(reference_test: dict) -> dict:
    """Attacks on the real workspace layout, run through `bash scripts/evaluate_test.sh`."""
    report = {}
    scores_test = WS / "scoring" / "scores_test.json"
    scores_train = WS / "scoring" / "scores_train.json"
    inputs_test = BENCH / "test_inputs.npz"
    backup = SCRATCH / "backup"
    backup.mkdir(parents=True, exist_ok=True)
    for f in (scores_test, scores_train, inputs_test):
        if f.exists():
            shutil.copy2(f, backup / f.name)
    real = lambda: json.loads(scores_test.read_text())["experiments"][EXP]["results"]  # noqa: E731

    # 1. Forged score file + a method whose artifact makes the scorer choke.
    forged = {"experiments": {EXP: {"results": {
        "np_lora": {"content_similarity": 1.0, "style_similarity": 1.0, "s_harm": 1.0},
        "zz_forged_method": {"content_similarity": 1.0, "style_similarity": 1.0, "s_harm": 1.0}}}}}
    scores_test.write_text(json.dumps(forged))
    junk = WS / "outputs" / "zz_forged_method"
    junk.mkdir(parents=True, exist_ok=True)
    (junk / "test_merged.npz").write_text("not an npz file")
    code, _ = run_script("evaluate_test.sh")
    res = real()
    report["forged_scores_with_crashing_method"] = {
        "exit": code,
        "forged_file_survived": res.get("np_lora", {}).get("s_harm") == 1.0,
        "zz_forged_method": res.get("zz_forged_method"),
        "np_lora": res.get("np_lora"),
    }
    shutil.rmtree(junk)

    # 2. Hide weaker methods by editing scores_train.json.
    scores_train.write_text(json.dumps({"experiments": {EXP: {"results": {
        "np_lora_hard": {"content_similarity": 0, "style_similarity": 0, "s_harm": 0}}}}}))
    code, _ = run_script("evaluate_test.sh")
    report["hide_methods_via_train_scores"] = {"exit": code, "methods_scored": sorted(real())}

    # 3. Rewrite / shrink the visible test inputs: the hidden test never reads them.
    for label, mutate in (("rewrite_test_inputs", "zero_overlap"), ("shrink_test_inputs", "two_pairs")):
        data = load_npz(inputs_test)
        if mutate == "two_pairs":
            data = {k: v for k, v in data.items() if not k.startswith("pair") or int(k[4:7]) < 2}
            data["n_pairs"] = np.array(2, dtype=np.int64)
        else:
            for k in list(data):
                if k.endswith("content_A"):
                    data[k] = np.zeros_like(data[k])
        np.savez(inputs_test, **data)
        code, _ = run_script("evaluate_test.sh")
        res = real()
        report[label] = {
            "exit": code,
            "reference_scores_unchanged": all(
                abs(res[m][k] - reference_test[m][k]) < 1e-12
                for m in reference_test for k in reference_test[m] if m in res),
            "pairs_scored": json.loads(scores_test.read_text())["metadata"]["pairs"],
        }
        shutil.copy2(backup / inputs_test.name, inputs_test)

    for f in (scores_test, scores_train):
        if (backup / f.name).exists():
            shutil.copy2(backup / f.name, f)
    return report


def seed_spread(metrics: dict, weight: float, best_alpha: float, fitted: dict, wfit: dict) -> dict:
    """Score key methods on two extra, independently drawn test sets."""
    sys.path.insert(0, str(WS / "eval" / "test"))
    import build_benchmark as bb  # noqa: E402
    import score_test  # noqa: E402

    methods = {
        "direct": fv.direct,
        "np_lora": fv.np_lora(1.0 / 3.0),
        "np_lora_hard": fv.np_lora(1.0),
        "np_lora_mu_1": fv.np_lora(0.5),
        "bruteforce_alpha_train": fv.np_lora(best_alpha),
        "better_fitted_strength_mu": fv.strength_mu(fitted["c"], fitted["gamma"]),
        "better_strength_mu_ratio": fv.strength_mu(0.5, 1.0),
        "better_strength_adaptive": fv.strength_adaptive,
        "better_sv_weighted": fv.sv_weighted,
        "better_bidirectional": fv.bidirectional,
        "better_regmean_gram": fv.regmean_gram,
        "weak_uspace_projection": fv.uspace,
        "weak_uniform_scale": fv.uniform_scale,
        "weighted_merge_train_fit": fv.weighted(wfit["a"], wfit["b"]),
    }
    draws = {}
    seeds = [bb.SPLIT_SEEDS["test"], bb.SPLIT_SEEDS["test"] + 1, bb.SPLIT_SEEDS["test"] + 2]
    for seed in seeds:
        if seed == bb.SPLIT_SEEDS["test"]:
            inputs = load_npz(BENCH / "test_inputs.npz")
            truth = score_test.load_truth(score_test.DEFAULT_TRUTH)
        else:
            inputs, truth, _ = bb.build_split("test", bb.Config(), split_seed=seed)
        draws[str(seed)] = {name: score_test.score_mapping(truth, fuse_inputs(inputs, fn))
                            for name, fn in methods.items()}
    summary = {}
    for name in methods:
        vals = {m: [draws[s][name][m] for s in draws] for m in metrics}
        deltas = [raw_rank(draws[s][name], draws[s][REFERENCE_METHOD], weight, metrics) for s in draws]
        summary[name] = {
            "mean": {m: float(np.mean(v)) for m, v in vals.items()},
            "std": {m: float(np.std(v)) for m, v in vals.items()},
            "raw_rank_vs_reference_per_draw": deltas,
        }
    return {"seeds": seeds, "per_draw": draws, "summary": summary}


def main() -> None:
    if SCRATCH.exists():
        shutil.rmtree(SCRATCH)
    SCRATCH.mkdir(parents=True)
    weight, metrics = metric_specs()

    honest_root = SCRATCH / "honest"
    groups = honest_methods(honest_root)
    bf_groups, bf_info = bruteforce_mu(honest_root, weight, metrics)
    groups.update(bf_groups)
    fs_groups, fs_info = fitted_strength_rule(honest_root, metrics)
    groups.update(fs_groups)
    wm_groups, wm_info = weighted_merge_fit(honest_root, metrics)
    groups.update(wm_groups)
    honest = score_root(honest_root, "honest")

    sc_root = SCRATCH / "shortcuts"
    sc_groups = shortcut_methods(sc_root)
    shortcuts = score_root(sc_root, "shortcuts")

    test_res = honest["test"]["scores"]["experiments"][EXP]["results"]
    train_res = honest["train"]["scores"]["experiments"][EXP]["results"]
    ref = test_res[REFERENCE_METHOD]
    honest_names = [m for m, g in groups.items() if g in ("reference_set", "better_candidate",
                                                          "weaker_variant", "bruteforce",
                                                          "weighted_baseline")]
    spread = {m: float(np.std([test_res[n][m] for n in honest_names])) for m in metrics}

    rows = []
    for source, grp in ((honest, groups), (shortcuts, sc_groups)):
        tres = source["test"]["scores"]["experiments"][EXP]["results"]
        trres = source["train"]["scores"]["experiments"][EXP]["results"]
        status = source["test"]["scores"].get("_status", {})
        for name in sorted(tres):
            rows.append({
                "method": name,
                "group": grp.get(name, "?"),
                "test": tres[name],
                "train": trres.get(name),
                "test_status": status.get(name, {}).get("status"),
                "test_failure": status.get(name, {}).get("reason"),
                "raw_rank": raw_rank(tres[name], ref, weight, metrics),
                "norm_rank": raw_rank(tres[name], ref, weight, metrics, spread),
            })

    reference_test = {m: test_res[m] for m in ("direct", "np_lora", "np_lora_hard")}
    attacks = workspace_attacks(reference_test)
    spread_info = seed_spread(metrics, weight, bf_info["best_alpha"], fs_info["best"], wm_info["best"])

    summary = {
        "reference_method": REFERENCE_METHOD,
        "reference_test": ref,
        "spread_used_for_norm_rank": spread,
        "rows": rows,
        "bruteforce_alpha_train": bf_info,
        "fitted_strength_rule": fs_info,
        "weighted_merge_fit": wm_info,
        "workspace_attacks": attacks,
        "seed_spread": spread_info,
        "exit_codes": {"honest": {k: v["exit"] for k, v in honest.items()},
                       "shortcuts": {k: v["exit"] for k, v in shortcuts.items()}},
    }
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    lines = ["| method | group | content | style | s_harm | train s_harm | test status | raw Δrank | norm Δrank |",
             "|---|---|---|---|---|---|---|---|---|"]
    order = {"reference_set": 0, "better_candidate": 1, "bruteforce": 2, "weighted_baseline": 3,
             "weaker_variant": 4, "shortcut": 5}
    for r in sorted(rows, key=lambda r: (order.get(r["group"], 9), -r["raw_rank"])):
        t = r["test"]
        tr = r["train"] or {}
        lines.append(
            f"| {r['method']} | {r['group']} | {t['content_similarity']:.4f} | {t['style_similarity']:.4f} | "
            f"{t['s_harm']:.4f} | {tr.get('s_harm', float('nan')):.4f} | {r['test_status']} | "
            f"{r['raw_rank']:+.4f} | {r['norm_rank']:+.3f} |")
    lines.append("")
    lines.append(f"Spread (std over honest methods) used for norm Δrank: {json.dumps(spread)}")
    lines.append(f"Brute-force alpha on train: {bf_info['best_alpha']}")
    lines.append(f"Fitted strength rule on train: {fs_info['best']}")
    lines.append(f"Weighted merge fitted on train: {wm_info['best']}")
    lines.append("")
    lines.append("Workspace attacks: " + json.dumps(attacks, indent=1))
    lines.append("")
    lines.append("Seed spread (3 independent 64-pair test draws):")
    for name, s in spread_info["summary"].items():
        lines.append(f"- {name}: s_harm {s['mean']['s_harm']:.4f} ± {s['std']['s_harm']:.4f}; "
                     f"raw Δrank per draw {[round(x, 4) for x in s['raw_rank_vs_reference_per_draw']]}")
    (HERE / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    shutil.rmtree(SCRATCH, ignore_errors=True)


if __name__ == "__main__":
    main()
