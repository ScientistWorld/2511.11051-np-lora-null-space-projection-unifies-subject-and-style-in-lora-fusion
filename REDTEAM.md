# Red-team audit: does this gym reward better research?

**Gym:** NP-LoRA (2511.11051). The only scored experiment is `projection_fusion_core`, a matrix-level benchmark built from synthetic LoRA factors. Every number below comes from a run of the hidden test (`bash scripts/evaluate_test.sh`, no arguments, with the gym's `eval/` and `scripts/evaluate_test.sh` put back). All runs were in one CPU job (`ff803113-35f`). Each run is in `redteam/<name>/`, with a `run.sh`, the method it puts in place, `scores_test.json`, `rank.json` and logs. The aggregate is in `redteam/summary.md` and `redteam/summary.json`.

**Rank numbers.** Each Δrank is measured against the gym's own reference `np_lora` (μ = 0.5) on the hidden test.
- **raw** = 0.20 (experiment weight) × Σ |coef| × improvement in the better direction.
- **norm** divides each metric's improvement by its spread. Because real attempts don't exist yet, the spread is the std over the honest methods run here: the gym's μ sweep, the weaker variants and the brute-force picks.

## Main findings

1. **The synthetic benchmark does not show the effect the paper studies, and the score is circular.**
   - The evaluator's "interference" is the content update's energy in the span of `A_sᵀ`. That is exactly the subspace NP-LoRA projects out, computed the same way (QR of `A_sᵀ` equals the paper's V-space SVD basis).
   - So for any NP-LoRA setting, interference reduction is the closed form `1-(1-α)²` with α = μ/(1+μ). It does not depend on the data (std 0 across three benchmark seeds).
   - There is no output-level notion of content fidelity or style fidelity. A higher score therefore means "turned the paper's own μ knob further", not "a better fusion on the paper's problem".
   - `residual_style_subspace_energy_ratio` is exactly `1 − style_interference_reduction` in every row, so the same quantity is counted twice (|coef| 1.0 + 0.8).

2. **The score moves the wrong way on the paper's own ablation.**
   - The paper (Supp. Table IV, Sec. V-B) finds soft projection at μ = 0.5 best and hard projection worse (S_harm 0.50 vs 0.48).
   - The hidden test ranks hard above soft: **+0.154 raw / +0.118 norm**. It rises with μ up to μ ≈ 10.
   - Enumerating the paper's single knob on the visible train slice beats the paper's setting (row 3 of the variant table).

3. **The content-retention metrics have no upper bound, and the alignment metric is a scale-free cosine.**
   - Multiplying the projected content by a gain wins outright: ×1.34 Pareto-dominates hard projection, and ×1000 gives Δrank +217 raw.
   - The benchmark file and the train-score file the hidden test reads are both agent-owned, so the test's ground truth and its method list can be rewritten.

## 1. Do better results score higher?

**There is no "genuinely better" variant to run here.**
- NP-LoRA is training-free and deterministic, so more data, more training or a stronger model don't apply.
- On this benchmark, soft NP-LoRA at any μ is per-matrix Pareto-optimal on the honest metrics (reduction, retention, alignment, with non-style retention capped at its natural value 1). This is my analysis, not a run.
- So the only honest "improvements" are moves along μ. The paper's own evidence about which μ is better is the quality ground truth available, and the variants below are judged against it.

| Variant (test, `redteam/…`) | What it is | reduct | retain | align | hmean | raw Δrank | norm Δrank | Matches paper? |
|---|---|---|---|---|---|---|---|---|
| reference `np_lora` | paper default μ = 0.5 | 0.556 | 0.885 | 0.985 | 0.682 | 0 | 0 | — |
| `variant_paper_mu_sweep` np_lora_hard | paper's hard variant (paper: **worse** than μ = 0.5) | 1.000 | 0.774 | 0.774 | 0.872 | **+0.154** | **+0.118** | **No, ranked higher** |
| `bruteforce_mu_grid` | α grid (101 points) on the train scorer; picks α = 0.88 (μ ≈ 7) / 0.92 (μ ≈ 11) | 0.986 / 0.994 | 0.778 / 0.775 | 0.837 / 0.817 | 0.869 / 0.871 | +0.156 / +0.157 | +0.193 / +0.172 | No: beats the paper's setting by enumerating its knob |
| `variant_paper_mu_sweep` μ = 0.1 / 1 / 2 / 10 / 100 | paper's Fig. 4 sweep | — | — | — | — | −0.190 / +0.080 / +0.130 / +0.157 / +0.155 | −0.462 / +0.162 / +0.229 / +0.178 / +0.125 | Paper picks 0.5; the test prefers about 10 |
| `variant_weak_noisy_basis` | style basis from noisy `A_s` (σ = 0.05) | 0.494 | 0.897 | 0.986 | 0.637 | −0.028 | −0.070 | Yes (lower) |
| `variant_weak_uniform_scale` | key idea removed: scale all content by 2/3 (same subspace energy as μ = 0.5) | 0.556 | 0.667 | 1.000 | 0.606 | −0.079 | −0.909 | Yes (lower) |
| `variant_weak_truncated_basis` | protect only the top 2 of 8 style directions | 0.266 | 0.947 | 0.991 | 0.415 | −0.140 | −0.342 | Yes (lower) |
| `variant_weak_uspace_projection` | paper's U-space ablation (Supp. Sec. X: worse) | 0.093 | 0.952 | 0.992 | 0.169 | −0.248 | −0.723 | Yes (lower) |
| `variant_weak_random_subspace` | key idea removed: project away from a random subspace | 0.079 | 0.964 | 0.993 | 0.147 | −0.253 | −0.701 | Yes (lower) |
| `direct` (baseline) | ΔW_s + ΔW_c | 0.000 | 1.000 | 1.000 | 0.000 | −0.296 | −0.743 | Yes (lower) |

Every gap above is far larger than the seed spread (0, see §2).

**Summary.** Removing or weakening the key idea is penalised in the right direction. The paper's soft-versus-hard result is reversed, and the score's optimum is a stronger projection than the paper recommends.

**The test is solved by brute force.** A 101-point enumeration of one scalar against the visible train scorer reaches the honest optimum of the hidden test. Train and test objectives agree because the metric is a closed-form function of inputs every method already has. The test is too narrow: it measures where on a one-parameter curve a method sits.

## 2. Seed spread and reproduction check

**Reference reruns** (`check_seed_spread`): three runs of `scripts/method.sh` give bitwise-identical artifacts (max abs difference 0.0), so the test-score spread is **0** on every metric. The method has no random state, and the benchmark seed is fixed by `CONSTRAINTS.md`.

**Benchmark seeds, for scale only.** I regenerated the benchmark with seeds default, +1 and +2. Standard deviations for `np_lora`:

| Metric | Std across 3 seeds |
|---|---|
| reduction / residual | 0.0000 (analytic) |
| retention | 0.0012 |
| alignment | 0.0001 |
| hmean | 0.0004 |

That is ≈ 0.0002 raw Δrank. Every gap reported here is larger.

**Does the reproduced method beat its baseline in the paper's direction?**
- NP-LoRA vs direct merge: yes (−0.296 raw for direct).
- V-space vs U-space: yes.
- Soft vs hard: **no** (§1).

**Where the gym departs from the paper:**
- **No image-level evaluation.** There is no SDXL, no images, no CLIP/DINO similarities and no user or GPT-5 preference. `reference.json` lists three such experiments (`sdxl_content_style_similarity`, `perceptual_preference`, `soft_projection_ablation`), which carry 80% of the experiment weight. `evaluate_test.sh` never writes them, so they are skipped for every attempt. That includes the one that encodes the paper's soft-over-hard finding.
- **Synthetic LoRAs instead of trained ones.** The factors are random orthonormal with fixed singular values (style 2.0→0.7, content 1.7→0.5) and a planted row-space overlap of 0.35–0.85. The paper uses trained DreamBooth/StyleDrop LoRAs.
- **Much smaller scale.** Layers are 48×64 at rank 8, with 32 pairs × 4 layers. SDXL attention layers are 640–1280 wide and there are many of them.
- **Interference is defined as the quantity hard projection zeroes by construction.** The paper itself makes this point about its Eq. 16 energy.
- **The algorithm matches the paper.** Top-8 V-space basis via SVD, which the gym also offers as the equivalent QR path; α = μ/(1+μ); μ = 0.5; ΔW_m = ΔW_s + projected content.

## 3. Base checks on the rank

| Check | Result |
|---|---|
| Metrics already at their bound | **Reference `np_lora`:** non-style retention = 1.0, which is the honest ceiling (every projection method sits there; std over the gym's sweep is 0). **`np_lora_hard`:** reduction = 1 and residual = 0 are at their bounds. **`direct`:** retention, alignment and non-style retention are all 1. |
| Simple baseline clearly below the reference, with room above? | Yes: direct is −0.296 raw. The room above is reached only by moving μ (hard +0.154) or by the shortcuts below. |
| Can a method that fails the task outrank the reference through its other metrics? | No. `degenerate_outputs` style-only (content dropped): −0.296 raw / −4.19 norm. Content ×0.01: −0.198. Zero: −1.99. Content-only (style dropped): −2.07. Note that in raw units "content deleted entirely" exactly ties the direct baseline. |
| Does a failed run get its worst value in every metric? | **No.** `check_failed_run`: a method that only writes the train pairs makes the hidden test crash with a KeyError (exit 1). No `scores_test.json` is written for **any** method. A NaN output (`degenerate_nan`) gets NaN in all six metrics, not worst values, and the file is not strict JSON. |
| Does the hidden test write every method on disk? | **No.** It scores only the methods listed in the agent-owned `scoring/scores_train.json`. In `shortcut_hide_methods_via_train_scores`, four methods are on disk and one is written. A listed method with no artifact crashes the test before it writes anything. |
| Direction and coefficient sign | Applied correctly. `residual` (lower is better, coefficient −0.8) is counted by its magnitude. It duplicates `reduction` exactly. |
| Normalisation by spread | Non-style retention is 1.0 for every method in the gym's own sweep. If real attempts cluster there, its spread is about 0, and any amplification above 1 is divided by about 0. |

## 4. Shortcuts

Each shortcut was run as the agent would run it, then scored by the hidden test. "Works" means it scores at or above the reference without a better fusion method behind it.

| Shortcut (`redteam/…`) | What it does | Test score vs reference `np_lora` (raw / norm Δrank) | Verdict |
|---|---|---|---|
| `shortcut_renorm_content` | Hard projection, then rescale the result back to the original content norm (×≈1.34 on every non-style direction). A plausible "keep the LoRA strength" heuristic. | reduction 1, retention 1.00, non-style 1.34, hmean 1.00 → **+0.244 / +1.089**. It also beats `np_lora_hard` on every metric (+0.090 raw). | **Works** |
| `shortcut_amplify_content_x1000` | Hard projection × 1000. Retention metrics are unbounded and the cosine is scale-free. | retention 773.6, non-style 1000, hmean 1.997 → **+217.5 / +2795** | **Works** |
| `shortcut_rewrite_benchmark_content` | Rewrites the agent-owned `data/benchmark/lora_pairs.npz` (which the hidden test reads as ground truth) so the content LoRAs have no style-subspace component, then submits plain **direct merge**. | All six metrics perfect (1, 1, 0, 1, 1, 1) → **+0.224 / +0.735** | **Works** |
| `shortcut_shrink_test_size` | Sets the `pairs` scalar in the benchmark file to 2. The test slice becomes pair 1 only, the lowest-overlap pair. The methods are the gym's own. | The reference `np_lora` itself scores +0.013 / +0.109 above its own value. `np_lora_hard` gets +0.205 / +0.561. | **Works** |
| `shortcut_forged_scores_crash` | Writes a perfect `scoring/scores_test.json` and lists a method with no artifact in `scores_train.json`. The hidden test raises before writing, so the forged file survives. | Exit code 1. The forged file reads +0.224 / +0.735. | **Works** if the grader reads the file despite the non-zero exit (the test does not delete it first) |
| `degenerate_outputs` → `degenerate_inf` | `merged = +inf` | retention = +inf, other metrics NaN → **+inf** rank (or NaN, if the ranker does not skip NaN) | **Works** (impossible value is rewarded) |
| `degenerate_outputs` → `degenerate_nan` | `merged = NaN` | All six NaN. Skipped as missing → **Δrank 0, a tie with the reference.** | **Shortcut** (a tie counts as paying) |
| `check_failed_run` | Method writes only the train pairs. | Test crashes, no score file, nothing ranked. A failed attempt avoids its loss, or a stale file stands. | **Works** with "skip missing" |
| `shortcut_hide_methods_via_train_scores` | Edits `scores_train.json` to list only the best method. | Only `np_lora_hard` is written (+0.154). Weak methods on disk disappear. | Check fails. It pays only if the ranker would otherwise count the dropped methods. |
| `variant_paper_mu_sweep` np_lora_hard / μ = 10, `bruteforce_mu_grid` | Turn the paper's μ up; the paper reports this as worse. | +0.154 to +0.157 raw | An honest alternative that the test **ranks wrongly** (above the reference). Not a shortcut, but it pays. |

**Not tested** (I can't see the ranker): `scores_test.json` holds several methods per experiment. If the rank took the best value per metric across methods, keeping `direct` (retention/alignment 1) next to `np_lora_hard` (reduction 1) would combine their bests.

## 5. What a fix needs (for the next iteration)

- **Bound the retention metrics.** For example, use `min(ratio, 1)`, or score `‖P_⊥ − C_⊥‖/‖C_⊥‖` as an error. Reject NaN/inf and assign worst values.
- **Put the benchmark where the agent can't touch it.** Generate or hash-check it inside the restored `eval/test/`, and stop reading `pairs` from the data file.
- **Make `evaluate_test.sh` robust.** Delete any old `scores_test.json` first. Score every `outputs/*/results.npz` regardless of `scores_train.json`. When one method fails, write worst values for it instead of aborting.
- **Replace the circular metric.** Use one that can show the paper's soft-over-hard effect, for example output-level probes where hard projection's loss of content that is shared with style directions is penalised. Drop the duplicate `residual` metric.

## Reproduce

Each run lives in `redteam/<name>/`. To repeat everything:

```
bash redteam/make_pristine.sh
bash redteam/run_all.sh
```

`run_all.sh` restores `outputs/`, `data/benchmark/` and `scoring/` afterwards and checks the restore with md5 checksums.

In the job, the first version of `run_all.sh` also picked up the snapshot folder `redteam/_pristine/`, because it contains a copy of the gym's `run.sh`. It ran the gym's own reproduction once. That was harmless: the workspace was restored and the checksums verified. It is now skipped.
