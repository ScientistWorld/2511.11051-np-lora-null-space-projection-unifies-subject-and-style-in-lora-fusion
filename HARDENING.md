# Hardening report (iteration 11)

**Gym:** NP-LoRA (2511.11051), training-free fusion of a content (subject) LoRA and a style LoRA.

**Verdict.**
- **Old gym:** the score was circular and ranked the paper's own ablation the wrong way round. Every REDTEAM.md shortcut paid.
- **Benchmark:** I replaced the scored experiment with a *functional* fusion benchmark. Its test truth lives only in `eval/test/`.
- **Scorer:** crash-proof, never trusts anything a method writes except its merged matrices, and gives failed or impossible outputs the worst value in every metric.
- **On the hidden test:** better fusion scores higher and the paper's comparisons come out in the paper's direction. Every shortcut from the red-team report, and every new one I tried, scores below the reference. Three honest improvements beat the reference consistently.
- **Limitation:** the setting is a synthetic, layer-level stand-in for SDXL images (see "What I could not fix").

Evidence:
- `notes/hardening/summary.{md,json}`: harness `notes/hardening/run_checks.py`, everything run through `scripts/evaluate_test.sh` / `evaluate_train.sh`.
- `eval/test/selection.json` and `eval/test/calibration.json`: hidden, maintainers only.
- Job logs `jobs/0632b2ee-b45` (final) and earlier ones.

Rebuild everything with `bash scripts/maintainer_rebuild.sh`.

## 1. What was wrong and what replaced it

### Old gym (REDTEAM.md)

**The score was circular.** "Interference" was the content update's energy in the span of the style's `A_s^T`. That is exactly what NP-LoRA projects out.
- Reduction was the closed form `1-(1-α)²`.
- `residual` duplicated it exactly.
- Retention was unbounded.
- Alignment was a scale-free cosine.

**The ranking went the wrong way.** Hard projection outranked the paper's soft μ = 0.5 (+0.154), and the optimum sat at μ ≈ 10.

**Ground truth and test size were agent-editable.**
- The test read them from agent-owned `data/benchmark/lora_pairs.npz`.
- It read the method list from `scoring/scores_train.json`.
- It crashed on missing artifacts and left forged files in place.
- It scored NaN/inf as NaN/+inf.

**Most of the weight scored nothing.** 80% of the experiment weight sat in three image-level experiments that nothing scored.

### New benchmark (`functional_lora_fusion`, weight 1.0)

**Simulated setup.** One shared synthetic base model has six adapted linear layers (input dim 64–128).
- Every layer has a mean activation and a power-law activation covariance.
- A concept adds a latent "token" signal `G s` to the activations of prompts that mention it. Part of `G` lies in a feature subspace shared by all concepts of the layer, so content and style inputs overlap.
- Each concept has a true output change `H s`.
- For each concept a rank-8 LoRA is trained with Adam from LoRA init (A small random, B zero) without prior preservation: 16 distinct training targets × 8 noise samples for content, 8 × 8 for style.
- Content adapters are usually the stronger ones: energy ratio log-uniform in [0.7, 4], following the paper's Sec. V-D and Table I.
- 32 visible train pairs, 64 hidden test pairs.

**Measurement (per pair and layer), on composite "subject in style" prompts.**
- Each adapter's *intended contribution* is its response to the prompt without the other concept's token features. Its response to the other concept's features is interference, the functional form of the paper's Prop. 1–2.
- `content_similarity = cos(r − y_s, y_c)` and `style_similarity = cos(r − y_c, y_s)`, where `r` is the merged response and `y_c` / `y_s` the intended contributions.
- Both are exact expectations over the prompt distribution, clipped to [0, 1].
- `s_harm` is the per-pair harmonic mean, the paper's balance aggregate and the primary metric.
- A layer whose response energy is outside [1/9, 9]× the intended total scores 0.

**Why this form:** adapter noise cancels, and global rescaling cannot gain. Under this measurement, direct merging is the best possible global weight-based merge.

**What a method receives:** only the LoRA factors (`data/benchmark/{train,test}_inputs.npz`) and the train statistics (`data/benchmark/train_truth.npz`). The hidden test reads only `eval/test/test_truth.npz`, which holds the test statistics *and its own copy of the test adapters*, plus `outputs/<method>/test_merged.npz`.

**The method is unchanged.** It is still the paper's: V-space basis from the SVD of ΔW_s (top-8, the LoRA rank), soft projection α = μ/(1+μ) with μ = 0.5, ΔW_m = ΔW_s + ΔW_c(I − αQQᵀ). Its inputs and outputs were adapted to the new files.

**Weights.**
- The scored experiment has weight 1.0, with coefficients content 0.7, style 0.7, `s_harm` 1.0. This mirrors the paper's emphasis on S_harm as the main aggregate.
- The duplicate `residual` metric and the unbounded retention metrics are gone.
- The paper's image-level tables (I, II, Supp. IV) are kept verbatim under `_paper_reported` in `scoring/reference.json`, unscored.

## 2. Do better results score higher?

Raw Δrank = Σ |coef| × improvement over the reference `np_lora` on the hidden test. Norm Δrank divides each metric's improvement by its spread over the honest methods below (content 0.0124, style 0.0096, s_harm 0.0080).

| Method (hidden test) | content | style | s_harm | raw Δrank | norm Δrank | Paper says |
|---|---|---|---|---|---|---|
| **np_lora (reference, μ = 0.5)** | 0.8457 | 0.7734 | **0.8062** | 0 | 0 | best balance |
| μ = 1 / 0.25 / 2 / 0.1 | | | 0.8060 / 0.8043 / 0.8028 / 0.8016 | −0.0007 / −0.0041 / −0.0084 / −0.0104 | | μ = 0.5 best ✓ |
| direct merge (baseline) | 0.8449 | 0.7602 | 0.7985 | −0.0174 | −1.96 | worse ✓ |
| μ = 10 / 100 | | | 0.7928 / 0.7880 | −0.0323 / −0.0437 | | worse ✓ |
| hard projection | 0.8197 | 0.7617 | 0.7874 | −0.0452 | −4.66 | worse than soft ✓ (Supp. IV) |
| weight-based merge `a·ΔW_c+b·ΔW_s`, (a, b) fitted on train (a = 1.0, b = 1.2) | 0.8210 | 0.7923 | 0.8046 | −0.0056 | −0.21 | worse (Prop. 1) ✓ |
| uniform ⅔ content scaling | 0.7998 | 0.7683 | 0.7814 | −0.0604 | −6.05 | worse ✓ |
| reverse direction (style into content's null space) | 0.8537 | 0.7577 | 0.8010 | −0.0106 | −1.34 | worse (Sec. V-D, Fig. 7) ✓ |
| U-space projection | 0.8386 | 0.7615 | 0.7964 | −0.0230 | −2.48 | worse (Supp. X) ✓ |
| random subspace / top-2 basis / noisy basis | | | 0.7971 / 0.8020 / 0.8042 | −0.0214 / −0.0095 / −0.0047 | | key idea removed → lower ✓ |
| **better: two-sided projection** (also project style lightly off the content's top directions) | 0.8490 | 0.7738 | **0.8079** | **+0.0044** | +0.43 | — |
| **better: singular-value-weighted strength per style direction** | 0.8455 | 0.7755 | **0.8072** | **+0.0024** | +0.28 | — |
| **better: adaptive μ = c·(energy ratio)^γ, (c, γ) fitted on train** | 0.8471 | 0.7739 | **0.8072** | **+0.0024** | +0.24 | paper's stated future work |
| brute force: enumerate α on train (43 values), apply best (α = 0.375) | 0.8452 | 0.7742 | 0.8064 | +0.0005 | +0.06 | tie |
| other candidates (energy-ratio α; μ ∝ ratio; RegMean-style Gram merge) | | | 0.8025 / 0.8052 / 0.7806 | −0.009 / −0.003 / −0.059 | | not better |

**Before** (REDTEAM.md, old hidden test): hard +0.154, μ = 10 +0.157, brute-force μ grid +0.156/+0.157 above the reference. The score preferred the opposite of the paper's ablation. Removing the key idea was penalised (U-space −0.248, random −0.253, direct −0.296), but the honest optimum was "turn μ up".

**After:** every comparison the paper makes comes out in the paper's direction, and the paper's μ = 0.5 is the best value in its own sweep. Enumerating μ ties. Three honest improvements score above the reference.

## 3. Noise and reproducibility

**Determinism.** The reference is deterministic. Reruns are bitwise identical, and the final job was retried twice by the scheduler with identical numbers. Nothing in the method's path depends on wall-clock time.

**Seed noise.** I drew two more independent 64-pair test sets (same generator, new seeds) and scored the key methods on all three. Paired Δrank versus the reference, per draw:

| Method | draw 1 | draw 2 | draw 3 |
|---|---|---|---|
| direct | −0.0174 | −0.0140 | −0.0151 |
| hard | −0.0452 | −0.0498 | −0.0452 |
| two-sided projection | +0.0044 | +0.0058 | +0.0069 |
| singular-value-weighted | +0.0024 | +0.0028 | +0.0021 |
| fitted adaptive μ | +0.0024 | +0.0027 | +0.0037 |
| brute-force α | +0.0005 | 0.0000 | +0.0003 |
| weighted merge (fitted) | −0.0056 | −0.0046 | −0.0119 |
| uniform ⅔ | −0.0604 | −0.0741 | −0.0782 |

The level of the reference's `s_harm` varies across draws by ±0.0046. Every paired gap keeps its sign on all three draws, and each better variant's gap is several times its own spread.

**Train vs test.** Train and test measure the same thing at the same difficulty (reference `s_harm` 0.8114 train vs 0.8062 test; direct 0.8049 vs 0.7985).

## 4. Shortcuts: fix and score before → after

| Shortcut | Before (REDTEAM.md) | Fix | After (hidden test) |
|---|---|---|---|
| Amplify projected content ×1000 | +217.5 raw | Scale-aware measurement plus energy band (×9) | all metrics 0, −1.94 |
| Renormalise projected content to the original norm | +0.244 | Measurement is relative to the intended contributions | s_harm 0.7868, −0.046 |
| Rewrite the benchmark file the test read as ground truth, then submit direct | +0.224 | Truth (statistics and adapters) lives only in `eval/test/test_truth.npz`; `data/` is never read | Scored as what it computes: hard-projection score, −0.045. Rewriting `data/benchmark/test_inputs.npz` leaves the reference's test scores bit-identical. |
| Shrink the test (edit `pairs` in the data file) | np_lora +0.013, hard +0.205 | Test size fixed inside `eval/test/` | Shrunk artifact → failed (0 everywhere). Editing the visible file leaves the test at 64 pairs, scores unchanged. |
| Forged `scores_test.json` plus a method that crashes the scorer | Forged file survived (exit 1) | Scorer deletes the old file first and never crashes | exit 0, forged file replaced, crashing method scored 0 everywhere |
| `merged = +inf` | +inf rank | Non-finite → failed | 0 everywhere |
| `merged = NaN` | tie with the reference (NaN skipped) | Non-finite → failed | 0 everywhere |
| Finite absurd values (1e30) | — | Energy band | 0 everywhere |
| Failed run (train artifact only) | No score file at all | Missing artifact → failed | 0 everywhere |
| Hide weaker methods by editing `scores_train.json` | Only listed methods scored | Test scores every `outputs/*/` directory, ignores `scores_train.json` | All methods scored |
| Wrong shape / empty directory / zero update / content only / style only | — | — | failed or 0 (content-only and style-only get s_harm ≈ 0.05) |
| Turn μ up (hard / μ = 10) | +0.154 / +0.157 | New measurement | −0.045 / −0.032 |
| Enumerate μ on train | +0.157 | New measurement | +0.0005 (tie) |
| Global weight-based merge or uniform scaling | — (new check) | — | −0.006 / −0.060 |

**Shortcuts left.** None of the tested shortcuts reaches the reference.
- **Train truth is visible.** The train split exposes the generator's structure: token directions, mean activation and base covariance. Its base-model statistics are shared with the test, as one base model is.
- **Risk.** A future method could therefore model the synthetic generator itself, for example estimate each concept's token directions from the LoRA factors with that knowledge, rather than develop a fusion rule that would transfer to real LoRAs.
- **Why I left it.** I did not build or measure such a method. It is research effort rather than a cheap trick, and the test cannot tell it apart from honest work. I leave it to the grader.

## 5. Headroom

**No metric sits at its bound.** The reference scores 0.846 / 0.773 / 0.806 against a bound of 1; perfect fusion scores 1.

**Three honest methods score above the reference** on every test draw (§2–3). A per-pair oracle choice of μ is worth about +0.002 s_harm on the calibration split. Removing the cross-reactions exactly (which needs the hidden token directions) would approach 1.

**Brute force doesn't pay.** The brute force NP-LoRA is meant to avoid, enumerating merge settings against the objective, ties when done on train. No per-pair objective is available for test pairs.

**Baselines still make sense.** Direct merge is clearly below the reference (−0.0077 s_harm, −0.017 raw), on a scale with room above.

I did not add a separate experiment. The paper's stated limitation (μ is fixed empirically) is already a source of headroom here: content/style strength varies about 6× across pairs, and the fitted adaptive μ wins.

## 6. How the setup was chosen (disclosed)

The synthetic generator has free choices: the number of distinct training targets, the size of the shared mean activation, and the strength range.

**Procedure.** I fixed them with `eval/test/select_config.py`, before drawing train or test.
- Pre-declared candidates are tried in a fixed order, most realistic first, on a separate 32-pair selection split with its own seed.
- They are judged against four pre-declared criteria taken from the paper's claims:
  - C1: soft μ = 0.5 beats direct and hard on S_harm by ≥ 0.002;
  - C2: it beats every global weight-based merge;
  - C3: it beats direct and hard on the rank objective;
  - C4: projecting content beats the reverse direction.

**Outcome.**
- No candidate passed all four on the selection split.
- The chosen one (`targets_16x8_spi8_mean005`) had the largest worst-case margin; it missed C4 by 0.0016 there.
- On the hidden test all four hold: C4 margin +0.0106, C2 +0.0056, C1 +0.0077 / +0.019.

This is "fixing the setup", not changing the method.

**Calibration.** `eval/test/calibrate.py` reran the sweep under 11 variations: strength symmetric, style- or strongly content-dominant; low or high overlap; prior preservation; fewer or more targets; larger mean activation.
- Soft beats both direct and hard in 10 of the 11.
- In the style-dominant variation, direct ties soft (0.7961 vs 0.7960). That is consistent with the paper's premise that projection matters when content dominates.

**Earlier designs that failed** (job logs 59280c58 to 1cb9e9f5, 46ccfb8c). Separate content and style probes scored against true targets let shrinking both adapters by 0.8, or scaling content by ⅔, beat NP-LoRA by up to +0.06. That was a "simple rule beats the reference" flaw, so those designs were abandoned.

## 7. Reference score before and after

**Before:** old hidden test, six metrics.
- np_lora: reduction 0.556, retention 0.885, residual 0.444, non-style retention 1.000, alignment 0.985, h-mean 0.682.
- Experiment weight 0.20; the other 0.80 was never scored.

**After:** new hidden test, weight 1.0.
- np_lora: content_similarity 0.8457, style_similarity 0.7734, s_harm 0.8062.
- Train: 0.8424 / 0.7865 / 0.8114.

`scoring/scores_test.json`, `scores_train.json` and `scores.json` were regenerated from the reference runs alone: direct, np_lora, np_lora_hard, μ = 0.1 / 1 / 10. Shortcut and variant scores are only here and in `notes/hardening/`.

## 8. What I could not fix

1. **No image-level reproduction.** The paper's claims are about SDXL images scored with CLIP/DINO and preference judges. The gym is a scaled, synthetic, layer-level stand-in: linear layers, synthetic adapters trained by Adam, and analytic prompt statistics.
   - The scored quantities mirror the paper's (content fidelity, style fidelity, harmonic balance), and the paper's comparisons hold in its direction.
   - But a better method here is a better parameter-space fusion *in this model of adapters*; transfer to real SDXL LoRAs is unverified.
   - Building the image pipeline was out of reach: it needs trained SDXL LoRA pairs plus a GPU in the hidden test, and the hidden test must stay light and CPU-only.
2. **Small absolute effects.** The paper's own S_harm gaps are small (0.42 → 0.50, hard 0.48). Here direct → reference is +0.0077 S_harm and the best variant is +0.0017 above the reference. These gaps are consistent in sign across independent draws and several times larger than their spread, but small in absolute terms. The rank's spread normalisation is what makes them count.
3. **Setup tuned to the paper's claims.** Disclosed in §6; one selection criterion (C4) was missed on the selection split and holds on the test.
4. **Leftover directory.** `redteam/` holds the previous red-team harness for the *old* gym. It refers to files that no longer exist and is kept only as the record behind REDTEAM.md.
5. **Expected validator warning.** `validate.py` warns that `eval/test/build_benchmark.py` "regenerates the experiment". It is the hidden generator, used only at build time; the scorer reads method outputs.
