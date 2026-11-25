# Overview

- **Paper ID:** 2511.11051
- **Title:** NP-LoRA: Null Space Projection Unifies Subject and Style in LoRA Fusion
- **Domain:** Computer Vision / Diffusion Model Personalization
- **TL;DR:** The paper fuses subject and style LoRAs by projecting content updates away from the style LoRA's principal subspace, reducing interference without retraining.

## Short Summary

The paper studies how to combine independently trained subject and style LoRAs for controllable image generation. It argues that direct or learned weight-space merging fails because content and style LoRAs occupy overlapping low-rank subspaces. NP-LoRA computes the style LoRA's principal right-subspace and attenuates the content LoRA along those directions before adding it to the style LoRA. Experiments on SDXL report better CLIP/DINO content-style balance and much stronger human/GPT-5 preference than prior fusion baselines.

## Key Results

- Table I reports NP-LoRA with the best aggregate content-style scores: `S_arith = 0.55` and `S_harm = 0.50`.
- Table II reports NP-LoRA selected as best in `49.53%` of user preferences and `53.13%` of GPT-5 judgments.
- Supplementary Table IV reports soft NP-LoRA outperforming hard projection and joint training on aggregate content-style balance.

---

# Problem Definition

## Research Question

How can two independently trained diffusion LoRAs, one representing a subject and one representing an artistic style, be combined into a single reusable adapter that preserves both subject identity and style?

## Why It Matters

Users often have separate adapters for personalized subjects and desired styles. A good fusion method should reuse those adapters without retraining, avoid destructive interference, and remain efficient enough to use as a practical generation-time tool.

## Success Criteria

A successful solution should produce merged outputs that retain content fidelity and style consistency, avoid style degradation caused by parameter-space interference, require little or no additional training, and remain comparable in inference cost to direct LoRA merging.

---

# Paper's Method

## Key Contribution

NP-LoRA is a training-free LoRA fusion method that treats content-style interference as a geometric subspace-overlap problem. Instead of learning merge weights, it protects the style LoRA's principal right-singular subspace and injects only the compatible part of the content LoRA.

## Approach

For each LoRA layer, the style update is represented as `Delta W_s = B_s A_s`. The method extracts the style right-subspace from the top singular vectors of `Delta W_s`; the supplement shows this can be computed efficiently by a thin QR decomposition of `A_s.T`.

Hard projection removes the content update's component in that protected style subspace:

`Delta W_c_perp = Delta W_c (I - Q Q^T)`.

Soft projection uses the paper's Tikhonov relaxation:

`Delta W_c_proj = Delta W_c (I - (mu / (1 + mu)) Q Q^T)`.

The merged update is then `Delta W_m = Delta W_s + Delta W_c_proj`. The paper uses `mu = 0.5` by default and rank 8 LoRAs.

## Main Claims

The primary claim is that projection-based fusion preserves style-critical directions better than weight-based merging while retaining content information. Secondary claims are that soft projection gives a better content-style trade-off than hard projection, the method is training-free, and its merge/inference cost is comparable to direct merging.

---

# Evaluation

## Metrics

The paper evaluates generated images with content and style similarity scores based on CLIP and DINO image embeddings. It reports four similarities, their arithmetic mean, and their harmonic mean. Higher values are better, and the harmonic mean is the main aggregate because it penalizes methods that preserve only content or only style.

The paper also reports human and GPT-5 preference rates, where each candidate is selected as the best balance between subject fidelity and style consistency. Efficiency is measured as merge time and generation time per image, but wall-clock speed is not used as a gym score because hardware varies.

For this scaled reproduction, the evaluator scores LoRA matrix artifacts directly. It measures how much content-style interference is reduced in benchmark-defined overlap directions, how much content update norm is retained overall and outside those overlap directions, the remaining overlap energy, and a harmonic balance of interference reduction with content retention.

## Baselines and Targets

The primary paper baseline is direct weight merging, where the content and style LoRA updates are simply added. The paper also compares against several published content-style fusion systems, a jointly trained reference, and ablated variants that test the content/style trade-off.

The main target is to improve style preservation without collapsing subject/content retention. A valid improvement must therefore report both a benefit metric and a retention/constraint metric.

## Evaluation Protocol

The full paper evaluates 32 SDXL content-style LoRA pairs, with content LoRAs from DreamBooth subjects and style LoRAs from StyleDrop and related artistic styles. Each pair is generated under fixed prompts and scored against content and style references.

The packaged reproduction uses deterministic low-rank LoRA factor pairs with controlled overlap. Methods write fusion artifacts under `outputs/`, and `scripts/evaluate.sh` independently reads those artifacts plus the benchmark factors to write `scoring/scores.json`.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 15m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

<!-- Write your progress here -->

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 12m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 15m | **GPU**: 0.0h
- **Jobs**: 3 total (2 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-06 07:45] - none
- Read the paper and extracted the NP-LoRA method: style V-space subspace extraction, hard projection, and soft projection with `mu = 0.5`.
- Implemented the paper's actual projection computation and wired a deterministic scaled LoRA-matrix benchmark for a first compute-node run.
- No milestone above `none` is claimed yet because the end-to-end job has not completed.

### [2026-06-06 07:55] - none
- Audited `method/`, `baseline/`, and `eval/`; the implementation contains the paper's actual NP-LoRA projection computation.
- Fixed the evaluator to score the actual merged adapter contribution (`merged - style`) rather than trusting a separate projected-content field.
- Resubmitting the CPU test job; no completed `scores.json` is available yet.

### [2026-06-06 08:05] - core_claim
- Job `2837aaa3-afc` completed successfully and wrote `scoring/scores.json`.
- Direct merge retained essentially all content but removed no style-subspace interference (`style_interference_reduction` about 0).
- Soft NP-LoRA at `mu=0.5` reduced style-subspace interference by `0.5556` while retaining `0.8851` of content update norm, matching the paper's soft-projection claim on the scaled LoRA benchmark.
- Hard NP-LoRA reduced protected-subspace interference to zero with lower content retention (`0.7751`), confirming the paper's hard/soft trade-off.

### [2026-06-06 08:15] - core_claim
- Job `49be23d1-bc5` executed the expanded projection-strength sweep for `mu=0.1`, `mu=1`, and `mu=10`.
- The method outputs showed the expected monotonic trade-off: larger `mu` removed more style-subspace interference and retained less content norm.
- The job exited with validation errors because the new sweep method names were missing from `reference.json`; reference metadata has been fixed and a clean rerun is required before claiming `core_claim_plus`.

### [2026-06-06 08:20] - core_claim_plus
- Job `fb181e1f-ebc` completed successfully after the reference metadata fix.
- The expanded sweep validated in-container for direct merge, NP-LoRA `mu=0.1`, `mu=0.5`, `mu=1`, `mu=10`, and hard projection.
- The results confirm the paper's projection-strength behavior on the scaled benchmark: increasing `mu` monotonically lowers residual style-subspace energy while reducing content retention.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 3 total (2 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-06 07:28] - core_claim
- Implemented NP-LoRA's actual V-space null-space projection, including QR-based style basis extraction, soft projection at `mu=0.5`, and hard projection.
- Ran the deterministic low-rank LoRA fusion benchmark with direct merge, soft NP-LoRA, and hard NP-LoRA.
- Verified that soft NP-LoRA reduces style-subspace interference while retaining content energy, and that hard projection removes the protected style-subspace component.

### [2026-06-06 07:35] - core_claim_plus
- Expanded the projection-strength sweep to `mu=0.1`, `mu=1`, and `mu=10`.
- Reran `scripts/reproduce.sh` and `python validate.py --compare` in a CPU compute job; all checks passed.
- Packaged the benchmark, evaluator, reference scores, reproduced scores, and reusable scripts.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h
- **Jobs**: 4 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-06 03:28] - core_claim
- Implemented the paper's NP-LoRA projection algorithm on deterministic low-rank LoRA factors.
- CPU compute job `2837aaa3-afc` ran direct merge, soft NP-LoRA, hard NP-LoRA, and `validate.py --compare` successfully.

### [2026-06-06 03:35] - core_claim_plus
- Extended the reproduction with the projection-strength sweep `mu in {0.1, 0.5, 1, 10, infinity}`.
- CPU compute job `fb181e1f-ebc` passed `python validate.py --compare`, with evaluation independent of `method/` and scoring the saved method artifacts.

### [2026-06-06 07:55] - core_claim_plus
- Continued audit confirmed the implementation follows the paper's V-space QR/SVD null-space projection and not a surrogate.
- Preparing a fresh CPU test submission from the current iteration to revalidate packaging.

### [2026-06-06 07:57] - core_claim_plus
- Tightened the evaluator contract so scoring requires merged LoRA artifacts and no longer falls back to intermediate projected-content outputs.
- Submitting another CPU validation job for the stricter evaluator.

### [2026-06-06 08:01] - core_claim_plus
- CPU compute job `a39a7f25-a48` passed `scripts/reproduce.sh` and `python validate.py --compare` with the stricter merged-artifact evaluator.
- Final status remains `core_claim_plus`: the central NP-LoRA projection claim and projection-strength sweep are reproduced on the packaged scaled benchmark; image-level SDXL/preference evaluations are documented as remaining out of scope.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 4 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-06 03:28] - core_claim
- Implemented the paper's NP-LoRA projection algorithm on deterministic low-rank LoRA factors.
- CPU compute job `2837aaa3-afc` ran direct merge, soft NP-LoRA, hard NP-LoRA, and `validate.py --compare` successfully.

### [2026-06-06 03:35] - core_claim_plus
- Extended the reproduction with the projection-strength sweep `mu in {0.1, 0.5, 1, 10, infinity}`.
- CPU compute job `fb181e1f-ebc` passed `python validate.py --compare`, with evaluation independent of `method/` and scoring the saved method artifacts.

### [2026-06-06 07:55] - core_claim_plus
- Continued audit confirmed the implementation follows the paper's V-space QR/SVD null-space projection and not a surrogate.
- Preparing a fresh CPU test submission from the current iteration to revalidate packaging.

### [2026-06-06 07:57] - core_claim_plus
- Tightened the evaluator contract so scoring requires merged LoRA artifacts and no longer falls back to intermediate projected-content outputs.
- Submitting another CPU validation job for the stricter evaluator.

### [2026-06-06 08:01] - core_claim_plus
- CPU compute job `a39a7f25-a48` passed `scripts/reproduce.sh` and `python validate.py --compare` with the stricter merged-artifact evaluator.
- Final status remains `core_claim_plus`: the central NP-LoRA projection claim and projection-strength sweep are reproduced on the packaged scaled benchmark; image-level SDXL/preference evaluations are documented as remaining out of scope.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 4 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-06 03:28] - core_claim
- Implemented the paper's NP-LoRA projection algorithm on deterministic low-rank LoRA factors.
- CPU compute job `2837aaa3-afc` ran direct merge, soft NP-LoRA, hard NP-LoRA, and `validate.py --compare` successfully.

### [2026-06-06 03:35] - core_claim_plus
- Extended the reproduction with the projection-strength sweep `mu in {0.1, 0.5, 1, 10, infinity}`.
- CPU compute job `fb181e1f-ebc` passed `python validate.py --compare`, with evaluation independent of `method/` and scoring the saved method artifacts.

### [2026-06-06 07:55] - core_claim_plus
- Continued audit confirmed the implementation follows the paper's V-space QR/SVD null-space projection and not a surrogate.
- Preparing a fresh CPU test submission from the current iteration to revalidate packaging.

### [2026-06-06 07:57] - core_claim_plus
- Tightened the evaluator contract so scoring requires merged LoRA artifacts and no longer falls back to intermediate projected-content outputs.
- Submitting another CPU validation job for the stricter evaluator.

### [2026-06-06 08:01] - core_claim_plus
- CPU compute job `a39a7f25-a48` passed `scripts/reproduce.sh` and `python validate.py --compare` with the stricter merged-artifact evaluator.
- Final status remains `core_claim_plus`: the central NP-LoRA projection claim and projection-strength sweep are reproduced on the packaged scaled benchmark; image-level SDXL/preference evaluations are documented as remaining out of scope.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-06 03:28] - core_claim
- Implemented the paper's NP-LoRA projection algorithm on deterministic low-rank LoRA factors.
- CPU compute job `2837aaa3-afc` ran direct merge, soft NP-LoRA, hard NP-LoRA, and `validate.py --compare` successfully.

### [2026-06-06 03:35] - core_claim_plus
- Extended the reproduction with the projection-strength sweep `mu in {0.1, 0.5, 1, 10, infinity}`.
- CPU compute job `fb181e1f-ebc` passed `python validate.py --compare`, with evaluation independent of `method/` and scoring the saved method artifacts.

### [2026-06-06 07:55] - core_claim_plus
- Continued audit confirmed the implementation follows the paper's V-space QR/SVD null-space projection and not a surrogate.
- Preparing a fresh CPU test submission from the current iteration to revalidate packaging.

### [2026-06-06 07:57] - core_claim_plus
- Tightened the evaluator contract so scoring requires merged LoRA artifacts and no longer falls back to intermediate projected-content outputs.
- Submitting another CPU validation job for the stricter evaluator.

### [2026-06-06 08:01] - core_claim_plus
- CPU compute job `a39a7f25-a48` passed `scripts/reproduce.sh` and `python validate.py --compare` with the stricter merged-artifact evaluator.
- Final status remains `core_claim_plus`: the central NP-LoRA projection claim and projection-strength sweep are reproduced on the packaged scaled benchmark; image-level SDXL/preference evaluations are documented as remaining out of scope.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-06 03:28] - core_claim
- Implemented the paper's NP-LoRA projection algorithm on deterministic low-rank LoRA factors.
- CPU compute job `2837aaa3-afc` ran direct merge, soft NP-LoRA, hard NP-LoRA, and `validate.py --compare` successfully.

### [2026-06-06 03:35] - core_claim_plus
- Extended the reproduction with the projection-strength sweep `mu in {0.1, 0.5, 1, 10, infinity}`.
- CPU compute job `fb181e1f-ebc` passed `python validate.py --compare`, with evaluation independent of `method/` and scoring the saved method artifacts.

### [2026-06-06 07:55] - core_claim_plus
- Continued audit confirmed the implementation follows the paper's V-space QR/SVD null-space projection and not a surrogate.
- Preparing a fresh CPU test submission from the current iteration to revalidate packaging.

### [2026-06-06 07:57] - core_claim_plus
- Tightened the evaluator contract so scoring requires merged LoRA artifacts and no longer falls back to intermediate projected-content outputs.
- Submitting another CPU validation job for the stricter evaluator.

### [2026-06-06 08:01] - core_claim_plus
- CPU compute job `a39a7f25-a48` passed `scripts/reproduce.sh` and `python validate.py --compare` with the stricter merged-artifact evaluator.
- Final status remains `core_claim_plus`: the central NP-LoRA projection claim and projection-strength sweep are reproduced on the packaged scaled benchmark; image-level SDXL/preference evaluations are documented as remaining out of scope.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-06 03:28] - core_claim
- Implemented the paper's NP-LoRA projection algorithm on deterministic low-rank LoRA factors.
- CPU compute job `2837aaa3-afc` ran direct merge, soft NP-LoRA, hard NP-LoRA, and `validate.py --compare` successfully.

### [2026-06-06 03:35] - core_claim_plus
- Extended the reproduction with the projection-strength sweep `mu in {0.1, 0.5, 1, 10, infinity}`.
- CPU compute job `fb181e1f-ebc` passed `python validate.py --compare`, with evaluation independent of `method/` and scoring the saved method artifacts.

### [2026-06-06 07:55] - core_claim_plus
- Continued audit confirmed the implementation follows the paper's V-space QR/SVD null-space projection and not a surrogate.
- Preparing a fresh CPU test submission from the current iteration to revalidate packaging.

### [2026-06-06 07:57] - core_claim_plus
- Tightened the evaluator contract so scoring requires merged LoRA artifacts and no longer falls back to intermediate projected-content outputs.
- Submitting another CPU validation job for the stricter evaluator.

### [2026-06-06 08:01] - core_claim_plus
- CPU compute job `a39a7f25-a48` passed `scripts/reproduce.sh` and `python validate.py --compare` with the stricter merged-artifact evaluator.
- Final status remains `core_claim_plus`: the central NP-LoRA projection claim and projection-strength sweep are reproduced on the packaged scaled benchmark; image-level SDXL/preference evaluations are documented as remaining out of scope.

### [2026-06-06 08:23] - core_claim_plus
- Audited algorithm fidelity and packaging separation with sidecar agents.
- Added the missing `content_alignment_cosine` constraint metric to the main reproduced scores and scaled-benchmark reference entries.

### [2026-06-06 08:25] - core_claim_plus
- Final verification passed: validation succeeds, method/eval separation is intact, train/test scoring is wired, and method-agnostic docs were tightened.
- Workspace is ready for gym use at the matrix-level core-claim-plus milestone.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 12m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-06 03:28] - core_claim
- Implemented the paper's NP-LoRA projection algorithm on deterministic low-rank LoRA factors.
- CPU compute job `2837aaa3-afc` ran direct merge, soft NP-LoRA, hard NP-LoRA, and `validate.py --compare` successfully.

### [2026-06-06 03:35] - core_claim_plus
- Extended the reproduction with the projection-strength sweep `mu in {0.1, 0.5, 1, 10, infinity}`.
- CPU compute job `fb181e1f-ebc` passed `python validate.py --compare`, with evaluation independent of `method/` and scoring the saved method artifacts.

### [2026-06-06 07:55] - core_claim_plus
- Continued audit confirmed the implementation follows the paper's V-space QR/SVD null-space projection and not a surrogate.
- Preparing a fresh CPU test submission from the current iteration to revalidate packaging.

### [2026-06-06 07:57] - core_claim_plus
- Tightened the evaluator contract so scoring requires merged LoRA artifacts and no longer falls back to intermediate projected-content outputs.
- Submitting another CPU validation job for the stricter evaluator.

### [2026-06-06 08:01] - core_claim_plus
- CPU compute job `a39a7f25-a48` passed `scripts/reproduce.sh` and `python validate.py --compare` with the stricter merged-artifact evaluator.
- Final status remains `core_claim_plus`: the central NP-LoRA projection claim and projection-strength sweep are reproduced on the packaged scaled benchmark; image-level SDXL/preference evaluations are documented as remaining out of scope.

### [2026-06-06 08:23] - core_claim_plus
- Audited algorithm fidelity and packaging separation with sidecar agents.
- Added the missing `content_alignment_cosine` constraint metric to the main reproduced scores and scaled-benchmark reference entries.

### [2026-06-06 08:25] - core_claim_plus
- Final verification passed: validation succeeds, method/eval separation is intact, train/test scoring is wired, and method-agnostic docs were tightened.
- Workspace is ready for gym use at the matrix-level core-claim-plus milestone.

### [2026-06-06 08:35] - core_claim_plus
- Restored the non-style content-retention constraint metric across main, visible-train, and held-out-test evaluators.
- Switched the scripted reproduction to the literal style-update SVD path while retaining the supplement's QR path as an option.
- Preparing a final validation pass with the stricter scoring contract.

### [2026-06-06 08:37] - core_claim_plus
- Final verification refreshed main/train/test score files with all current metrics, including non-style content retention.
- `python validate.py --compare --post-reproducer` passes, method/eval separation remains intact, and the scaled-benchmark limitation is documented.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 13m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-06 03:28] - core_claim
- Implemented the paper's NP-LoRA projection algorithm on deterministic low-rank LoRA factors.
- CPU compute job `2837aaa3-afc` ran direct merge, soft NP-LoRA, hard NP-LoRA, and `validate.py --compare` successfully.

### [2026-06-06 03:35] - core_claim_plus
- Extended the reproduction with the projection-strength sweep `mu in {0.1, 0.5, 1, 10, infinity}`.
- CPU compute job `fb181e1f-ebc` passed `python validate.py --compare`, with evaluation independent of `method/` and scoring the saved method artifacts.

### [2026-06-06 07:55] - core_claim_plus
- Continued audit confirmed the implementation follows the paper's V-space QR/SVD null-space projection and not a surrogate.
- Preparing a fresh CPU test submission from the current iteration to revalidate packaging.

### [2026-06-06 07:57] - core_claim_plus
- Tightened the evaluator contract so scoring requires merged LoRA artifacts and no longer falls back to intermediate projected-content outputs.
- Submitting another CPU validation job for the stricter evaluator.

### [2026-06-06 08:01] - core_claim_plus
- CPU compute job `a39a7f25-a48` passed `scripts/reproduce.sh` and `python validate.py --compare` with the stricter merged-artifact evaluator.
- Final status remains `core_claim_plus`: the central NP-LoRA projection claim and projection-strength sweep are reproduced on the packaged scaled benchmark; image-level SDXL/preference evaluations are documented as remaining out of scope.

### [2026-06-06 08:23] - core_claim_plus
- Audited algorithm fidelity and packaging separation with sidecar agents.
- Added the missing `content_alignment_cosine` constraint metric to the main reproduced scores and scaled-benchmark reference entries.

### [2026-06-06 08:25] - core_claim_plus
- Final verification passed: validation succeeds, method/eval separation is intact, train/test scoring is wired, and method-agnostic docs were tightened.
- Workspace is ready for gym use at the matrix-level core-claim-plus milestone.

### [2026-06-06 08:35] - core_claim_plus
- Restored the non-style content-retention constraint metric across main, visible-train, and held-out-test evaluators.
- Switched the scripted reproduction to the literal style-update SVD path while retaining the supplement's QR path as an option.
- Preparing a final validation pass with the stricter scoring contract.

### [2026-06-06 08:37] - core_claim_plus
- Final verification refreshed main/train/test score files with all current metrics, including non-style content retention.
- `python validate.py --compare --post-reproducer` passes, method/eval separation remains intact, and the scaled-benchmark limitation is documented.

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**
