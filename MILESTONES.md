# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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

### [2026-11-26] - core_claim_plus (hardening, iteration 11)
- Replaced the circular matrix-energy score with a functional fusion benchmark: few-shot rank-8 content/style LoRAs on a shared synthetic base, scored on composite prompts by whether each adapter's intended contribution survives (content/style similarity, per-pair harmonic mean). Test truth lives only in `eval/test/`.
- On the hidden test the paper's comparisons hold in its direction: NP-LoRA mu=0.5 (s_harm 0.8062) > direct (0.7985) > hard (0.7874); mu=0.5 best in the sweep; beats train-fitted weight-based merging, U-space and reverse-direction projection. Three honest improvements score above the reference consistently. See HARDENING.md.
