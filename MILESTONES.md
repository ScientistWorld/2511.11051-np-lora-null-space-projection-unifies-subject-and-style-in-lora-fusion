# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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

## Stop Justification
- Stopped at `core_claim_plus`: the actual NP-LoRA projection algorithm is implemented, validated end-to-end, and tested across multiple projection strengths on a non-trivial scaled LoRA benchmark. Full SDXL image-level reproduction remains beyond this packaged run because exact paper LoRA resources were not provided and preference evaluation would require subjective or paid-model judging.
