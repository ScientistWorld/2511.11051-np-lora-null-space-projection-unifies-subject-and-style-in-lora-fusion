# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-06 07:28] - core_claim
- Implemented NP-LoRA's actual V-space null-space projection, including QR-based style basis extraction, soft projection at `mu=0.5`, and hard projection.
- Ran the deterministic low-rank LoRA fusion benchmark with direct merge, soft NP-LoRA, and hard NP-LoRA.
- Verified that soft NP-LoRA reduces style-subspace interference while retaining content energy, and that hard projection removes the protected style-subspace component.

### [2026-06-06 07:35] - core_claim_plus
- Expanded the projection-strength sweep to `mu=0.1`, `mu=1`, and `mu=10`.
- Reran `scripts/reproduce.sh` and `python validate.py --compare` in a CPU compute job; all checks passed.
- Packaged the benchmark, evaluator, reference scores, reproduced scores, and reusable scripts.

## Stop Justification
- Completed at milestone `core_claim_plus`.
- Further image-level SDXL reproduction would require exact public LoRA/model resources and a heavier generation/scoring stack not specified by the paper markdown.
