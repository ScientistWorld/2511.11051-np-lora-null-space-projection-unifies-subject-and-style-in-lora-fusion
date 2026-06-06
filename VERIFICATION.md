# Verification Report

## Initial Assessment

The workspace claimed `core_claim_plus`. That milestone remains justified: the paper's LoRA-parameter fusion computation is implemented, the packaged matrix-level reproduction includes the direct baseline plus a projection-strength sweep, and the evaluator scores saved method artifacts without importing from `method/`.

## Issues Found

- **Minor**: Method-agnostic documentation used slightly method-specific wording around protected subspaces and projection.
- **Minor**: `scoring/reference.json` needed an explicit note that `projection_fusion_core` uses analytic targets for the packaged scaled benchmark rather than paper-published SDXL image metrics.
- **Minor**: `scores.json`, `scores_train.json`, and `scores_test.json` were stale after the current evaluator/reference added `nonstyle_content_retention_ratio`.
- **Cosmetic**: Local Python bytecode caches and a temporary verification helper were present.

## Fixes Applied

- Reworded `briefing/evaluation.md`, `scoring/EXPERIMENTS.md`, `scoring/TARGETS.md`, and `scoring/DIRECTION.md` to keep from-scratch-facing files focused on the task and scoring trade-offs.
- Added a `notes` field to the scaled `projection_fusion_core` reference entry explaining why those targets differ from paper-published image-level results.
- Refreshed the main, train, and test score files from the existing method artifacts so every scored metric in `reference.json` is present.
- Removed local cache/temporary files and reran `python validate.py --compare --post-reproducer`; all checks passed.

## Final Judgment

The workspace is ready as a research gym for the reproduced matrix-level version of the paper's core claim. Improve-mode agents can build on the included method and outputs, and from-scratch agents can use the problem definition, data generator, constraints, and method-independent evaluator without seeing or importing the reproduced method.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: The gym reproduces the paper's core LoRA-parameter fusion claim on a deterministic matrix benchmark, not the full SDXL image/preference benchmark.
