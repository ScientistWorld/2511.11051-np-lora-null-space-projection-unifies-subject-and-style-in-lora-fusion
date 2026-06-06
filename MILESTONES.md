# Reproduction Milestones

**Current: none**

## Progress Log

### [2026-06-06 07:45] - none
- Read the paper and extracted the NP-LoRA method: style V-space subspace extraction, hard projection, and soft projection with `mu = 0.5`.
- Implemented the paper's actual projection computation and wired a deterministic scaled LoRA-matrix benchmark for a first compute-node run.
- No milestone above `none` is claimed yet because the end-to-end job has not completed.

### [2026-06-06 07:55] - none
- Audited `method/`, `baseline/`, and `eval/`; the implementation contains the paper's actual NP-LoRA projection computation.
- Fixed the evaluator to score the actual merged adapter contribution (`merged - style`) rather than trusting a separate projected-content field.
- Resubmitting the CPU test job; no completed `scores.json` is available yet.

## Stop Justification
- Not stopped.
