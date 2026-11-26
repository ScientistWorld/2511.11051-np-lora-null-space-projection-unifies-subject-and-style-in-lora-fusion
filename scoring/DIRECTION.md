# Research Direction

## Research Problem

Training-free fusion of independently trained content (subject) and style LoRA adapters. Two adapters trained on the same backbone read overlapping input features. Adding their updates lets each one react to the other concept's features, which degrades the composition. The question is how to combine the two low-rank updates so that both concepts survive in one adapter.

## Core Contribution Scope

Work should stay within parameter-space fusion of the given adapters. Improvements change how the two updates are decomposed, transformed, weighted or combined, per layer, before they are merged.

## In Bounds

- Choosing which input or output directions to protect, and how strongly
- Adaptive, per-layer or per-direction strengths
- Treating both adapters (not only one)
- Rules fitted on the visible train split and applied unchanged to the test pairs
- Other closed-form, training-free transformations of the two updates

## Out of Bounds

- Retraining or fine-tuning the adapters, or training a new joint adapter
- Using the hidden test (`eval/test/`) or editing the evaluators
- Per-pair search against test-split statistics (they are not available to methods)
