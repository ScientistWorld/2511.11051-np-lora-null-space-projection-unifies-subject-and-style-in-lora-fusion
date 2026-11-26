# Experiment Overview

## functional_lora_fusion

Tests whether a fusion method can combine an independently trained subject (content) adapter and style adapter into one update so that both survive. On prompts that ask for the subject in the style, the fused update should carry each adapter's intended contribution and not let either adapter react to the other concept's features.

The experiment establishes two things:

- **Content survives.** Content similarity is the constraint side.
- **Style survives.** Style similarity is the benefit side.

The balance of the two (`s_harm`, per-pair harmonic mean) is the primary score, so improving one side at the other's expense does not pay.

The setup:

- **Pairs.** There are 64 held-out pairs, each with six adapted layers.
- **Strengths.** Pairs vary in how strong the content adapter is relative to the style adapter and in how much their inputs overlap.
- **Train split.** A visible train split of 32 pairs from the same distribution has the same measurement.
- **Reference points.** The direct sum of the two updates is the simple baseline. The scores of the gym's reference runs are in `scoring/reference.json`.
