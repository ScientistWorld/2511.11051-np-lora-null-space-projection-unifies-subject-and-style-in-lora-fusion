# Research Direction

## Research Problem

This benchmark studies training-free fusion of independently trained content and style LoRA adapters. The central question is how to combine two low-rank updates without allowing one adapter to destructively interfere with the other in the shared parameter space.

## Core Contribution Scope

Work should remain within LoRA parameter-space fusion for content-style composition. Improvements should change how low-rank adapter updates are decomposed, transformed, projected, weighted, or combined before being merged.

## In Bounds

Methods may alter the projection basis, choose adaptive projection strengths, use layer-wise or rank-wise controls, or add other training-free transformations of the two LoRA updates.

## Out of Bounds

- Replacing the task with image generation from a newly trained model rather than fusing provided LoRAs
- Training a generic predictor to imitate scored outputs without performing adapter fusion
- Using additional content/style data to retrain the LoRAs for the matrix-level score
- Changing the evaluator so it no longer measures both interference reduction and content retention
