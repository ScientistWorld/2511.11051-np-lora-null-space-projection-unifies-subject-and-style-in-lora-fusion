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
