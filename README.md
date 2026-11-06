# NP-LoRA: Null Space Projection Unifies Subject and Style in LoRA Fusion

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2511.11051"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2511.11051-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2511.11051](https://arxiv.org/abs/2511.11051) |
|:---|:---|
| **Domain** | Computer Vision / Diffusion Model Personalization |
| **TL;DR** | The paper fuses subject and style LoRAs by projecting content updates away from the style LoRA's principal subspace, reducing interference without retraining. |

## Summary

The paper studies how to combine independently trained subject and style LoRAs for controllable image generation. It argues that direct or learned weight-space merging fails because content and style LoRAs occupy overlapping low-rank subspaces. NP-LoRA computes the style LoRA's principal right-subspace and attenuates the content LoRA along those directions before adding it to the style LoRA. Experiments on SDXL report better CLIP/DINO content-style balance and much stronger human/GPT-5 preference than prior fusion baselines.

## Problem

How can two independently trained diffusion LoRAs, one representing a subject and one representing an artistic style, be combined into a single reusable adapter that preserves both subject identity and style?

## The paper's method

NP-LoRA is a training-free LoRA fusion method that treats content-style interference as a geometric subspace-overlap problem. Instead of learning merge weights, it protects the style LoRA's principal right-singular subspace and injects only the compatible part of the content LoRA.

## Key results of the paper

- Table I reports NP-LoRA with the best aggregate content-style scores: `S_arith = 0.55` and `S_harm = 0.50`.
- Table II reports NP-LoRA selected as best in `49.53%` of user preferences and `53.13%` of GPT-5 judgments.
- Supplementary Table IV reports soft NP-LoRA outperforming hard projection and joint training on aggregate content-style balance.

## Run it

```bash
pip install sciworld
sw research 2511.11051 --mode innovate --agent claude-code
sw evaluate 2511.11051
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

