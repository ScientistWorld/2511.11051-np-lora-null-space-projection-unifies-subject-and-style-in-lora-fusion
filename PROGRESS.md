# Progress

## What Works

- Paper analysis is complete for the core method and reported quantitative tables.
- `method/np_lora.py` implements NP-LoRA's QR/SVD V-space projection and soft/hard merge equations.
- `baseline/direct_merge.py` implements the paper's direct merge baseline.
- `data/generate_lora_benchmark.py` creates deterministic low-rank content/style LoRA factor pairs with controlled subspace overlap.
- `eval/evaluate_lora_fusion.py` independently evaluates saved artifacts without importing from `method/`.
- The evaluator now scores the actual merged LoRA contribution by subtracting the known style update from each submitted merged artifact.
- `scripts/reproduce.sh` runs benchmark generation, direct merge, NP-LoRA soft, NP-LoRA hard, and evaluation.

## Results

Job `2837aaa3-afc` completed successfully on a CPU test node and `python validate.py --compare` passed.

| Method | Style interference reduction | Content retention | Residual style-subspace energy | Balance H-mean |
| --- | ---: | ---: | ---: | ---: |
| Direct | 0.0000 | 1.0000 | 1.0000 | 0.0000 |
| NP-LoRA, `mu=0.5` | 0.5556 | 0.8851 | 0.4444 | 0.6826 |
| NP-LoRA hard | 1.0000 | 0.7751 | 0.0000 | 0.8733 |

## Remaining

- Run the expanded projection-strength sweep for `mu=0.1`, `mu=1`, and `mu=10`.
- If the sweep completes, advance to `core_claim_plus`.
- A larger image-level SDXL/LoRA evaluation remains future work because exact content/style LoRA resources were not specified by the paper.

## Issues

- The paper does not provide a code repository or exact Hugging Face LoRA URLs in the markdown.
- Full SDXL image reproduction would require large model and encoder downloads plus image generation. The current first run focuses on the paper's central LoRA-parameter fusion computation.
- Audit found that the evaluator originally read a separate `projected_content` artifact directly. This was fixed so scoring depends on `merged`.

## Deviations from Paper

- The paper evaluates generated SDXL images from DreamBooth/StyleDrop LoRA pairs using CLIP/DINO and preference metrics. This first reproduction uses a deterministic low-rank LoRA matrix benchmark instead of SDXL image generation because exact LoRA/model resources are not specified and a fast core-claim run is needed first.
- The method itself is not replaced: the code implements the paper's actual NP-LoRA projection equations, including QR-based right-subspace extraction from `A_s.T`, soft projection at `mu = 0.5`, and hard projection ablation.
