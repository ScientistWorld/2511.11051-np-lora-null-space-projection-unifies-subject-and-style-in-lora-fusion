# Evaluation

## Metrics

The paper evaluates generated images with content and style similarity scores based on CLIP and DINO image embeddings. It reports four similarities, their arithmetic mean, and their harmonic mean. Higher values are better, and the harmonic mean is the main aggregate because it penalizes methods that preserve only content or only style.

The paper also reports human and GPT-5 preference rates, where each candidate is selected as the best balance between subject fidelity and style consistency. Efficiency is measured as merge time and generation time per image, but wall-clock speed is not used as a gym score because hardware varies.

For this scaled reproduction, the evaluator scores LoRA matrix artifacts directly. It measures how much content-style interference is reduced in benchmark-defined overlap directions, how much content update norm is retained overall and outside those overlap directions, the remaining overlap energy, and a harmonic balance of interference reduction with content retention.

## Baselines and Targets

The primary paper baseline is direct weight merging, where the content and style LoRA updates are simply added. The paper also compares against several published content-style fusion systems, a jointly trained reference, and ablated variants that test the content/style trade-off.

The main target is to improve style preservation without collapsing subject/content retention. A valid improvement must therefore report both a benefit metric and a retention/constraint metric.

## Evaluation Protocol

The full paper evaluates 32 SDXL content-style LoRA pairs, with content LoRAs from DreamBooth subjects and style LoRAs from StyleDrop and related artistic styles. Each pair is generated under fixed prompts and scored against content and style references.

The packaged reproduction uses deterministic low-rank LoRA factor pairs with controlled overlap. Methods write fusion artifacts under `outputs/`, and `scripts/evaluate.sh` independently reads those artifacts plus the benchmark factors to write `scoring/scores.json`.
