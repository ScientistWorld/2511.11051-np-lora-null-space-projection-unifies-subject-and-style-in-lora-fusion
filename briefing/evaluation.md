# Evaluation

## Metrics

The paper evaluates generated images with content and style similarity scores based on CLIP and DINO image embeddings. It reports four similarities, their arithmetic mean, and their harmonic mean. Higher values are better, and the harmonic mean is the main aggregate because it penalizes methods that preserve only content or only style. The paper also reports human and GPT-5 preference rates. Efficiency (merge time, generation time) is reported but is not a gym score, because wall-clock time depends on hardware.

This gym measures the same two quantities, content fidelity and style fidelity, and the same balance aggregate. It measures them at the level of the adapted layers, not on images:

- `content_similarity`: on prompts that ask for the subject in the style, does the fused update still carry what the subject (content) adapter alone would contribute? A response that the subject adapter would not give (interference) and a lost or weakened subject contribution both lower it.
- `style_similarity`: the mirror image for the style adapter's contribution.
- `s_harm`: per pair, the harmonic mean of the two, averaged over pairs. This is the primary metric.

Both similarities are expected cosines over the prompt distribution, clipped to [0, 1]. They are measured relative to the other adapter's intended contribution, so rescaling the whole update cannot raise them. A layer whose response energy is off by more than a factor of 9 from the intended one scores 0.

## Baselines and Targets

The primary paper baseline is direct weight merging: the content and style LoRA updates are simply added. The gym also scores weight-based merges and several fusion variants. The paper compares against published fusion systems (B-LoRA, ZipLoRA, K-LoRA, LoRA.rar) and a jointly trained LoRA on SDXL. Their numbers are recorded in `scoring/reference.json` under `_paper_reported` and are not on this benchmark's scale.

A better method must raise the balance (`s_harm`) without giving up one side. Both the benefit (style) and the constraint (content) are scored.

## Evaluation Protocol

The paper evaluates 32 SDXL content-style LoRA pairs. Content LoRAs come from DreamBooth subjects, style LoRAs from StyleDrop and other artistic styles, each generated under fixed prompts.

The gym uses a scaled, synthetic stand-in:

- **Pairs and layers.** Each pair has a content LoRA and a style LoRA. Both are rank 8 on six layers of one shared synthetic base model, and were trained independently from a few samples.
- **Splits.** Pairs are split into 32 visible train pairs and 64 hidden test pairs.
- **What you get.** The LoRA factors of both splits are in `data/benchmark/{train,test}_inputs.npz`. The train split's prompt statistics are in `data/benchmark/train_truth.npz`.
- **Output.** A method writes one merged update matrix per pair and layer to `outputs/<method>/{train,test}_merged.npz`.
- **Scoring.** `scripts/evaluate_train.sh` (or `scripts/evaluate.sh`) scores the train split. The hidden test (`scripts/evaluate_test.sh`) scores the test split against statistics that only it holds.
- **Failures.** A missing, malformed or non-finite artifact scores 0 in every metric.
