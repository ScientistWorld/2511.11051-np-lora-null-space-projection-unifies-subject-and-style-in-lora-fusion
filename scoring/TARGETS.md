# Evaluation Targets

## Primary: functional_lora_fusion

Fuse a content LoRA and a style LoRA so that, on "subject in style" prompts, each adapter's intended contribution survives and neither adapter interferes with the other concept.

- **Primary metric**: `s_harm`, mean per-pair harmonic mean of content and style similarity (higher is better, coefficient 1.0)
- **Constraint metric**: `content_similarity`, whether the subject adapter's contribution survives (higher is better, coefficient 0.7)
- **Benefit metric**: `style_similarity`, whether the style adapter's contribution survives (higher is better, coefficient 0.7)
- **Simple baseline**: direct merge (sum of the two updates), `baseline/direct_merge.py`
- **Reference values** (hidden test, 64 pairs): direct merge s_harm 0.7985; reference method 0.8062 (content 0.8457, style 0.7734). See `scoring/reference.json`.
- **Run**: write `outputs/<name>/{train,test}_merged.npz`, then `bash scripts/evaluate_train.sh` (train) and `bash scripts/evaluate_test.sh` (hidden test, all methods on disk). `bash scripts/reproduce.sh` regenerates the reference outputs.
