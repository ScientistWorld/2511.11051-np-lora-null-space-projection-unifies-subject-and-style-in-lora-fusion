# Evaluation Targets

## Primary: projection_fusion_core

Tests whether a fused content-style LoRA suppresses content interference inside the protected style subspace while still retaining a usable content update.

- **Primary metric**: `style_interference_reduction` (higher is better)
- **Constraint metric**: `content_retention_ratio` (higher is better)
- **Additional metric**: `residual_style_subspace_energy_ratio` (lower is better)
- **Constraint metric**: `nonstyle_content_retention_ratio` (higher is better)
- **Additional metric**: `content_alignment_cosine` (higher is better)
- **Balance metric**: `projection_balance_hmean` (higher is better)
- **Run**: `bash scripts/reproduce.sh`, or `bash scripts/evaluate.sh` after producing artifacts in `outputs/`
