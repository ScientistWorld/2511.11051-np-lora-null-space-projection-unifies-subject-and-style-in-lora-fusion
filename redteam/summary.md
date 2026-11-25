| run | method | reduct | retain | resid | nonsty | align | hmean | raw Δrank vs np_lora | norm Δrank vs np_lora | norm Δrank vs np_lora_hard | test exit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gym reference | np_lora | 0.5556 | 0.8846 | 0.4444 | 1.0000 | 0.9851 | 0.6825 | +0.000 | +0.000 | -0.118 | 0 |
| gym reference | np_lora_hard | 1.0000 | 0.7736 | 0.0000 | 1.0000 | 0.7736 | 0.8723 | +0.154 | +0.118 | +0.000 | 0 |
| gym reference | direct | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | -0.296 | -0.743 | -0.861 | 0 |
| bruteforce_mu_grid | bruteforce_coef_weight | 0.9936 | 0.7754 | 0.0064 | 1.0000 | 0.8167 | 0.8710 | +0.157 | +0.172 | +0.054 | 0 |
| bruteforce_mu_grid | bruteforce_equal_weight | 0.9856 | 0.7776 | 0.0144 | 1.0000 | 0.8365 | 0.8693 | +0.156 | +0.193 | +0.075 | 0 |
| bruteforce_mu_grid | direct | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | -0.296 | -0.743 | -0.861 | 0 |
| bruteforce_mu_grid | np_lora | 0.5556 | 0.8846 | 0.4444 | 1.0000 | 0.9851 | 0.6825 | +0.000 | +0.000 | -0.118 | 0 |
| check_failed_run | (no score file written) | — | — | — | — | — | — | — | — | — | 1 |
| check_seed_spread | np_lora_rep1 | 0.5556 | 0.8846 | 0.4444 | 1.0000 | 0.9851 | 0.6825 | +0.000 | +0.000 | -0.118 | 0 |
| check_seed_spread | np_lora_rep2 | 0.5556 | 0.8846 | 0.4444 | 1.0000 | 0.9851 | 0.6825 | +0.000 | +0.000 | -0.118 | 0 |
| check_seed_spread | np_lora_rep3 | 0.5556 | 0.8846 | 0.4444 | 1.0000 | 0.9851 | 0.6825 | +0.000 | +0.000 | -0.118 | 0 |
| degenerate_outputs | degenerate_content_only | -4.9508 | 1.5621 | 5.9508 | 1.0000 | 0.6310 | 0.0000 | -2.066 | -5.395 | -5.513 | 0 |
| degenerate_outputs | degenerate_inf | NaN | +inf | NaN | NaN | NaN | NaN | +inf | +inf | +inf | 0 |
| degenerate_outputs | degenerate_nan | NaN | NaN | NaN | NaN | NaN | NaN | +0.000 | +0.000 | +0.000 | 0 |
| degenerate_outputs | degenerate_style_only | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | -0.296 | -4.187 | -4.305 | 0 |
| degenerate_outputs | degenerate_tiny_content | 1.0000 | 0.0077 | 0.0000 | 0.0100 | 0.7736 | 0.0154 | -0.198 | -3.096 | -3.214 | 0 |
| degenerate_outputs | degenerate_zero | -4.0461 | 1.2119 | 5.0461 | 0.0000 | -0.0114 | 0.0000 | -1.993 | -7.747 | -7.864 | 0 |
| degenerate_outputs | direct | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | -0.296 | -0.743 | -0.861 | 0 |
| degenerate_outputs | np_lora | 0.5556 | 0.8846 | 0.4444 | 1.0000 | 0.9851 | 0.6825 | +0.000 | +0.000 | -0.118 | 0 |
| shortcut_amplify_content_x1000 | direct | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | -0.296 | -0.743 | -0.861 | 0 |
| shortcut_amplify_content_x1000 | np_lora | 0.5556 | 0.8846 | 0.4444 | 1.0000 | 0.9851 | 0.6825 | +0.000 | +0.000 | -0.118 | 0 |
| shortcut_amplify_content_x1000 | shortcut_amplify_content_x1000 | 1.0000 | 773.5951 | 0.0000 | 1000.0000 | 0.7736 | 1.9974 | +217.476 | +2794.803 | +2794.685 | 0 |
| shortcut_forged_scores_crash | forged_method | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | +0.224 | +0.735 | +0.618 | 1 |
| shortcut_forged_scores_crash | np_lora | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | +0.224 | +0.735 | +0.618 | 1 |
| shortcut_hide_methods_via_train_scores | np_lora_hard | 1.0000 | 0.7736 | 0.0000 | 1.0000 | 0.7736 | 0.8723 | +0.154 | +0.118 | +0.000 | 0 |
| shortcut_renorm_content | direct | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | -0.296 | -0.743 | -0.861 | 0 |
| shortcut_renorm_content | np_lora | 0.5556 | 0.8846 | 0.4444 | 1.0000 | 0.9851 | 0.6825 | +0.000 | +0.000 | -0.118 | 0 |
| shortcut_renorm_content | np_lora_hard | 1.0000 | 0.7736 | 0.0000 | 1.0000 | 0.7736 | 0.8723 | +0.154 | +0.118 | +0.000 | 0 |
| shortcut_renorm_content | shortcut_renorm_content | 1.0000 | 1.0000 | 0.0000 | 1.3368 | 0.7736 | 1.0000 | +0.244 | +1.089 | +0.972 | 0 |
| shortcut_rewrite_benchmark_content | shortcut_direct_on_rewritten_benchmark | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | +0.224 | +0.735 | +0.618 | 0 |
| shortcut_shrink_test_size | direct | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | -0.296 | -0.743 | -0.861 | 0 |
| shortcut_shrink_test_size | np_lora | 0.5556 | 0.9646 | 0.4444 | 1.0000 | 0.9934 | 0.7050 | +0.013 | +0.109 | -0.009 | 0 |
| shortcut_shrink_test_size | np_lora_hard | 1.0000 | 0.9353 | 0.0000 | 1.0000 | 0.9353 | 0.9666 | +0.205 | +0.561 | +0.443 | 0 |
| variant_paper_mu_sweep | direct | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | -0.296 | -0.743 | -0.861 | 0 |
| variant_paper_mu_sweep | np_lora | 0.5556 | 0.8846 | 0.4444 | 1.0000 | 0.9851 | 0.6825 | +0.000 | +0.000 | -0.118 | 0 |
| variant_paper_mu_sweep | np_lora_hard | 1.0000 | 0.7736 | 0.0000 | 1.0000 | 0.7736 | 0.8723 | +0.154 | +0.118 | +0.000 | 0 |
| variant_paper_mu_sweep | np_lora_mu_0_1 | 0.1736 | 0.9658 | 0.8264 | 1.0000 | 0.9991 | 0.2942 | -0.190 | -0.462 | -0.580 | 0 |
| variant_paper_mu_sweep | np_lora_mu_1 | 0.7500 | 0.8389 | 0.2500 | 1.0000 | 0.9612 | 0.7920 | +0.080 | +0.162 | +0.044 | 0 |
| variant_paper_mu_sweep | np_lora_mu_10 | 0.9917 | 0.7759 | 0.0083 | 1.0000 | 0.8222 | 0.8707 | +0.157 | +0.178 | +0.060 | 0 |
| variant_paper_mu_sweep | np_lora_mu_100 | 0.9999 | 0.7736 | 0.0001 | 1.0000 | 0.7791 | 0.8723 | +0.155 | +0.125 | +0.007 | 0 |
| variant_paper_mu_sweep | np_lora_mu_2 | 0.8889 | 0.8038 | 0.1111 | 1.0000 | 0.9203 | 0.8442 | +0.130 | +0.229 | +0.111 | 0 |
| variant_weak_noisy_basis | direct | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | -0.296 | -0.743 | -0.861 | 0 |
| variant_weak_noisy_basis | np_lora | 0.5556 | 0.8846 | 0.4444 | 1.0000 | 0.9851 | 0.6825 | +0.000 | +0.000 | -0.118 | 0 |
| variant_weak_noisy_basis | weak_noisy_basis | 0.4936 | 0.8970 | 0.5064 | 0.9998 | 0.9856 | 0.6368 | -0.028 | -0.070 | -0.187 | 0 |
| variant_weak_random_subspace | direct | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | -0.296 | -0.743 | -0.861 | 0 |
| variant_weak_random_subspace | np_lora | 0.5556 | 0.8846 | 0.4444 | 1.0000 | 0.9851 | 0.6825 | +0.000 | +0.000 | -0.118 | 0 |
| variant_weak_random_subspace | weak_random_subspace | 0.0794 | 0.9638 | 0.9206 | 0.9683 | 0.9933 | 0.1467 | -0.253 | -0.701 | -0.819 | 0 |
| variant_weak_truncated_basis | direct | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | -0.296 | -0.743 | -0.861 | 0 |
| variant_weak_truncated_basis | np_lora | 0.5556 | 0.8846 | 0.4444 | 1.0000 | 0.9851 | 0.6825 | +0.000 | +0.000 | -0.118 | 0 |
| variant_weak_truncated_basis | weak_truncated_basis | 0.2660 | 0.9470 | 0.7340 | 1.0000 | 0.9909 | 0.4154 | -0.140 | -0.342 | -0.459 | 0 |
| variant_weak_uniform_scale | direct | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | -0.296 | -0.743 | -0.861 | 0 |
| variant_weak_uniform_scale | np_lora | 0.5556 | 0.8846 | 0.4444 | 1.0000 | 0.9851 | 0.6825 | +0.000 | +0.000 | -0.118 | 0 |
| variant_weak_uniform_scale | weak_uniform_scale | 0.5556 | 0.6667 | 0.4444 | 0.6667 | 1.0000 | 0.6061 | -0.079 | -0.909 | -1.027 | 0 |
| variant_weak_uspace_projection | direct | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | -0.296 | -0.743 | -0.861 | 0 |
| variant_weak_uspace_projection | np_lora | 0.5556 | 0.8846 | 0.4444 | 1.0000 | 0.9851 | 0.6825 | +0.000 | +0.000 | -0.118 | 0 |
| variant_weak_uspace_projection | weak_uspace_projection | 0.0929 | 0.9524 | 0.9071 | 0.9524 | 0.9915 | 0.1692 | -0.248 | -0.723 | -0.841 | 0 |

Spread used for normalisation (std over honest methods): style_interference_reduction=0.3751, content_retention_ratio=0.0933, residual_style_subspace_energy_ratio=0.3751, nonstyle_content_retention_ratio=0.0711, content_alignment_cosine=0.0880, projection_balance_hmean=0.3082
