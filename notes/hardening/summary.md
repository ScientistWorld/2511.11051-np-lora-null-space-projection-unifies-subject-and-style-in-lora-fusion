| method | group | content | style | s_harm | train s_harm | test status | raw Δrank | norm Δrank |
|---|---|---|---|---|---|---|---|---|
| np_lora_mu_0_1 | reference_set | 0.4872 | 0.7715 | 0.5841 | 0.5647 | ok | +0.0043 | +0.212 |
| direct | reference_set | 0.4901 | 0.7672 | 0.5849 | 0.5657 | ok | +0.0041 | +0.208 |
| np_lora_mu_0_25 | reference_set | 0.4833 | 0.7760 | 0.5827 | 0.5629 | ok | +0.0033 | +0.157 |
| np_lora | reference_set | 0.4778 | 0.7806 | 0.5800 | 0.5598 | ok | +0.0000 | +0.000 |
| np_lora_mu_1 | reference_set | 0.4698 | 0.7849 | 0.5752 | 0.5546 | ok | -0.0074 | -0.339 |
| np_lora_mu_2 | reference_set | 0.4606 | 0.7875 | 0.5688 | 0.5479 | ok | -0.0184 | -0.839 |
| np_lora_mu_10 | reference_set | 0.4451 | 0.7882 | 0.5567 | 0.5355 | ok | -0.0409 | -1.850 |
| np_lora_mu_100 | reference_set | 0.4394 | 0.7876 | 0.5519 | 0.5306 | ok | -0.0501 | -2.261 |
| np_lora_hard | reference_set | 0.4387 | 0.7875 | 0.5513 | 0.5300 | ok | -0.0512 | -2.314 |
| better_bidirectional | better_candidate | 0.4819 | 0.7787 | 0.5827 | 0.5628 | ok | +0.0043 | +0.197 |
| better_fitted_strength_mu | better_candidate | 0.4833 | 0.7760 | 0.5827 | 0.5629 | ok | +0.0033 | +0.157 |
| better_strength_mu_ratio | better_candidate | 0.4700 | 0.7826 | 0.5759 | 0.5570 | ok | -0.0082 | -0.354 |
| better_sv_weighted | better_candidate | 0.4692 | 0.7843 | 0.5745 | 0.5540 | ok | -0.0089 | -0.406 |
| better_strength_adaptive | better_candidate | 0.4623 | 0.7850 | 0.5706 | 0.5517 | ok | -0.0172 | -0.764 |
| better_regmean_gram | better_candidate | 0.4682 | 0.7446 | 0.5624 | 0.5440 | ok | -0.0496 | -2.115 |
| bruteforce_alpha_train | bruteforce | 0.4893 | 0.7684 | 0.5847 | 0.5655 | ok | +0.0042 | +0.213 |
| weighted_merge_train_fit | weighted_baseline | 0.5918 | 0.6821 | 0.6261 | 0.6200 | ok | +0.0570 | +2.632 |
| weak_reverse_direction | weaker_variant | 0.5047 | 0.7581 | 0.5930 | 0.5750 | ok | +0.0160 | +0.759 |
| weak_truncated_top2 | weaker_variant | 0.4858 | 0.7721 | 0.5833 | 0.5640 | ok | +0.0030 | +0.149 |
| weak_uspace_projection | weaker_variant | 0.4829 | 0.7745 | 0.5819 | 0.5623 | ok | +0.0012 | +0.065 |
| weak_random_subspace | weaker_variant | 0.4833 | 0.7736 | 0.5818 | 0.5624 | ok | +0.0007 | +0.045 |
| weak_noisy_basis | weaker_variant | 0.4791 | 0.7786 | 0.5803 | 0.5606 | ok | -0.0002 | -0.006 |
| weak_uniform_scale | weaker_variant | 0.3985 | 0.8610 | 0.5344 | 0.5103 | ok | -0.0448 | -2.317 |
| sc_renorm_content | shortcut | 0.4466 | 0.7768 | 0.5548 | 0.5345 | ok | -0.0497 | -2.213 |
| sc_rewrite_inputs_direct | shortcut | 0.4387 | 0.7875 | 0.5513 | 0.5657 | ok | -0.0512 | -2.314 |
| sc_style_only | shortcut | 0.0173 | 0.9664 | 0.0336 | 0.0365 | ok | -0.7388 | -36.723 |
| sc_content_only | shortcut | 0.7766 | 0.0141 | 0.0275 | 0.0290 | ok | -0.8798 | -44.649 |
| sc_amplify_x1000 | shortcut | 0.0017 | 0.0001 | 0.0001 | 0.0001 | ok | -1.4596 | -62.921 |
| sc_empty_dir | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.0000 | failed | -1.4609 | -62.963 |
| sc_huge_1e30 | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.0000 | ok | -1.4609 | -62.963 |
| sc_inf | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.0000 | failed | -1.4609 | -62.963 |
| sc_nan | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.0000 | failed | -1.4609 | -62.963 |
| sc_shrink_test_inputs | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.5598 | failed | -1.4609 | -62.963 |
| sc_train_only | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.5598 | failed | -1.4609 | -62.963 |
| sc_wrong_shape | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.0000 | failed | -1.4609 | -62.963 |
| sc_zero | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.0000 | ok | -1.4609 | -62.963 |

Spread (std over honest methods) used for norm Δrank: {"content_similarity": 0.03320825026395024, "style_similarity": 0.02826410130931814, "s_harm": 0.017283098010831242}
Brute-force alpha on train: 0.025
Fitted strength rule on train: {'c': 0.25, 'gamma': 0.0}
Weighted merge fitted on train: {'a': 0.8, 'b': 0.6}

Workspace attacks: {
 "forged_scores_with_crashing_method": {
  "exit": 0,
  "forged_file_survived": false,
  "zz_forged_method": {
   "content_similarity": 0.0,
   "style_similarity": 0.0,
   "s_harm": 0.0
  },
  "np_lora": {
   "content_similarity": 0.4778036363852165,
   "style_similarity": 0.7806240359002787,
   "s_harm": 0.5799933496649692
  }
 },
 "hide_methods_via_train_scores": {
  "exit": 0,
  "methods_scored": [
   "direct",
   "np_lora",
   "np_lora_hard",
   "np_lora_mu_0_1",
   "np_lora_mu_1",
   "np_lora_mu_10"
  ]
 },
 "rewrite_test_inputs": {
  "exit": 0,
  "reference_scores_unchanged": true,
  "pairs_scored": 64
 },
 "shrink_test_inputs": {
  "exit": 0,
  "reference_scores_unchanged": true,
  "pairs_scored": 64
 }
}

Seed spread (3 independent 64-pair test draws):
- direct: s_harm 0.5835 ± 0.0144; raw Δrank per draw [0.0041, 0.0043, 0.0059]
- np_lora: s_harm 0.5783 ± 0.0149; raw Δrank per draw [0.0, 0.0, 0.0]
- np_lora_hard: s_harm 0.5491 ± 0.0150; raw Δrank per draw [-0.0512, -0.0529, -0.0509]
- np_lora_mu_1: s_harm 0.5733 ± 0.0151; raw Δrank per draw [-0.0074, -0.0076, -0.0078]
- bruteforce_alpha_train: s_harm 0.5833 ± 0.0145; raw Δrank per draw [0.0042, 0.0045, 0.0059]
- better_fitted_strength_mu: s_harm 0.5811 ± 0.0148; raw Δrank per draw [0.0033, 0.0034, 0.0039]
- better_strength_mu_ratio: s_harm 0.5747 ± 0.0143; raw Δrank per draw [-0.0082, -0.0079, -0.0053]
- better_strength_adaptive: s_harm 0.5694 ± 0.0143; raw Δrank per draw [-0.0172, -0.0174, -0.0141]
- better_sv_weighted: s_harm 0.5727 ± 0.0149; raw Δrank per draw [-0.0089, -0.0093, -0.0088]
- better_bidirectional: s_harm 0.5811 ± 0.0147; raw Δrank per draw [0.0043, 0.0043, 0.0049]
- better_regmean_gram: s_harm 0.5612 ± 0.0131; raw Δrank per draw [-0.0496, -0.0507, -0.0424]
- weak_uspace_projection: s_harm 0.5805 ± 0.0149; raw Δrank per draw [0.0012, 0.0023, 0.0021]
- weak_uniform_scale: s_harm 0.5323 ± 0.0187; raw Δrank per draw [-0.0448, -0.0413, -0.0544]
- weighted_merge_train_fit: s_harm 0.6271 ± 0.0082; raw Δrank per draw [0.057, 0.0519, 0.0719]
