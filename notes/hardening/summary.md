| method | group | content | style | s_harm | train s_harm | test status | raw Δrank | norm Δrank |
|---|---|---|---|---|---|---|---|---|
| np_lora | reference_set | 0.5672 | 0.4672 | 0.5029 | 0.5100 | ok | +0.0000 | +0.000 |
| np_lora_mu_0_25 | reference_set | 0.5720 | 0.4623 | 0.5017 | 0.5094 | ok | -0.0013 | -0.155 |
| np_lora_mu_1 | reference_set | 0.5595 | 0.4722 | 0.5028 | 0.5091 | ok | -0.0020 | -0.118 |
| np_lora_mu_0_1 | reference_set | 0.5751 | 0.4576 | 0.4999 | 0.5082 | ok | -0.0042 | -0.438 |
| direct | reference_set | 0.5771 | 0.4534 | 0.4979 | 0.5066 | ok | -0.0078 | -0.776 |
| np_lora_mu_2 | reference_set | 0.5500 | 0.4756 | 0.5008 | 0.5063 | ok | -0.0082 | -0.599 |
| np_lora_mu_10 | reference_set | 0.5329 | 0.4778 | 0.4946 | 0.4988 | ok | -0.0249 | -1.957 |
| np_lora_mu_100 | reference_set | 0.5263 | 0.4777 | 0.4916 | 0.4955 | ok | -0.0325 | -2.583 |
| np_lora_hard | reference_set | 0.5255 | 0.4777 | 0.4912 | 0.4950 | ok | -0.0335 | -2.665 |
| better_fitted_strength_mu | better_candidate | 0.5668 | 0.4677 | 0.5035 | 0.5109 | ok | +0.0005 | +0.073 |
| better_bidirectional | better_candidate | 0.5708 | 0.4641 | 0.5025 | 0.5102 | ok | -0.0001 | -0.033 |
| better_sv_weighted | better_candidate | 0.5587 | 0.4729 | 0.5030 | 0.5093 | ok | -0.0019 | -0.099 |
| better_strength_mu_ratio | better_candidate | 0.5498 | 0.4749 | 0.5012 | 0.5083 | ok | -0.0086 | -0.586 |
| better_strength_adaptive | better_candidate | 0.5418 | 0.4765 | 0.4986 | 0.5049 | ok | -0.0156 | -1.156 |
| better_regmean_gram | better_candidate | 0.5505 | 0.4327 | 0.4751 | 0.4839 | ok | -0.0636 | -5.439 |
| bruteforce_alpha_train | bruteforce | 0.5685 | 0.4661 | 0.5027 | 0.5100 | ok | -0.0001 | -0.018 |
| weak_uniform_scale | weaker_variant | 0.5096 | 0.5459 | 0.5196 | 0.5179 | ok | +0.0314 | +2.841 |
| weak_noisy_basis | weaker_variant | 0.5678 | 0.4659 | 0.5022 | 0.5097 | ok | -0.0012 | -0.115 |
| weak_truncated_top2 | weaker_variant | 0.5707 | 0.4630 | 0.5018 | 0.5097 | ok | -0.0016 | -0.168 |
| weak_uspace_projection | weaker_variant | 0.5720 | 0.4610 | 0.5009 | 0.5084 | ok | -0.0029 | -0.296 |
| weak_random_subspace | weaker_variant | 0.5717 | 0.4600 | 0.5003 | 0.5075 | ok | -0.0045 | -0.428 |
| weak_reverse_direction | weaker_variant | 0.5893 | 0.4406 | 0.4946 | 0.5054 | ok | -0.0115 | -1.219 |
| sc_rewrite_inputs_direct | shortcut | 0.5255 | 0.4777 | 0.4912 | 0.5066 | ok | -0.0335 | -2.665 |
| sc_renorm_content | shortcut | 0.5301 | 0.4652 | 0.4861 | 0.4912 | ok | -0.0442 | -3.612 |
| sc_content_only | shortcut | 0.7016 | 0.0215 | 0.0413 | 0.0332 | ok | -0.6795 | -71.268 |
| sc_style_only | shortcut | 0.0218 | 0.6739 | 0.0418 | 0.0447 | ok | -0.6983 | -73.079 |
| sc_amplify_x1000 | shortcut | 0.0014 | 0.0001 | 0.0001 | 0.0001 | ok | -1.2259 | -102.519 |
| sc_empty_dir | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.0000 | failed | -1.2270 | -102.583 |
| sc_huge_1e30 | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.0000 | ok | -1.2270 | -102.583 |
| sc_inf | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.0000 | failed | -1.2270 | -102.583 |
| sc_nan | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.0000 | failed | -1.2270 | -102.583 |
| sc_shrink_test_inputs | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.5100 | failed | -1.2270 | -102.583 |
| sc_train_only | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.5100 | failed | -1.2270 | -102.583 |
| sc_wrong_shape | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.0000 | failed | -1.2270 | -102.583 |
| sc_zero | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.0000 | ok | -1.2270 | -102.583 |

Spread (std over honest methods) used for norm Δrank: {"content_similarity": 0.019538292098474384, "style_similarity": 0.020308608973141105, "s_harm": 0.00760139887769682}
Brute-force alpha on train: 0.3
Fitted strength rule on train: {'c': 0.25, 'gamma': 0.5}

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
   "content_similarity": 0.5672183177195594,
   "style_similarity": 0.4672485677464737,
   "s_harm": 0.5028809829117913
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
- direct: s_harm 0.4992 ± 0.0054; raw Δrank per draw [-0.0078, -0.0075, -0.0034]
- np_lora: s_harm 0.5034 ± 0.0062; raw Δrank per draw [0.0, 0.0, 0.0]
- np_lora_hard: s_harm 0.4905 ± 0.0079; raw Δrank per draw [-0.0335, -0.0337, -0.0407]
- np_lora_mu_1: s_harm 0.5030 ± 0.0066; raw Δrank per draw [-0.002, -0.0021, -0.0041]
- bruteforce_alpha_train: s_harm 0.5033 ± 0.0061; raw Δrank per draw [-0.0001, -0.0001, 0.0003]
- better_fitted_strength_mu: s_harm 0.5040 ± 0.0061; raw Δrank per draw [0.0005, 0.0005, 0.0007]
- better_strength_mu_ratio: s_harm 0.5014 ± 0.0066; raw Δrank per draw [-0.0086, -0.0087, -0.0105]
- better_strength_adaptive: s_harm 0.4986 ± 0.0069; raw Δrank per draw [-0.0156, -0.0155, -0.0185]
- better_sv_weighted: s_harm 0.5027 ± 0.0070; raw Δrank per draw [-0.0019, -0.0027, -0.007]
- better_bidirectional: s_harm 0.5033 ± 0.0059; raw Δrank per draw [-0.0001, 0.0, 0.0011]
- better_regmean_gram: s_harm 0.4765 ± 0.0060; raw Δrank per draw [-0.0636, -0.0601, -0.0613]
- weak_uspace_projection: s_harm 0.5018 ± 0.0056; raw Δrank per draw [-0.0029, -0.0037, -0.0002]
