| method | group | content | style | s_harm | train s_harm | test status | raw Δrank | norm Δrank |
|---|---|---|---|---|---|---|---|---|
| np_lora | reference_set | 0.5854 | 0.5146 | 0.5392 | 0.5448 | ok | +0.0000 | +0.000 |
| np_lora_mu_0_25 | reference_set | 0.5913 | 0.5094 | 0.5386 | 0.5446 | ok | -0.0001 | -0.089 |
| np_lora_mu_0_1 | reference_set | 0.5953 | 0.5047 | 0.5375 | 0.5438 | ok | -0.0017 | -0.300 |
| np_lora_mu_1 | reference_set | 0.5768 | 0.5200 | 0.5385 | 0.5438 | ok | -0.0030 | -0.162 |
| direct | reference_set | 0.5982 | 0.5004 | 0.5361 | 0.5427 | ok | -0.0040 | -0.565 |
| np_lora_mu_2 | reference_set | 0.5666 | 0.5242 | 0.5362 | 0.5414 | ok | -0.0095 | -0.643 |
| np_lora_mu_10 | reference_set | 0.5491 | 0.5279 | 0.5298 | 0.5353 | ok | -0.0255 | -1.929 |
| np_lora_mu_100 | reference_set | 0.5425 | 0.5285 | 0.5270 | 0.5325 | ok | -0.0325 | -2.515 |
| np_lora_hard | reference_set | 0.5417 | 0.5286 | 0.5266 | 0.5322 | ok | -0.0335 | -2.592 |
| better_bidirectional | better_candidate | 0.5927 | 0.5101 | 0.5399 | 0.5469 | ok | +0.0026 | +0.155 |
| better_sv_weighted | better_candidate | 0.5801 | 0.5199 | 0.5398 | 0.5446 | ok | +0.0006 | +0.123 |
| better_fitted_strength_mu | better_candidate | 0.5853 | 0.5139 | 0.5397 | 0.5460 | ok | -0.0000 | +0.052 |
| better_strength_mu_ratio | better_candidate | 0.5785 | 0.5180 | 0.5392 | 0.5456 | ok | -0.0024 | -0.069 |
| better_strength_adaptive | better_candidate | 0.5707 | 0.5217 | 0.5378 | 0.5441 | ok | -0.0067 | -0.375 |
| better_regmean_gram | better_candidate | 0.6032 | 0.4561 | 0.5111 | 0.5278 | ok | -0.0566 | -5.567 |
| bruteforce_alpha_train | bruteforce | 0.5881 | 0.5124 | 0.5390 | 0.5448 | ok | +0.0002 | -0.016 |
| weighted_merge_train_fit | weighted_baseline | 0.6083 | 0.5101 | 0.5481 | 0.5567 | ok | +0.0218 | +1.791 |
| weak_truncated_top2 | weaker_variant | 0.5907 | 0.5113 | 0.5395 | 0.5454 | ok | +0.0016 | +0.076 |
| weak_noisy_basis | weaker_variant | 0.5869 | 0.5125 | 0.5385 | 0.5442 | ok | -0.0012 | -0.134 |
| weak_reverse_direction | weaker_variant | 0.6230 | 0.4803 | 0.5341 | 0.5455 | ok | -0.0028 | -0.843 |
| weak_uspace_projection | weaker_variant | 0.5909 | 0.5069 | 0.5370 | 0.5424 | ok | -0.0038 | -0.426 |
| weak_random_subspace | weaker_variant | 0.5917 | 0.5049 | 0.5361 | 0.5424 | ok | -0.0055 | -0.601 |
| weak_uniform_scale | weaker_variant | 0.5087 | 0.5746 | 0.5326 | 0.5298 | ok | -0.0183 | -1.082 |
| sc_rewrite_inputs_direct | shortcut | 0.5417 | 0.5286 | 0.5266 | 0.5427 | ok | -0.0335 | -2.592 |
| sc_renorm_content | shortcut | 0.5517 | 0.5184 | 0.5259 | 0.5328 | ok | -0.0342 | -2.753 |
| sc_content_only | shortcut | 0.7719 | 0.0219 | 0.0423 | 0.0394 | ok | -0.7112 | -83.533 |
| sc_style_only | shortcut | 0.0209 | 0.6645 | 0.0402 | 0.0453 | ok | -0.7893 | -83.170 |
| sc_amplify_x1000 | shortcut | 0.0017 | 0.0001 | 0.0002 | 0.0002 | ok | -1.3078 | -112.408 |
| sc_empty_dir | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.0000 | failed | -1.3092 | -112.482 |
| sc_huge_1e30 | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.0000 | ok | -1.3092 | -112.482 |
| sc_inf | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.0000 | failed | -1.3092 | -112.482 |
| sc_nan | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.0000 | failed | -1.3092 | -112.482 |
| sc_shrink_test_inputs | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.5448 | failed | -1.3092 | -112.482 |
| sc_train_only | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.5448 | failed | -1.3092 | -112.482 |
| sc_wrong_shape | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.0000 | failed | -1.3092 | -112.482 |
| sc_zero | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.0000 | ok | -1.3092 | -112.482 |

Spread (std over honest methods) used for norm Δrank: {"content_similarity": 0.024473803095522238, "style_similarity": 0.02030676659204118, "s_harm": 0.006912483729710083}
Brute-force alpha on train: 0.275
Fitted strength rule on train: {'c': 0.25, 'gamma': 1.0}
Weighted merge fitted on train: {'a': 0.8, 'b': 0.8}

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
   "content_similarity": 0.5854470490002751,
   "style_similarity": 0.5146118250965115,
   "s_harm": 0.5391598154171992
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
- direct: s_harm 0.5337 ± 0.0072; raw Δrank per draw [-0.004, -0.0044, -0.0014]
- np_lora: s_harm 0.5362 ± 0.0080; raw Δrank per draw [0.0, 0.0, 0.0]
- np_lora_hard: s_harm 0.5237 ± 0.0091; raw Δrank per draw [-0.0335, -0.0307, -0.0337]
- np_lora_mu_1: s_harm 0.5354 ± 0.0084; raw Δrank per draw [-0.003, -0.0025, -0.0037]
- bruteforce_alpha_train: s_harm 0.5362 ± 0.0079; raw Δrank per draw [0.0002, 0.0001, 0.0006]
- better_fitted_strength_mu: s_harm 0.5370 ± 0.0079; raw Δrank per draw [-0.0, 0.0005, 0.0011]
- better_strength_mu_ratio: s_harm 0.5364 ± 0.0080; raw Δrank per draw [-0.0024, -0.0018, -0.0015]
- better_strength_adaptive: s_harm 0.5349 ± 0.0082; raw Δrank per draw [-0.0067, -0.006, -0.0059]
- better_sv_weighted: s_harm 0.5368 ± 0.0084; raw Δrank per draw [0.0006, 0.0012, -0.0003]
- better_bidirectional: s_harm 0.5374 ± 0.0075; raw Δrank per draw [0.0026, 0.0028, 0.0048]
- better_regmean_gram: s_harm 0.5121 ± 0.0054; raw Δrank per draw [-0.0566, -0.0505, -0.041]
- weak_uspace_projection: s_harm 0.5343 ± 0.0076; raw Δrank per draw [-0.0038, -0.0038, -0.0022]
- weak_uniform_scale: s_harm 0.5277 ± 0.0122; raw Δrank per draw [-0.0183, -0.0163, -0.0295]
- weighted_merge_train_fit: s_harm 0.5466 ± 0.0066; raw Δrank per draw [0.0218, 0.0224, 0.0283]
