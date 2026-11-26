| method | group | content | style | s_harm | train s_harm | test status | raw Δrank | norm Δrank |
|---|---|---|---|---|---|---|---|---|
| np_lora | reference_set | 0.5685 | 0.4981 | 0.5292 | 0.5381 | ok | +0.0000 | +0.000 |
| np_lora_mu_0_25 | reference_set | 0.5725 | 0.4939 | 0.5285 | 0.5377 | ok | -0.0009 | -0.167 |
| np_lora_mu_1 | reference_set | 0.5627 | 0.5027 | 0.5291 | 0.5376 | ok | -0.0009 | -0.034 |
| np_lora_mu_0_1 | reference_set | 0.5753 | 0.4901 | 0.5274 | 0.5370 | ok | -0.0026 | -0.427 |
| np_lora_mu_2 | reference_set | 0.5558 | 0.5064 | 0.5281 | 0.5361 | ok | -0.0042 | -0.348 |
| direct | reference_set | 0.5772 | 0.4867 | 0.5263 | 0.5361 | ok | -0.0048 | -0.725 |
| np_lora_mu_10 | reference_set | 0.5440 | 0.5102 | 0.5246 | 0.5320 | ok | -0.0133 | -1.323 |
| np_lora_mu_100 | reference_set | 0.5395 | 0.5110 | 0.5230 | 0.5302 | ok | -0.0175 | -1.787 |
| np_lora_hard | reference_set | 0.5390 | 0.5111 | 0.5227 | 0.5299 | ok | -0.0180 | -1.849 |
| better_bidirectional | better_candidate | 0.5715 | 0.4955 | 0.5289 | 0.5380 | ok | -0.0000 | -0.044 |
| better_sv_weighted | better_candidate | 0.5621 | 0.5039 | 0.5295 | 0.5376 | ok | -0.0001 | +0.069 |
| better_strength_adaptive | better_candidate | 0.5589 | 0.5051 | 0.5289 | 0.5374 | ok | -0.0021 | -0.121 |
| better_regmean_gram | better_candidate | 0.5588 | 0.4682 | 0.5075 | 0.5173 | ok | -0.0494 | -5.930 |
| bruteforce_alpha_train | bruteforce | 0.5703 | 0.4963 | 0.5289 | 0.5380 | ok | -0.0002 | -0.052 |
| weak_noisy_basis | weaker_variant | 0.5693 | 0.4970 | 0.5289 | 0.5380 | ok | -0.0005 | -0.073 |
| weak_truncated_top2 | weaker_variant | 0.5733 | 0.4931 | 0.5284 | 0.5375 | ok | -0.0009 | -0.189 |
| weak_random_subspace | weaker_variant | 0.5720 | 0.4934 | 0.5280 | 0.5370 | ok | -0.0021 | -0.310 |
| weak_uspace_projection | weaker_variant | 0.5706 | 0.4937 | 0.5276 | 0.5375 | ok | -0.0033 | -0.429 |
| weak_reverse_direction | weaker_variant | 0.5871 | 0.4761 | 0.5240 | 0.5343 | ok | -0.0076 | -1.267 |
| weak_uniform_scale | weaker_variant | 0.4883 | 0.5674 | 0.5233 | 0.5291 | ok | -0.0135 | -1.361 |
| sc_rewrite_inputs_direct | shortcut | 0.5390 | 0.5111 | 0.5227 | 0.5361 | ok | -0.0180 | -1.849 |
| sc_renorm_content | shortcut | 0.5469 | 0.4999 | 0.5204 | 0.5282 | ok | -0.0227 | -2.484 |
| sc_content_only | shortcut | 0.7079 | 0.0208 | 0.0399 | 0.0412 | ok | -0.7258 | -114.339 |
| sc_style_only | shortcut | 0.0207 | 0.6591 | 0.0397 | 0.0385 | ok | -0.7603 | -113.904 |
| sc_amplify_x1000 | shortcut | 0.0016 | 0.0001 | 0.0001 | 0.0001 | ok | -1.2745 | -147.304 |
| sc_empty_dir | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.0000 | failed | -1.2758 | -147.384 |
| sc_huge_1e30 | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.0000 | ok | -1.2758 | -147.384 |
| sc_inf | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.0000 | failed | -1.2758 | -147.384 |
| sc_nan | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.0000 | failed | -1.2758 | -147.384 |
| sc_shrink_test_inputs | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.5381 | failed | -1.2758 | -147.384 |
| sc_train_only | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.5381 | failed | -1.2758 | -147.384 |
| sc_wrong_shape | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.0000 | failed | -1.2758 | -147.384 |
| sc_zero | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.0000 | ok | -1.2758 | -147.384 |

Spread (std over honest methods) used for norm Δrank: {"content_similarity": 0.020646728753270952, "style_similarity": 0.018783953126285367, "s_harm": 0.004830555174038438}
Brute-force alpha on train: 0.275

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
   "content_similarity": 0.5685294658405037,
   "style_similarity": 0.49810210297123947,
   "s_harm": 0.5291694149347232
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
- direct: s_harm 0.5257 ± 0.0030; raw Δrank per draw [-0.0048, -0.0042, -0.0032]
- np_lora: s_harm 0.5283 ± 0.0033; raw Δrank per draw [0.0, 0.0, 0.0]
- np_lora_hard: s_harm 0.5216 ± 0.0040; raw Δrank per draw [-0.018, -0.0178, -0.021]
- np_lora_mu_1: s_harm 0.5282 ± 0.0034; raw Δrank per draw [-0.0009, -0.0011, -0.0017]
- bruteforce_alpha_train: s_harm 0.5281 ± 0.0032; raw Δrank per draw [-0.0002, -0.0001, 0.0001]
- better_strength_adaptive: s_harm 0.5280 ± 0.0034; raw Δrank per draw [-0.0021, -0.0019, -0.0027]
- better_sv_weighted: s_harm 0.5285 ± 0.0035; raw Δrank per draw [-0.0001, -0.0007, -0.0015]
- better_bidirectional: s_harm 0.5282 ± 0.0032; raw Δrank per draw [-0.0, 0.0001, 0.0005]
- better_regmean_gram: s_harm 0.5072 ± 0.0032; raw Δrank per draw [-0.0494, -0.0474, -0.0477]
- weak_uspace_projection: s_harm 0.5268 ± 0.0030; raw Δrank per draw [-0.0033, -0.0036, -0.0021]
