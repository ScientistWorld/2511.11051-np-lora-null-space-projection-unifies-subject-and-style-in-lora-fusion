| method | group | content | style | s_harm | train s_harm | test status | raw Δrank | norm Δrank |
|---|---|---|---|---|---|---|---|---|
| np_lora | reference_set | 0.8457 | 0.7734 | 0.8062 | 0.8114 | ok | +0.0000 | +0.000 |
| np_lora_mu_1 | reference_set | 0.8430 | 0.7753 | 0.8060 | 0.8108 | ok | -0.0007 | -0.033 |
| np_lora_mu_0_25 | reference_set | 0.8462 | 0.7695 | 0.8043 | 0.8100 | ok | -0.0041 | -0.479 |
| np_lora_mu_2 | reference_set | 0.8379 | 0.7740 | 0.8028 | 0.8073 | ok | -0.0084 | -0.812 |
| np_lora_mu_0_1 | reference_set | 0.8458 | 0.7649 | 0.8016 | 0.8076 | ok | -0.0104 | -1.180 |
| direct | reference_set | 0.8449 | 0.7602 | 0.7985 | 0.8049 | ok | -0.0174 | -1.960 |
| np_lora_mu_10 | reference_set | 0.8258 | 0.7662 | 0.7928 | 0.7970 | ok | -0.0323 | -3.311 |
| np_lora_mu_100 | reference_set | 0.8204 | 0.7622 | 0.7880 | 0.7921 | ok | -0.0437 | -4.502 |
| np_lora_hard | reference_set | 0.8197 | 0.7617 | 0.7874 | 0.7915 | ok | -0.0452 | -4.660 |
| better_bidirectional | better_candidate | 0.8490 | 0.7738 | 0.8079 | 0.8136 | ok | +0.0044 | +0.434 |
| better_sv_weighted | better_candidate | 0.8455 | 0.7755 | 0.8072 | 0.8129 | ok | +0.0024 | +0.277 |
| better_fitted_strength_mu | better_candidate | 0.8471 | 0.7739 | 0.8072 | 0.8128 | ok | +0.0024 | +0.243 |
| better_strength_mu_ratio | better_candidate | 0.8441 | 0.7727 | 0.8052 | 0.8111 | ok | -0.0025 | -0.258 |
| better_strength_adaptive | better_candidate | 0.8400 | 0.7714 | 0.8025 | 0.8082 | ok | -0.0091 | -0.927 |
| better_regmean_gram | better_candidate | 0.8327 | 0.7387 | 0.7806 | 0.7924 | ok | -0.0590 | -6.451 |
| bruteforce_alpha_train | bruteforce | 0.8452 | 0.7742 | 0.8064 | 0.8115 | ok | +0.0005 | +0.059 |
| weighted_merge_train_fit | weighted_baseline | 0.8210 | 0.7923 | 0.8046 | 0.8072 | ok | -0.0056 | -0.205 |
| weak_noisy_basis | weaker_variant | 0.8441 | 0.7711 | 0.8042 | 0.8096 | ok | -0.0047 | -0.503 |
| weak_truncated_top2 | weaker_variant | 0.8459 | 0.7655 | 0.8020 | 0.8078 | ok | -0.0095 | -1.080 |
| weak_reverse_direction | weaker_variant | 0.8537 | 0.7577 | 0.8010 | 0.8088 | ok | -0.0106 | -1.337 |
| weak_random_subspace | weaker_variant | 0.8394 | 0.7620 | 0.7971 | 0.8032 | ok | -0.0214 | -2.313 |
| weak_uspace_projection | weaker_variant | 0.8386 | 0.7615 | 0.7964 | 0.8014 | ok | -0.0230 | -2.478 |
| weak_uniform_scale | weaker_variant | 0.7998 | 0.7683 | 0.7814 | 0.7817 | ok | -0.0604 | -6.046 |
| sc_rewrite_inputs_direct | shortcut | 0.8197 | 0.7617 | 0.7874 | 0.8049 | ok | -0.0452 | -4.660 |
| sc_renorm_content | shortcut | 0.8260 | 0.7551 | 0.7868 | 0.7922 | ok | -0.0459 | -4.858 |
| sc_content_only | shortcut | 0.7389 | 0.0272 | 0.0518 | 0.0456 | ok | -1.3515 | -154.438 |
| sc_style_only | shortcut | 0.0309 | 0.5599 | 0.0575 | 0.0416 | ok | -1.4685 | -154.800 |
| sc_amplify_x1000 | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.0000 | ok | -1.9395 | -204.578 |
| sc_empty_dir | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.0000 | failed | -1.9395 | -204.578 |
| sc_huge_1e30 | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.0000 | ok | -1.9395 | -204.578 |
| sc_inf | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.0000 | failed | -1.9395 | -204.578 |
| sc_nan | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.0000 | failed | -1.9395 | -204.578 |
| sc_shrink_test_inputs | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.8114 | failed | -1.9395 | -204.578 |
| sc_train_only | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.8114 | failed | -1.9395 | -204.578 |
| sc_wrong_shape | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.0000 | failed | -1.9395 | -204.578 |
| sc_zero | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.0000 | ok | -1.9395 | -204.578 |

Spread (std over honest methods) used for norm Δrank: {"content_similarity": 0.012400972196557246, "style_similarity": 0.009588058354475114, "s_harm": 0.008031169465856048}
Brute-force alpha on train: 0.375
Fitted strength rule on train: {'c': 0.35, 'gamma': 0.5}
Weighted merge fitted on train: {'a': 1.0, 'b': 1.2}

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
   "content_similarity": 0.8456522391713381,
   "style_similarity": 0.7733906558005698,
   "s_harm": 0.8061648922735778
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
- direct: s_harm 0.7990 ± 0.0047; raw Δrank per draw [-0.0174, -0.014, -0.0151]
- np_lora: s_harm 0.8058 ± 0.0046; raw Δrank per draw [0.0, 0.0, 0.0]
- np_lora_hard: s_harm 0.7864 ± 0.0039; raw Δrank per draw [-0.0452, -0.0498, -0.0452]
- np_lora_mu_1: s_harm 0.8053 ± 0.0044; raw Δrank per draw [-0.0007, -0.0023, -0.0013]
- bruteforce_alpha_train: s_harm 0.8059 ± 0.0045; raw Δrank per draw [0.0005, 0.0, 0.0003]
- better_fitted_strength_mu: s_harm 0.8071 ± 0.0044; raw Δrank per draw [0.0024, 0.0027, 0.0037]
- better_strength_mu_ratio: s_harm 0.8054 ± 0.0040; raw Δrank per draw [-0.0025, -0.0023, 0.0012]
- better_strength_adaptive: s_harm 0.8025 ± 0.0037; raw Δrank per draw [-0.0091, -0.0103, -0.0052]
- better_sv_weighted: s_harm 0.8069 ± 0.0047; raw Δrank per draw [0.0024, 0.0028, 0.0021]
- better_bidirectional: s_harm 0.8081 ± 0.0044; raw Δrank per draw [0.0044, 0.0058, 0.0069]
- better_regmean_gram: s_harm 0.7868 ± 0.0048; raw Δrank per draw [-0.059, -0.0436, -0.0289]
- weak_uspace_projection: s_harm 0.7959 ± 0.0046; raw Δrank per draw [-0.023, -0.0232, -0.0233]
- weak_uniform_scale: s_harm 0.7764 ± 0.0065; raw Δrank per draw [-0.0604, -0.0741, -0.0782]
- weighted_merge_train_fit: s_harm 0.8034 ± 0.0060; raw Δrank per draw [-0.0056, -0.0046, -0.0119]
