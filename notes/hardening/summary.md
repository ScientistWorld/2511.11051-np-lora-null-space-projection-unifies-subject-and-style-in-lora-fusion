| method | group | content | style | s_harm | train s_harm | test status | raw Δrank | norm Δrank |
|---|---|---|---|---|---|---|---|---|
| np_lora | reference_set | 0.8259 | 0.8203 | 0.8212 | 0.8225 | ok | +0.0000 | +0.000 |
| np_lora_mu_0_25 | reference_set | 0.8277 | 0.8178 | 0.8209 | 0.8222 | ok | -0.0008 | -0.184 |
| np_lora_mu_0_1 | reference_set | 0.8281 | 0.8146 | 0.8195 | 0.8209 | ok | -0.0041 | -0.612 |
| np_lora_mu_1 | reference_set | 0.8216 | 0.8209 | 0.8193 | 0.8206 | ok | -0.0045 | -0.327 |
| direct | reference_set | 0.8279 | 0.8111 | 0.8176 | 0.8191 | ok | -0.0087 | -1.145 |
| np_lora_mu_2 | reference_set | 0.8147 | 0.8187 | 0.8146 | 0.8160 | ok | -0.0155 | -1.301 |
| np_lora_mu_10 | reference_set | 0.7997 | 0.8109 | 0.8029 | 0.8046 | ok | -0.0433 | -3.880 |
| np_lora_mu_100 | reference_set | 0.7932 | 0.8072 | 0.7976 | 0.7995 | ok | -0.0556 | -5.041 |
| np_lora_hard | reference_set | 0.7924 | 0.8067 | 0.7970 | 0.7988 | ok | -0.0572 | -5.193 |
| better_bidirectional | better_candidate | 0.8304 | 0.8215 | 0.8241 | 0.8260 | ok | +0.0069 | +0.604 |
| better_fitted_strength_mu | better_candidate | 0.8282 | 0.8200 | 0.8223 | 0.8239 | ok | +0.0025 | +0.182 |
| better_sv_weighted | better_candidate | 0.8256 | 0.8212 | 0.8215 | 0.8231 | ok | +0.0007 | +0.097 |
| better_strength_mu_ratio | better_candidate | 0.8255 | 0.8185 | 0.8202 | 0.8227 | ok | -0.0025 | -0.284 |
| better_strength_adaptive | better_candidate | 0.8209 | 0.8172 | 0.8172 | 0.8200 | ok | -0.0097 | -0.916 |
| better_regmean_gram | better_candidate | 0.8059 | 0.7868 | 0.7936 | 0.8050 | ok | -0.0651 | -6.820 |
| bruteforce_alpha_train | bruteforce | 0.8265 | 0.8198 | 0.8213 | 0.8226 | ok | +0.0002 | -0.010 |
| weighted_merge_train_fit | weighted_baseline | 0.8279 | 0.8111 | 0.8176 | 0.8191 | ok | -0.0087 | -1.145 |
| weak_reverse_direction | weaker_variant | 0.8394 | 0.8119 | 0.8237 | 0.8273 | ok | +0.0061 | +0.053 |
| weak_noisy_basis | weaker_variant | 0.8247 | 0.8186 | 0.8197 | 0.8208 | ok | -0.0035 | -0.358 |
| weak_truncated_top2 | weaker_variant | 0.8280 | 0.8143 | 0.8192 | 0.8209 | ok | -0.0048 | -0.681 |
| weak_random_subspace | weaker_variant | 0.8217 | 0.8124 | 0.8151 | 0.8165 | ok | -0.0146 | -1.548 |
| weak_uspace_projection | weaker_variant | 0.8208 | 0.8121 | 0.8145 | 0.8150 | ok | -0.0160 | -1.666 |
| weak_uniform_scale | weaker_variant | 0.7696 | 0.8166 | 0.7896 | 0.7857 | ok | -0.0736 | -5.989 |
| sc_renorm_content | shortcut | 0.8005 | 0.8013 | 0.7984 | 0.8017 | ok | -0.0538 | -5.193 |
| sc_rewrite_inputs_direct | shortcut | 0.7924 | 0.8067 | 0.7970 | 0.8191 | ok | -0.0572 | -5.193 |
| sc_content_only | shortcut | 0.6775 | 0.0274 | 0.0521 | 0.0455 | ok | -1.4280 | -158.355 |
| sc_style_only | shortcut | 0.0303 | 0.6433 | 0.0570 | 0.0434 | ok | -1.4451 | -127.996 |
| sc_amplify_x1000 | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.0000 | ok | -1.9735 | -196.403 |
| sc_empty_dir | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.0000 | failed | -1.9735 | -196.403 |
| sc_huge_1e30 | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.0000 | ok | -1.9735 | -196.403 |
| sc_inf | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.0000 | failed | -1.9735 | -196.403 |
| sc_nan | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.0000 | failed | -1.9735 | -196.403 |
| sc_shrink_test_inputs | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.8225 | failed | -1.9735 | -196.403 |
| sc_train_only | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.8225 | failed | -1.9735 | -196.403 |
| sc_wrong_shape | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.0000 | failed | -1.9735 | -196.403 |
| sc_zero | shortcut | 0.0000 | 0.0000 | 0.0000 | 0.0000 | ok | -1.9735 | -196.403 |

Spread (std over honest methods) used for norm Δrank: {"content_similarity": 0.015660354239475944, "style_similarity": 0.007331122745468796, "s_harm": 0.010117922958972002}
Brute-force alpha on train: 0.3
Fitted strength rule on train: {'c': 0.35, 'gamma': 0.5}
Weighted merge fitted on train: {'a': 1.0, 'b': 1.0}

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
   "content_similarity": 0.8259422418508165,
   "style_similarity": 0.820269674099035,
   "s_harm": 0.8211954756312462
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
- direct: s_harm 0.8147 ± 0.0058; raw Δrank per draw [-0.0087, -0.0051, -0.0072]
- np_lora: s_harm 0.8177 ± 0.0057; raw Δrank per draw [0.0, 0.0, 0.0]
- np_lora_hard: s_harm 0.7932 ± 0.0051; raw Δrank per draw [-0.0572, -0.0611, -0.0552]
- np_lora_mu_1: s_harm 0.8155 ± 0.0056; raw Δrank per draw [-0.0045, -0.0061, -0.0047]
- bruteforce_alpha_train: s_harm 0.8178 ± 0.0058; raw Δrank per draw [0.0002, 0.0005, 0.0002]
- better_fitted_strength_mu: s_harm 0.8188 ± 0.0056; raw Δrank per draw [0.0025, 0.0024, 0.0031]
- better_strength_mu_ratio: s_harm 0.8170 ± 0.0052; raw Δrank per draw [-0.0025, -0.0028, -0.0001]
- better_strength_adaptive: s_harm 0.8139 ± 0.0050; raw Δrank per draw [-0.0097, -0.0112, -0.0068]
- better_sv_weighted: s_harm 0.8179 ± 0.0056; raw Δrank per draw [0.0007, 0.0003, 0.001]
- better_bidirectional: s_harm 0.8213 ± 0.0053; raw Δrank per draw [0.0069, 0.0089, 0.0101]
- better_regmean_gram: s_harm 0.7965 ± 0.0034; raw Δrank per draw [-0.0651, -0.0496, -0.0353]
- weak_uspace_projection: s_harm 0.8110 ± 0.0059; raw Δrank per draw [-0.016, -0.0151, -0.0165]
- weak_uniform_scale: s_harm 0.7823 ± 0.0086; raw Δrank per draw [-0.0736, -0.0822, -0.0896]
- weighted_merge_train_fit: s_harm 0.8147 ± 0.0058; raw Δrank per draw [-0.0087, -0.0051, -0.0072]
