# Stage B, confirmation: ratio to mid7, geometric mean over 112 sites (D_delta: 111, without 0.qkv, whose input has no perturbation)

32 questions, 158249 tokens; checks [{"hooks_off_equal_bf16_logits": true, "kit_equal_on_real_inputs": true, "decomposition_max_relative_error": 3.0903669312465354e-07}, {"hooks_off_equal_bf16_logits": true, "kit_equal_on_real_inputs": true, "decomposition_max_relative_error": 2.652438126915513e-07}, {"hooks_off_equal_bf16_logits": true, "kit_equal_on_real_inputs": true, "decomposition_max_relative_error": 2.6175763423452736e-07}, {"hooks_off_equal_bf16_logits": true, "kit_equal_on_real_inputs": true, "decomposition_max_relative_error": 2.763995610166603e-07}]

| encoder | D_delta P99 (mid7 upstream) | D_delta P99 (ceil6 upstream) | D_delta P99.9 | D_delta mean | D_0 mean | D_0 mean without position 0 |
|---|---|---|---|---|---|---|
| ceil6 | 1.101 [1.099, 1.104] | 1.102 [1.101, 1.105] | 1.087 [1.085, 1.089] | 1.130 [1.129, 1.131] | 1.092 [1.091, 1.093] | 1.091 [1.091, 1.092] |
| stats8 | 0.968 [0.966, 0.969] | 0.971 [0.969, 0.973] | 0.987 [0.983, 0.989] | 0.959 [0.958, 0.961] | 1.080 [1.078, 1.081] | 1.079 [1.078, 1.081] |
| mid7 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| mse3 | 0.965 [0.964, 0.966] | 0.965 [0.965, 0.966] | 0.971 [0.970, 0.972] | 0.957 [0.957, 0.958] | 0.997 [0.997, 0.997] | 0.997 [0.997, 0.997] |
| ordered | 1.010 [1.010, 1.010] | 1.011 [1.010, 1.011] | 1.009 [1.008, 1.010] | 1.015 [1.015, 1.015] | 1.013 [1.012, 1.013] | 1.013 [1.012, 1.013] |
| lane | 1.019 [1.018, 1.019] | 1.019 [1.019, 1.020] | 1.017 [1.016, 1.018] | 1.025 [1.025, 1.026] | 1.017 [1.017, 1.018] | 1.018 [1.017, 1.018] |
| noswitch | 0.989 [0.988, 0.990] | 0.991 [0.990, 0.991] | 0.994 [0.993, 0.996] | 0.986 [0.985, 0.986] | – | – |

Gate: {"dd_p99": [1.0101306243741046, 1.009578447816633, 1.0104872730787189], "d0_mean": [1.0125395980409806, 1.0124323735153935, 1.0126411428869604], "tail_10_percent_lower": false, "interval_below_1": false, "d0_within_2_percent": true, "dominated_by": ["mse3"], "ceiling_noswitch": [0.989206617271121, 0.9881786674047258, 0.9900087661702142], "passed": false}

Events: {
 "mid7:all": {
  "band": 0.2221319249191016,
  "exponent_changed": 0.3295771641799485,
  "max_moved_to_another_element": 0.39408179695535606,
  "peers_changed_per_block": 18.704492706157627,
  "peers_changed_per_switched_block": 20.398724281136513,
  "mean_bf16_steps_of_the_maximum": 47.848450475851976,
  "n_in_band_mean": 10.674841552792886,
  "n_in_band_quantiles": [
   5,
   11,
   16
  ]
 },
 "mid7:qkv": {
  "band": 0.2227161773609342,
  "exponent_changed": 0.19672488056796567,
  "max_moved_to_another_element": 0.259671114486844,
  "peers_changed_per_block": 16.75032452435568,
  "peers_changed_per_switched_block": 20.565134325844056,
  "mean_bf16_steps_of_the_maximum": 25.791412180202787,
  "n_in_band_mean": 11.553556532903892,
  "n_in_band_quantiles": [
   6,
   12,
   17
  ]
 },
 "mid7:o": {
  "band": 0.22306725251254125,
  "exponent_changed": 0.2794695450945451,
  "max_moved_to_another_element": 0.3881910156131281,
  "peers_changed_per_block": 21.385366809283983,
  "peers_changed_per_switched_block": 23.77127124155588,
  "mean_bf16_steps_of_the_maximum": 41.48656783826391,
  "n_in_band_mean": 9.89777191057948,
  "n_in_band_quantiles": [
   5,
   10,
   16
  ]
 },
 "mid7:gateup": {
  "band": 0.23741620160693108,
  "exponent_changed": 0.17278147435822208,
  "max_moved_to_another_element": 0.33331290892081167,
  "peers_changed_per_block": 19.480446187465564,
  "peers_changed_per_switched_block": 21.631285261141503,
  "mean_bf16_steps_of_the_maximum": 21.26001493130815,
  "n_in_band_mean": 9.73669682012517,
  "n_in_band_quantiles": [
   5,
   9,
   16
  ]
 },
 "mid7:down": {
  "band": 0.2192512637665699,
  "exponent_changed": 0.3878209800403678,
  "max_moved_to_another_element": 0.4285510001288334,
  "peers_changed_per_block": 18.446893951420655,
  "peers_changed_per_switched_block": 19.8734930494127,
  "mean_bf16_steps_of_the_maximum": 57.27828301490017,
  "n_in_band_mean": 10.831503695409973,
  "n_in_band_quantiles": [
   5,
   11,
   16
  ]
 },
 "mid7:relative_perturbation": [
  0.20974496901035314,
  0.3782097399234772,
  0.5949635565280913
 ],
 "ceil6:all": {
  "band": 0.2221319249191016,
  "exponent_changed": 0.34721868609041,
  "max_moved_to_another_element": 0.41869369042908067,
  "peers_changed_per_block": 19.278806364778365,
  "peers_changed_per_switched_block": 20.79718363824681,
  "mean_bf16_steps_of_the_maximum": 51.43476487368214,
  "n_in_band_mean": 10.674841552792886,
  "n_in_band_quantiles": [
   5,
   11,
   16
  ]
 },
 "ceil6:qkv": {
  "band": 0.2227161773609342,
  "exponent_changed": 0.21017981024629961,
  "max_moved_to_another_element": 0.27761704053497366,
  "peers_changed_per_block": 17.403078752622825,
  "peers_changed_per_switched_block": 21.038042374464517,
  "mean_bf16_steps_of_the_maximum": 27.6844685933188,
  "n_in_band_mean": 11.553556532903892,
  "n_in_band_quantiles": [
   6,
   12,
   17
  ]
 },
 "ceil6:o": {
  "band": 0.22306725251254125,
  "exponent_changed": 0.2956594747533197,
  "max_moved_to_another_element": 0.4130107438428107,
  "peers_changed_per_block": 21.961046183358114,
  "peers_changed_per_switched_block": 24.182695481635882,
  "mean_bf16_steps_of_the_maximum": 44.68350778227713,
  "n_in_band_mean": 9.89777191057948,
  "n_in_band_quantiles": [
   5,
   10,
   16
  ]
 },
 "ceil6:gateup": {
  "band": 0.23741620160693108,
  "exponent_changed": 0.1855048536754464,
  "max_moved_to_another_element": 0.35570517409423186,
  "peers_changed_per_block": 20.098710913015623,
  "peers_changed_per_switched_block": 22.100303243690878,
  "mean_bf16_steps_of_the_maximum": 22.81100344454614,
  "n_in_band_mean": 9.73669682012517,
  "n_in_band_quantiles": [
   5,
   9,
   16
  ]
 },
 "ceil6:down": {
  "band": 0.2192512637665699,
  "exponent_changed": 0.40727215802118105,
  "max_moved_to_another_element": 0.4546505097688337,
  "peers_changed_per_block": 18.999992063979256,
  "peers_changed_per_switched_block": 20.252801867361924,
  "mean_bf16_steps_of_the_maximum": 61.57053312526574,
  "n_in_band_mean": 10.831503695409973,
  "n_in_band_quantiles": [
   5,
   11,
   16
  ]
 },
 "ceil6:relative_perturbation": [
  0.22773346453905105,
  0.40856510400772095,
  0.6440487384796141
 ]
}

Shares: {
 "mid7": {
  "peer": 1.1516412764037507,
  "rest": 1.8253672026627719,
  "cross": -1.9770085085780886
 },
 "mid7:tokens_at_or_above_p99": {
  "peer": 1.1612932682037354,
  "rest": 1.8819515705108643,
  "cross": -2.0432443618774414
 },
 "ceil6": {
  "peer": 1.3470870641326773,
  "rest": 2.007403316051735,
  "cross": -2.354490417386787
 },
 "ceil6:tokens_at_or_above_p99": {
  "peer": 1.3105497360229492,
  "rest": 2.0207557678222656,
  "cross": -2.331306219100952
 }
}

Perturbations: {
 "max+1": {
  "ceil6": 0.962417078475659,
  "stats8": 0.9100187202857645,
  "mid7": 1.0,
  "mse3": 0.9907882378422822,
  "ordered": 0.8704812624347656,
  "lane": 0.8664121799417953,
  "sites": 16
 },
 "max-1": {
  "ceil6": 0.9734536803622127,
  "stats8": 0.8998140410341076,
  "mid7": 1.0,
  "mse3": 0.8998337723696536,
  "ordered": 0.8593840879781535,
  "lane": 0.85695464895824,
  "sites": 16
 },
 "rms0.001": {
  "ceil6": 1.0864073449438865,
  "stats8": 0.9201065585452227,
  "mid7": 1.0,
  "mse3": 1.1786125493249386,
  "ordered": 1.0276827657978338,
  "lane": 1.0350047900948556,
  "sites": 16
 },
 "rms0.01": {
  "ceil6": 1.089308008904236,
  "stats8": 0.9260008277630857,
  "mid7": 1.0,
  "mse3": 1.0117564736010562,
  "ordered": 0.9806553570257742,
  "lane": 1.002878922635526,
  "sites": 16
 },
 "rms0.05": {
  "ceil6": 1.0949455806527364,
  "stats8": 0.9174324515318655,
  "mid7": 1.0,
  "mse3": 0.9744561703742867,
  "ordered": 0.9820805097363682,
  "lane": 1.0023478978905822,
  "sites": 16
 }
}
