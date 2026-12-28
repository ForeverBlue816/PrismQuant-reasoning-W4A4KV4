# Stage B, construction: ratio to mid7, geometric mean over 112 sites (D_delta: 111, without 0.qkv, whose input has no perturbation)

32 questions, 122989 tokens; checks [{"hooks_off_equal_bf16_logits": true, "kit_equal_on_real_inputs": true, "decomposition_max_relative_error": 3.331805089601403e-07}, {"hooks_off_equal_bf16_logits": true, "kit_equal_on_real_inputs": true, "decomposition_max_relative_error": 3.29624640471593e-07}, {"hooks_off_equal_bf16_logits": true, "kit_equal_on_real_inputs": true, "decomposition_max_relative_error": 3.047012171464303e-07}, {"hooks_off_equal_bf16_logits": true, "kit_equal_on_real_inputs": true, "decomposition_max_relative_error": 2.937577789907664e-07}]

| encoder | D_delta P99 (mid7 upstream) | D_delta P99 (ceil6 upstream) | D_delta P99.9 | D_delta mean | D_0 mean | D_0 mean without position 0 |
|---|---|---|---|---|---|---|
| ceil6 | 1.101 [1.099, 1.104] | 1.103 [1.101, 1.106] | 1.090 [1.086, 1.091] | 1.129 [1.128, 1.130] | 1.091 [1.090, 1.091] | 1.090 [1.089, 1.091] |
| stats8 | 0.967 [0.964, 0.970] | 0.970 [0.968, 0.972] | 0.984 [0.980, 0.988] | 0.957 [0.955, 0.959] | 1.079 [1.078, 1.081] | 1.079 [1.078, 1.081] |
| mid7 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| mse3 | 0.966 [0.965, 0.967] | 0.965 [0.965, 0.966] | 0.971 [0.969, 0.973] | 0.958 [0.957, 0.958] | 0.997 [0.997, 0.997] | 0.997 [0.997, 0.997] |
| ordered | 1.010 [1.010, 1.010] | 1.011 [1.010, 1.011] | 1.009 [1.008, 1.010] | 1.015 [1.015, 1.015] | 1.012 [1.012, 1.012] | 1.012 [1.012, 1.013] |
| lane | 1.019 [1.018, 1.019] | 1.019 [1.019, 1.020] | 1.018 [1.017, 1.019] | 1.025 [1.025, 1.025] | 1.017 [1.017, 1.017] | 1.017 [1.017, 1.017] |
| noswitch | 0.989 [0.988, 0.990] | 0.991 [0.989, 0.992] | 0.994 [0.992, 0.996] | 0.986 [0.985, 0.986] | – | – |

Gate: {"dd_p99": [1.0099884162118935, 1.009588940355884, 1.010369467735043], "d0_mean": [1.0123593042031678, 1.0122335807454657, 1.0124920950794143], "tail_10_percent_lower": false, "interval_below_1": false, "d0_within_2_percent": true, "dominated_by": ["mse3"], "ceiling_noswitch": [0.9890738089393978, 0.987898792437749, 0.9898654003293806], "passed": false}

Events: {
 "mid7:all": {
  "band": 0.22221910338813855,
  "exponent_changed": 0.32782486721852866,
  "max_moved_to_another_element": 0.3912708619888628,
  "peers_changed_per_block": 18.60428333221635,
  "peers_changed_per_switched_block": 20.315633794125482,
  "mean_bf16_steps_of_the_maximum": 47.42811724665057,
  "n_in_band_mean": 10.653686627151144,
  "n_in_band_quantiles": [
   5,
   11,
   16
  ]
 },
 "mid7:qkv": {
  "band": 0.22267025356313322,
  "exponent_changed": 0.195026738986336,
  "max_moved_to_another_element": 0.25818026481462336,
  "peers_changed_per_block": 16.678921168279082,
  "peers_changed_per_switched_block": 20.5008128607982,
  "mean_bf16_steps_of_the_maximum": 25.562243774420253,
  "n_in_band_mean": 11.530778587951733,
  "n_in_band_quantiles": [
   6,
   11,
   17
  ]
 },
 "mid7:o": {
  "band": 0.22279382491233246,
  "exponent_changed": 0.28090468262937957,
  "max_moved_to_another_element": 0.3895163848373587,
  "peers_changed_per_block": 21.363109346015847,
  "peers_changed_per_switched_block": 23.74078294114832,
  "mean_bf16_steps_of_the_maximum": 41.616258310878024,
  "n_in_band_mean": 9.862233372676537,
  "n_in_band_quantiles": [
   5,
   10,
   16
  ]
 },
 "mid7:gateup": {
  "band": 0.23717802966506102,
  "exponent_changed": 0.1706039925076536,
  "max_moved_to_another_element": 0.33082554155056065,
  "peers_changed_per_block": 19.368620715305937,
  "peers_changed_per_switched_block": 21.54025123433686,
  "mean_bf16_steps_of_the_maximum": 21.000602588037538,
  "n_in_band_mean": 9.71489428302628,
  "n_in_band_quantiles": [
   5,
   9,
   16
  ]
 },
 "mid7:down": {
  "band": 0.21947885230651953,
  "exponent_changed": 0.3855858707954801,
  "max_moved_to_another_element": 0.42474921537698496,
  "peers_changed_per_block": 18.33037454942461,
  "peers_changed_per_switched_block": 19.778930698336556,
  "mean_bf16_steps_of_the_maximum": 56.70330245807044,
  "n_in_band_mean": 10.812782614081208,
  "n_in_band_quantiles": [
   5,
   11,
   16
  ]
 },
 "mid7:relative_perturbation": [
  0.20708225965499877,
  0.3734835386276245,
  0.588676643371582
 ],
 "ceil6:all": {
  "band": 0.22221910338813855,
  "exponent_changed": 0.344934909180075,
  "max_moved_to_another_element": 0.4151823580896142,
  "peers_changed_per_block": 19.16856821657335,
  "peers_changed_per_switched_block": 20.708233305100997,
  "mean_bf16_steps_of_the_maximum": 50.87904978852679,
  "n_in_band_mean": 10.653686627151144,
  "n_in_band_quantiles": [
   5,
   11,
   16
  ]
 },
 "ceil6:qkv": {
  "band": 0.22267025356313322,
  "exponent_changed": 0.20757254617040857,
  "max_moved_to_another_element": 0.27545059803064076,
  "peers_changed_per_block": 17.322503132781137,
  "peers_changed_per_switched_block": 20.97456684943711,
  "mean_bf16_steps_of_the_maximum": 27.326370917221013,
  "n_in_band_mean": 11.530778587951733,
  "n_in_band_quantiles": [
   6,
   11,
   17
  ]
 },
 "ceil6:o": {
  "band": 0.22279382491233246,
  "exponent_changed": 0.2965315459396485,
  "max_moved_to_another_element": 0.41351974131252156,
  "peers_changed_per_block": 21.928222396679686,
  "peers_changed_per_switched_block": 24.148719804632947,
  "mean_bf16_steps_of_the_maximum": 44.63910813764099,
  "n_in_band_mean": 9.862233372676537,
  "n_in_band_quantiles": [
   5,
   10,
   16
  ]
 },
 "ceil6:gateup": {
  "band": 0.23717802966506102,
  "exponent_changed": 0.1827941978163746,
  "max_moved_to_another_element": 0.3525260885216603,
  "peers_changed_per_block": 19.98037609417451,
  "peers_changed_per_switched_block": 22.006651018561016,
  "mean_bf16_steps_of_the_maximum": 22.47564228335219,
  "n_in_band_mean": 9.71489428302628,
  "n_in_band_quantiles": [
   5,
   9,
   16
  ]
 },
 "ceil6:down": {
  "band": 0.21947885230651953,
  "exponent_changed": 0.4045760127710111,
  "max_moved_to_another_element": 0.4501624689017319,
  "peers_changed_per_block": 18.87278587818788,
  "peers_changed_per_switched_block": 20.15195166901496,
  "mean_bf16_steps_of_the_maximum": 60.855511736075286,
  "n_in_band_mean": 10.812782614081208,
  "n_in_band_quantiles": [
   5,
   11,
   16
  ]
 },
 "ceil6:relative_perturbation": [
  0.22470438778400423,
  0.402635395526886,
  0.6364487648010254
 ]
}

Shares: {
 "mid7": {
  "peer": 1.131461540628196,
  "rest": 1.8068720421443065,
  "cross": -1.938333612183151
 },
 "mid7:tokens_at_or_above_p99": {
  "peer": 1.169661283493042,
  "rest": 1.8887041807174683,
  "cross": -2.0583653450012207
 },
 "ceil6": {
  "peer": 1.321944957229088,
  "rest": 1.9845138413462466,
  "cross": -2.306458834650204
 },
 "ceil6:tokens_at_or_above_p99": {
  "peer": 1.3110941648483276,
  "rest": 2.0225272178649902,
  "cross": -2.3336212635040283
 }
}

Perturbations: {
 "max+1": {
  "ceil6": 0.9784570395217408,
  "stats8": 0.8983969991917233,
  "mid7": 1.0,
  "mse3": 1.0030426995100645,
  "ordered": 0.8432630477630758,
  "lane": 0.8395944929104758,
  "sites": 16
 },
 "max-1": {
  "ceil6": 0.9587674642008669,
  "stats8": 0.9038395481106368,
  "mid7": 1.0,
  "mse3": 0.8999076877000642,
  "ordered": 0.8680051019868759,
  "lane": 0.8639646211145324,
  "sites": 16
 },
 "rms0.001": {
  "ceil6": 1.0911580083773376,
  "stats8": 0.9149223862606577,
  "mid7": 1.0,
  "mse3": 1.1619269756599415,
  "ordered": 1.036991177492042,
  "lane": 1.0454437758460644,
  "sites": 16
 },
 "rms0.01": {
  "ceil6": 1.0879382693972894,
  "stats8": 0.9227364634198236,
  "mid7": 1.0,
  "mse3": 1.0100373590601792,
  "ordered": 0.9793157644357396,
  "lane": 1.000626602409412,
  "sites": 16
 },
 "rms0.05": {
  "ceil6": 1.0891866029212283,
  "stats8": 0.919841714701377,
  "mid7": 1.0,
  "mse3": 0.9798142752115521,
  "ordered": 0.9857872278809722,
  "lane": 1.004030807156167,
  "sites": 16
 }
}
