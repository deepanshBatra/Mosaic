# F -- WF1 split into neutral detection and emotion choice

Neutral detection: binary macro-F1 (neutral vs any emotion). Emotion choice: accuracy where gold and prediction are both one of the six emotions. Gold neutral rate 0.481. CIs: dialogue bootstrap (2000).

## Spread within each backbone

| backbone           | scope                                  |   n_configs |   nd_range |   nd_sd |   ec_range |   ec_sd |   pred_neutral_range |   corr_wf1_nd |   corr_wf1_ec |   corr_wf1_absdev_neutral_rate |
|:-------------------|:---------------------------------------|------------:|-----------:|--------:|-----------:|--------:|---------------------:|--------------:|--------------:|-------------------------------:|
| Llama-3.1-8B       | all configurations                     |          25 |      0.228 |   0.059 |      0.110 |   0.031 |                0.499 |         0.982 |        -0.199 |                         -0.858 |
| Llama-3.1-8B       | main methods (no aggregator ablations) |          11 |      0.228 |   0.088 |      0.092 |   0.027 |                0.359 |         0.997 |        -0.561 |                         -0.926 |
| Qwen3-14B no think | all configurations                     |          15 |      0.078 |   0.026 |      0.168 |   0.053 |                0.241 |         0.793 |         0.802 |                         -0.210 |
| Qwen3-14B no think | main methods (no aggregator ablations) |          11 |      0.078 |   0.025 |      0.122 |   0.039 |                0.239 |         0.739 |         0.521 |                         -0.415 |
| Qwen3-14B think    | all configurations                     |          20 |      0.129 |   0.039 |      0.109 |   0.033 |                0.187 |         0.925 |        -0.300 |                         -0.870 |
| Qwen3-14B think    | main methods (no aggregator ablations) |          11 |      0.101 |   0.032 |      0.097 |   0.033 |                0.087 |         0.933 |        -0.131 |                         -0.868 |
| Llama-3.3-70B      | all configurations                     |          15 |      0.106 |   0.035 |      0.113 |   0.038 |                0.191 |         0.985 |         0.919 |                         -0.098 |
| Llama-3.3-70B      | main methods (no aggregator ablations) |          11 |      0.074 |   0.021 |      0.099 |   0.032 |                0.109 |         0.956 |         0.865 |                         -0.187 |
| Gemma-3-27B        | all configurations                     |           4 |      0.030 |   0.013 |      0.032 |   0.014 |                0.090 |         0.841 |         0.385 |                         -0.478 |
| Gemma-3-27B        | main methods (no aggregator ablations) |           4 |      0.030 |   0.013 |      0.032 |   0.014 |                0.090 |         0.841 |         0.385 |                         -0.478 |

## Paired differences vs zero-shot utt (nd = neutral detection, ec = emotion choice)

| backbone           | config        | type    |   d_nd |   nd_lo |   nd_hi | nd_sig   |   d_ec |   ec_lo |   ec_hi | ec_sig   |   d_wf1 |   wf1_lo |   wf1_hi | wf1_sig   |   n_common |   d_ec_common |   ecc_lo |   ecc_hi | ecc_sig   |
|:-------------------|:--------------|:--------|-------:|--------:|--------:|:---------|-------:|--------:|--------:|:---------|--------:|---------:|---------:|:----------|-----------:|--------------:|---------:|---------:|:----------|
| Llama-3.1-8B       | ctx           | single  | -0.127 |  -0.162 |  -0.093 | True     |  0.037 |  -0.012 |   0.080 | False    |  -0.100 |   -0.142 |   -0.062 | True      |        313 |         0.054 |    0.010 |    0.093 | True      |
| Llama-3.1-8B       | bio           | single  | -0.187 |  -0.221 |  -0.154 | True     |  0.036 |  -0.015 |   0.087 | False    |  -0.161 |   -0.201 |   -0.120 | True      |        316 |         0.063 |    0.014 |    0.113 | True      |
| Llama-3.1-8B       | ctx+bio       | single  | -0.189 |  -0.228 |  -0.152 | True     |  0.032 |  -0.017 |   0.078 | False    |  -0.159 |   -0.202 |   -0.116 | True      |        315 |         0.060 |    0.017 |    0.101 | True      |
| Llama-3.1-8B       | council       | council | -0.049 |  -0.087 |  -0.008 | True     | -0.055 |  -0.122 |   0.010 | False    |  -0.051 |   -0.093 |   -0.011 | True      |        241 |        -0.012 |   -0.074 |    0.047 | False     |
| Llama-3.1-8B       | sc5-utt       | sc      |  0.003 |  -0.009 |   0.016 | False    |  0.008 |  -0.015 |   0.030 | False    |   0.006 |   -0.008 |    0.022 | False     |        313 |         0.006 |   -0.012 |    0.025 | False     |
| Llama-3.1-8B       | sc5-ctx+bio   | sc      | -0.208 |  -0.249 |  -0.170 | True     |  0.025 |  -0.018 |   0.068 | False    |  -0.178 |   -0.223 |   -0.136 | True      |        315 |         0.048 |    0.007 |    0.087 | True      |
| Llama-3.1-8B       | fs_retr       | fs      | -0.029 |  -0.064 |   0.008 | False    |  0.019 |  -0.036 |   0.078 | False    |  -0.012 |   -0.051 |    0.028 | False     |        279 |         0.018 |   -0.032 |    0.070 | False     |
| Llama-3.1-8B       | fs_rand       | fs      |  0.006 |  -0.025 |   0.036 | False    |  0.004 |  -0.035 |   0.043 | False    |   0.014 |   -0.014 |    0.042 | False     |        279 |        -0.007 |   -0.042 |    0.030 | False     |
| Llama-3.1-8B       | fs_bal        | fs      |  0.020 |  -0.011 |   0.055 | False    | -0.016 |  -0.065 |   0.033 | False    |   0.022 |   -0.010 |    0.058 | False     |        270 |         0.000 |   -0.050 |    0.049 | False     |
| Llama-3.1-8B       | fs_retr_nolab | fs      | -0.030 |  -0.068 |   0.007 | False    | -0.010 |  -0.054 |   0.034 | False    |  -0.029 |   -0.066 |    0.006 | False     |        289 |        -0.003 |   -0.048 |    0.039 | False     |
| Qwen3-14B no think | ctx           | single  |  0.024 |  -0.007 |   0.056 | False    |  0.013 |  -0.040 |   0.065 | False    |   0.019 |   -0.013 |    0.052 | False     |        143 |        -0.014 |   -0.047 |    0.019 | False     |
| Qwen3-14B no think | bio           | single  |  0.029 |  -0.011 |   0.071 | False    | -0.091 |  -0.145 |  -0.037 | True     |  -0.014 |   -0.048 |    0.022 | False     |        145 |        -0.055 |   -0.100 |   -0.013 | True      |
| Qwen3-14B no think | ctx+bio       | single  |  0.027 |  -0.014 |   0.069 | False    | -0.036 |  -0.091 |   0.013 | False    |   0.003 |   -0.037 |    0.043 | False     |        146 |        -0.034 |   -0.086 |    0.015 | False     |
| Qwen3-14B no think | council       | council | -0.016 |  -0.053 |   0.021 | False    | -0.110 |  -0.183 |  -0.039 | True     |  -0.050 |   -0.086 |   -0.013 | True      |        116 |        -0.034 |   -0.093 |    0.022 | False     |
| Qwen3-14B no think | sc5-utt       | sc      | -0.008 |  -0.018 |   0.001 | False    |  0.003 |  -0.020 |   0.028 | False    |  -0.004 |   -0.010 |    0.002 | False     |        156 |         0.000 |    0.000 |    0.000 | False     |
| Qwen3-14B no think | sc5-ctx+bio   | sc      |  0.023 |  -0.014 |   0.062 | False    | -0.031 |  -0.083 |   0.018 | False    |   0.001 |   -0.035 |    0.039 | False     |        147 |        -0.020 |   -0.071 |    0.030 | False     |
| Qwen3-14B no think | fs_retr       | fs      |  0.025 |  -0.008 |   0.058 | False    | -0.054 |  -0.127 |   0.019 | False    |   0.002 |   -0.028 |    0.032 | False     |        138 |        -0.014 |   -0.083 |    0.050 | False     |
| Qwen3-14B no think | fs_rand       | fs      | -0.017 |  -0.042 |   0.009 | False    | -0.032 |  -0.071 |   0.004 | False    |  -0.022 |   -0.045 |    0.001 | False     |        136 |        -0.037 |   -0.068 |   -0.008 | True      |
| Qwen3-14B no think | fs_bal        | fs      |  0.012 |  -0.015 |   0.039 | False    | -0.046 |  -0.094 |  -0.001 | True     |  -0.002 |   -0.027 |    0.024 | False     |        140 |        -0.050 |   -0.094 |   -0.008 | True      |
| Qwen3-14B no think | fs_retr_nolab | fs      | -0.049 |  -0.077 |  -0.020 | True     | -0.004 |  -0.063 |   0.054 | False    |  -0.038 |   -0.066 |   -0.009 | True      |        116 |         0.000 |   -0.041 |    0.041 | False     |
| Qwen3-14B think    | ctx           | single  |  0.008 |  -0.025 |   0.041 | False    | -0.035 |  -0.121 |   0.049 | False    |  -0.003 |   -0.034 |    0.028 | False     |         73 |        -0.014 |   -0.078 |    0.044 | False     |
| Qwen3-14B think    | bio           | single  | -0.019 |  -0.055 |   0.015 | False    | -0.087 |  -0.187 |   0.004 | False    |  -0.036 |   -0.066 |   -0.005 | True      |         63 |        -0.079 |   -0.155 |   -0.018 | True      |
| Qwen3-14B think    | ctx+bio       | single  |  0.032 |  -0.004 |   0.069 | False    | -0.023 |  -0.116 |   0.061 | False    |   0.018 |   -0.015 |    0.051 | False     |         71 |        -0.042 |   -0.109 |    0.014 | False     |
| Qwen3-14B think    | council       | council |  0.066 |   0.022 |   0.105 | True     | -0.053 |  -0.157 |   0.055 | False    |   0.028 |   -0.014 |    0.069 | False     |         75 |        -0.013 |   -0.100 |    0.070 | False     |
| Qwen3-14B think    | sc5-utt       | sc      | -0.012 |  -0.032 |   0.008 | False    |  0.010 |  -0.059 |   0.074 | False    |  -0.008 |   -0.027 |    0.011 | False     |         86 |         0.000 |   -0.032 |    0.032 | False     |
| Qwen3-14B think    | sc5-ctx+bio   | sc      |  0.017 |  -0.021 |   0.054 | False    | -0.027 |  -0.141 |   0.071 | False    |   0.007 |   -0.030 |    0.041 | False     |         69 |        -0.014 |   -0.083 |    0.045 | False     |
| Qwen3-14B think    | fs_retr       | fs      |  0.082 |   0.042 |   0.122 | True     | -0.083 |  -0.179 |   0.008 | False    |   0.039 |   -0.003 |    0.080 | False     |         85 |        -0.024 |   -0.111 |    0.059 | False     |
| Qwen3-14B think    | fs_rand       | fs      | -0.012 |  -0.045 |   0.020 | False    |  0.006 |  -0.064 |   0.083 | False    |  -0.007 |   -0.031 |    0.018 | False     |         79 |         0.000 |   -0.052 |    0.053 | False     |
| Qwen3-14B think    | fs_bal        | fs      |  0.015 |  -0.019 |   0.051 | False    | -0.029 |  -0.108 |   0.054 | False    |   0.004 |   -0.023 |    0.035 | False     |         79 |         0.000 |   -0.053 |    0.051 | False     |
| Qwen3-14B think    | fs_retr_nolab | fs      |  0.005 |  -0.027 |   0.037 | False    | -0.047 |  -0.118 |   0.034 | False    |  -0.006 |   -0.035 |    0.025 | False     |         78 |        -0.026 |   -0.085 |    0.032 | False     |
| Llama-3.3-70B      | ctx           | single  |  0.000 |  -0.030 |   0.033 | False    |  0.046 |  -0.001 |   0.089 | False    |   0.018 |   -0.014 |    0.049 | False     |        225 |         0.036 |   -0.005 |    0.076 | False     |
| Llama-3.3-70B      | bio           | single  | -0.002 |  -0.032 |   0.028 | False    | -0.016 |  -0.061 |   0.026 | False    |  -0.009 |   -0.039 |    0.019 | False     |        236 |        -0.004 |   -0.048 |    0.035 | False     |
| Llama-3.3-70B      | ctx+bio       | single  | -0.010 |  -0.042 |   0.022 | False    |  0.033 |  -0.020 |   0.085 | False    |   0.003 |   -0.032 |    0.036 | False     |        228 |         0.031 |   -0.019 |    0.082 | False     |
| Llama-3.3-70B      | council       | council | -0.062 |  -0.095 |  -0.029 | True     | -0.053 |  -0.126 |   0.019 | False    |  -0.078 |   -0.118 |   -0.041 | True      |        194 |        -0.005 |   -0.086 |    0.071 | False     |
| Llama-3.3-70B      | sc5-utt       | sc      | -0.001 |  -0.012 |   0.009 | False    |  0.014 |  -0.000 |   0.030 | False    |   0.005 |   -0.006 |    0.015 | False     |        254 |         0.008 |    0.000 |    0.020 | False     |
| Llama-3.3-70B      | sc5-ctx+bio   | sc      | -0.009 |  -0.039 |   0.021 | False    |  0.037 |  -0.017 |   0.083 | False    |   0.007 |   -0.028 |    0.039 | False     |        226 |         0.027 |   -0.022 |    0.072 | False     |
| Llama-3.3-70B      | fs_retr       | fs      | -0.029 |  -0.063 |   0.005 | False    | -0.043 |  -0.101 |   0.011 | False    |  -0.039 |   -0.075 |   -0.004 | True      |        220 |        -0.027 |   -0.085 |    0.026 | False     |
| Llama-3.3-70B      | fs_rand       | fs      |  0.012 |  -0.010 |   0.036 | False    |  0.015 |  -0.024 |   0.051 | False    |   0.019 |   -0.001 |    0.042 | False     |        234 |         0.009 |   -0.019 |    0.038 | False     |
| Llama-3.3-70B      | fs_bal        | fs      |  0.004 |  -0.020 |   0.028 | False    | -0.005 |  -0.040 |   0.029 | False    |   0.004 |   -0.020 |    0.027 | False     |        237 |         0.004 |   -0.029 |    0.038 | False     |
| Llama-3.3-70B      | fs_retr_nolab | fs      | -0.023 |  -0.050 |   0.004 | False    | -0.022 |  -0.063 |   0.015 | False    |  -0.024 |   -0.053 |    0.003 | False     |        217 |        -0.014 |   -0.054 |    0.025 | False     |
| Gemma-3-27B        | ctx           | single  | -0.026 |  -0.057 |   0.007 | False    |  0.014 |  -0.037 |   0.064 | False    |  -0.017 |   -0.051 |    0.016 | False     |        257 |         0.016 |   -0.023 |    0.056 | False     |
| Gemma-3-27B        | fs_retr       | fs      | -0.004 |  -0.032 |   0.025 | False    | -0.012 |  -0.060 |   0.035 | False    |  -0.010 |   -0.044 |    0.026 | False     |        258 |        -0.016 |   -0.062 |    0.035 | False     |
| Gemma-3-27B        | fs_rand       | fs      |  0.004 |  -0.020 |   0.027 | False    |  0.019 |  -0.022 |   0.062 | False    |   0.015 |   -0.011 |    0.041 | False     |        256 |         0.004 |   -0.031 |    0.042 | False     |

## Every configuration

| backbone           | type    | config        |   wf1 |   pred_neutral |   neutral_detection_f1 |   emotion_choice_acc |   n_both_emotion |
|:-------------------|:--------|:--------------|------:|---------------:|-----------------------:|---------------------:|-----------------:|
| Llama-3.1-8B       | single  | utt           | 0.540 |          0.337 |                  0.718 |                0.549 |              317 |
| Llama-3.1-8B       | single  | ctx           | 0.439 |          0.177 |                  0.591 |                0.586 |              343 |
| Llama-3.1-8B       | single  | bio           | 0.378 |          0.114 |                  0.530 |                0.585 |              354 |
| Llama-3.1-8B       | single  | ctx+bio       | 0.381 |          0.116 |                  0.529 |                0.581 |              353 |
| Llama-3.1-8B       | council | council       | 0.489 |          0.433 |                  0.669 |                0.494 |              265 |
| Llama-3.1-8B       | agg     | ctrl1         | 0.518 |          0.501 |                  0.677 |                0.547 |              243 |
| Llama-3.1-8B       | agg     | ctrl2         | 0.517 |          0.509 |                  0.679 |                0.539 |              241 |
| Llama-3.1-8B       | agg     | ctrl3         | 0.514 |          0.506 |                  0.676 |                0.539 |              241 |
| Llama-3.1-8B       | agg     | norule-inv    | 0.454 |          0.259 |                  0.626 |                0.508 |              319 |
| Llama-3.1-8B       | agg     | rm-neutral    | 0.489 |          0.366 |                  0.665 |                0.509 |              289 |
| Llama-3.1-8B       | agg     | rm-challenge  | 0.477 |          0.350 |                  0.653 |                0.498 |              291 |
| Llama-3.1-8B       | agg     | rm-exceptions | 0.519 |          0.576 |                  0.659 |                0.573 |              211 |
| Llama-3.1-8B       | agg     | rm-all        | 0.472 |          0.311 |                  0.640 |                0.526 |              302 |
| Llama-3.1-8B       | agg     | no-prior      | 0.487 |          0.367 |                  0.658 |                0.521 |              286 |
| Llama-3.1-8B       | agg     | packet-only   | 0.511 |          0.590 |                  0.655 |                0.561 |              205 |
| Llama-3.1-8B       | agg     | loo-ctx       | 0.504 |          0.539 |                  0.654 |                0.545 |              222 |
| Llama-3.1-8B       | agg     | loo-emp       | 0.505 |          0.464 |                  0.670 |                0.535 |              254 |
| Llama-3.1-8B       | agg     | loo-shf       | 0.459 |          0.609 |                  0.621 |                0.476 |              187 |
| Llama-3.1-8B       | agg     | loo-soc       | 0.487 |          0.420 |                  0.667 |                0.487 |              269 |
| Llama-3.1-8B       | sc      | sc5-utt       | 0.546 |          0.340 |                  0.721 |                0.557 |              318 |
| Llama-3.1-8B       | sc      | sc5-ctx+bio   | 0.361 |          0.110 |                  0.510 |                0.574 |              350 |
| Llama-3.1-8B       | fs      | fs_retr       | 0.527 |          0.374 |                  0.689 |                0.568 |              294 |
| Llama-3.1-8B       | fs      | fs_rand       | 0.553 |          0.427 |                  0.723 |                0.552 |              286 |
| Llama-3.1-8B       | fs      | fs_bal        | 0.562 |          0.469 |                  0.738 |                0.533 |              276 |
| Llama-3.1-8B       | fs      | fs_retr_nolab | 0.511 |          0.334 |                  0.688 |                0.539 |              308 |
| Qwen3-14B no think | single  | utt           | 0.578 |          0.744 |                  0.675 |                0.714 |              161 |
| Qwen3-14B no think | single  | ctx           | 0.597 |          0.630 |                  0.699 |                0.727 |              205 |
| Qwen3-14B no think | single  | bio           | 0.564 |          0.557 |                  0.704 |                0.623 |              231 |
| Qwen3-14B no think | single  | ctx+bio       | 0.581 |          0.576 |                  0.702 |                0.679 |              224 |
| Qwen3-14B no think | council | council       | 0.528 |          0.697 |                  0.659 |                0.605 |              172 |
| Qwen3-14B no think | agg     | ctrl1         | 0.522 |          0.690 |                  0.656 |                0.595 |              173 |
| Qwen3-14B no think | agg     | rm-all        | 0.535 |          0.554 |                  0.672 |                0.587 |              223 |
| Qwen3-14B no think | agg     | no-prior      | 0.521 |          0.680 |                  0.644 |                0.622 |              172 |
| Qwen3-14B no think | agg     | loo-shf       | 0.502 |          0.710 |                  0.638 |                0.559 |              161 |
| Qwen3-14B no think | sc      | sc5-utt       | 0.574 |          0.746 |                  0.667 |                0.717 |              159 |
| Qwen3-14B no think | sc      | sc5-ctx+bio   | 0.579 |          0.571 |                  0.698 |                0.683 |              224 |
| Qwen3-14B no think | fs      | fs_retr       | 0.580 |          0.671 |                  0.700 |                0.660 |              194 |
| Qwen3-14B no think | fs      | fs_rand       | 0.557 |          0.749 |                  0.658 |                0.682 |              154 |
| Qwen3-14B no think | fs      | fs_bal        | 0.576 |          0.721 |                  0.687 |                0.669 |              172 |
| Qwen3-14B no think | fs      | fs_retr_nolab | 0.540 |          0.796 |                  0.626 |                0.710 |              131 |
| Qwen3-14B think    | single  | utt           | 0.502 |          0.829 |                  0.575 |                0.720 |              107 |
| Qwen3-14B think    | single  | ctx           | 0.499 |          0.811 |                  0.583 |                0.684 |              114 |
| Qwen3-14B think    | single  | bio           | 0.466 |          0.840 |                  0.556 |                0.633 |               98 |
| Qwen3-14B think    | single  | ctx+bio       | 0.520 |          0.810 |                  0.607 |                0.697 |              122 |
| Qwen3-14B think    | council | council       | 0.530 |          0.760 |                  0.640 |                0.667 |              147 |
| Qwen3-14B think    | agg     | ctrl1         | 0.526 |          0.754 |                  0.635 |                0.667 |              147 |
| Qwen3-14B think    | agg     | ctrl2         | 0.521 |          0.757 |                  0.635 |                0.651 |              146 |
| Qwen3-14B think    | agg     | rm-all        | 0.559 |          0.693 |                  0.682 |                0.641 |              181 |
| Qwen3-14B think    | agg     | no-prior      | 0.536 |          0.750 |                  0.647 |                0.671 |              152 |
| Qwen3-14B think    | agg     | norule-inv    | 0.557 |          0.654 |                  0.684 |                0.634 |              194 |
| Qwen3-14B think    | agg     | loo-ctx       | 0.500 |          0.777 |                  0.613 |                0.639 |              133 |
| Qwen3-14B think    | agg     | loo-emp       | 0.498 |          0.786 |                  0.611 |                0.631 |              130 |
| Qwen3-14B think    | agg     | loo-shf       | 0.506 |          0.780 |                  0.618 |                0.649 |              134 |
| Qwen3-14B think    | agg     | loo-soc       | 0.518 |          0.741 |                  0.642 |                0.621 |              153 |
| Qwen3-14B think    | sc      | sc5-utt       | 0.494 |          0.841 |                  0.563 |                0.730 |              100 |
| Qwen3-14B think    | sc      | sc5-ctx+bio   | 0.509 |          0.823 |                  0.592 |                0.693 |              114 |
| Qwen3-14B think    | fs      | fs_retr       | 0.541 |          0.754 |                  0.657 |                0.636 |              154 |
| Qwen3-14B think    | fs      | fs_rand       | 0.495 |          0.833 |                  0.562 |                0.725 |              102 |
| Qwen3-14B think    | fs      | fs_bal        | 0.506 |          0.820 |                  0.590 |                0.690 |              113 |
| Qwen3-14B think    | fs      | fs_retr_nolab | 0.496 |          0.823 |                  0.580 |                0.673 |              110 |
| Llama-3.3-70B      | single  | utt           | 0.625 |          0.534 |                  0.756 |                0.667 |              258 |
| Llama-3.3-70B      | single  | ctx           | 0.643 |          0.529 |                  0.756 |                0.713 |              261 |
| Llama-3.3-70B      | single  | bio           | 0.616 |          0.490 |                  0.754 |                0.651 |              272 |
| Llama-3.3-70B      | single  | ctx+bio       | 0.628 |          0.490 |                  0.746 |                0.700 |              270 |
| Llama-3.3-70B      | council | council       | 0.547 |          0.547 |                  0.694 |                0.614 |              233 |
| Llama-3.3-70B      | agg     | ctrl1         | 0.550 |          0.533 |                  0.700 |                0.608 |              240 |
| Llama-3.3-70B      | agg     | ctrl2         | 0.539 |          0.553 |                  0.682 |                0.617 |              227 |
| Llama-3.3-70B      | agg     | rm-all        | 0.515 |          0.407 |                  0.662 |                0.599 |              272 |
| Llama-3.3-70B      | agg     | no-prior      | 0.536 |          0.473 |                  0.682 |                0.612 |              255 |
| Llama-3.3-70B      | sc      | sc5-utt       | 0.630 |          0.530 |                  0.754 |                0.681 |              260 |
| Llama-3.3-70B      | sc      | sc5-ctx+bio   | 0.632 |          0.503 |                  0.747 |                0.704 |              267 |
| Llama-3.3-70B      | fs      | fs_retr       | 0.586 |          0.531 |                  0.727 |                0.624 |              250 |
| Llama-3.3-70B      | fs      | fs_rand       | 0.645 |          0.570 |                  0.768 |                0.681 |              251 |
| Llama-3.3-70B      | fs      | fs_bal        | 0.630 |          0.550 |                  0.760 |                0.661 |              254 |
| Llama-3.3-70B      | fs      | fs_retr_nolab | 0.601 |          0.599 |                  0.733 |                0.645 |              228 |
| Gemma-3-27B        | single  | utt           | 0.620 |          0.449 |                  0.760 |                0.645 |              290 |
| Gemma-3-27B        | single  | ctx           | 0.603 |          0.419 |                  0.734 |                0.659 |              293 |
| Gemma-3-27B        | fs      | fs_retr       | 0.610 |          0.467 |                  0.756 |                0.633 |              283 |
| Gemma-3-27B        | fs      | fs_rand       | 0.635 |          0.509 |                  0.764 |                0.664 |              271 |
