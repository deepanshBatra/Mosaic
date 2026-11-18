# Tier D -- self-consistency (temperature 0.7, majority vote over n samples)

CIs: dialogue bootstrap (2000). `cv_bias_wf1`: vote with a neutral bias tuned on half the dialogues (mean/sd of 200 splits). `t0_wf1`: the same prompt at temperature 0 (Tier B/C). Noise floor ~0.01 WF1.

## Results

| backbone           | prompt   |   n_samples |   rows_complete |   wf1 |   wf1_lo |   wf1_hi |   cv_bias_wf1 |   cv_bias_sd |   mf1 |   R_neutral |   minority_recall |   pred_neutral |   unanimous |   any_sample_right |   t0_wf1 |   council_wf1 | best_single   |   single_sample_wf1_mean |   single_sample_wf1_sd |   input_tok_per_utt |   output_tok_per_utt |   usd_per_1k_utt |
|:-------------------|:---------|------------:|----------------:|------:|---------:|---------:|--------------:|-------------:|------:|------------:|------------------:|---------------:|------------:|-------------------:|---------:|--------------:|:--------------|-------------------------:|-----------------------:|--------------------:|---------------------:|-----------------:|
| Llama-3.1-8B       | utt      |           1 |             700 | 0.532 |    0.494 |    0.571 |       nan     |      nan     | 0.362 |       0.573 |             0.354 |          0.346 |     nan     |              0.511 |    0.540 |         0.489 | utt 0.540     |                    0.532 |                nan     |             246.274 |               63.945 |            0.017 |
| Llama-3.1-8B       | utt      |           3 |             700 | 0.532 |    0.491 |    0.574 |         0.552 |        0.024 | 0.366 |       0.567 |             0.362 |          0.340 |       0.729 |              0.611 |    0.540 |         0.489 | utt 0.540     |                    0.536 |                  0.004 |             738.823 |              191.835 |            0.052 |
| Llama-3.1-8B       | utt      |           5 |             700 | 0.546 |    0.508 |    0.584 |         0.558 |        0.022 | 0.393 |       0.573 |             0.391 |          0.340 |       0.626 |              0.643 |    0.540 |         0.489 | utt 0.540     |                    0.534 |                  0.007 |            1231.371 |              319.726 |            0.087 |
| Llama-3.1-8B       | ctx+bio  |           1 |             700 | 0.346 |    0.300 |    0.393 |       nan     |      nan     | 0.332 |       0.172 |             0.434 |          0.094 |     nan     |              0.367 |    0.381 |         0.489 | utt 0.540     |                    0.346 |                nan     |             390.819 |               64.740 |            0.025 |
| Llama-3.1-8B       | ctx+bio  |           3 |             700 | 0.359 |    0.315 |    0.406 |         0.481 |        0.023 | 0.347 |       0.184 |             0.450 |          0.103 |       0.634 |              0.471 |    0.381 |         0.489 | utt 0.540     |                    0.356 |                  0.007 |            1172.456 |              194.221 |            0.074 |
| Llama-3.1-8B       | ctx+bio  |           5 |             700 | 0.361 |    0.318 |    0.408 |         0.472 |        0.022 | 0.342 |       0.190 |             0.443 |          0.110 |       0.547 |              0.501 |    0.381 |         0.489 | utt 0.540     |                    0.355 |                  0.007 |            1954.093 |              323.701 |            0.124 |
| Qwen3-14B no think | utt      |           1 |             700 | 0.569 |    0.520 |    0.622 |       nan     |      nan     | 0.407 |       0.947 |             0.255 |          0.749 |     nan     |              0.614 |    0.578 |         0.528 | ctx 0.597     |                    0.569 |                nan     |             223.281 |               53.107 |            0.040 |
| Qwen3-14B no think | utt      |           3 |             700 | 0.578 |    0.529 |    0.631 |         0.586 |        0.027 | 0.414 |       0.947 |             0.264 |          0.743 |       0.956 |              0.633 |    0.578 |         0.528 | ctx 0.597     |                    0.575 |                  0.005 |             669.844 |              159.322 |            0.119 |
| Qwen3-14B no think | utt      |           5 |             700 | 0.574 |    0.526 |    0.627 |         0.584 |        0.026 | 0.410 |       0.947 |             0.260 |          0.746 |       0.940 |              0.639 |    0.578 |         0.528 | ctx 0.597     |                    0.575 |                  0.004 |            1116.407 |              265.537 |            0.198 |
| Qwen3-14B no think | ctx+bio  |           1 |             700 | 0.579 |    0.542 |    0.618 |       nan     |      nan     | 0.460 |       0.783 |             0.380 |          0.574 |     nan     |              0.594 |    0.581 |         0.528 | ctx 0.597     |                    0.579 |                nan     |             375.680 |               61.277 |            0.060 |
| Qwen3-14B no think | ctx+bio  |           3 |             700 | 0.579 |    0.542 |    0.618 |         0.584 |        0.020 | 0.462 |       0.780 |             0.382 |          0.577 |       0.900 |              0.630 |    0.581 |         0.528 | ctx 0.597     |                    0.579 |                  0.005 |            1127.040 |              183.831 |            0.179 |
| Qwen3-14B no think | ctx+bio  |           5 |             700 | 0.579 |    0.541 |    0.619 |         0.578 |        0.023 | 0.461 |       0.780 |             0.381 |          0.571 |       0.877 |              0.640 |    0.581 |         0.528 | ctx 0.597     |                    0.580 |                  0.004 |            1878.400 |              306.386 |            0.299 |
| Qwen3-14B think    | utt      |           1 |             700 | 0.487 |    0.430 |    0.542 |       nan     |      nan     | 0.319 |       0.955 |             0.174 |          0.826 |     nan     |              0.563 |    0.502 |         0.530 | ctx+bio 0.520 |                    0.487 |                nan     |             220.281 |              292.373 |            0.097 |
| Qwen3-14B think    | utt      |           3 |             700 | 0.489 |    0.436 |    0.541 |         0.526 |        0.027 | 0.322 |       0.973 |             0.170 |          0.844 |       0.884 |              0.609 |    0.502 |         0.530 | ctx+bio 0.520 |                    0.492 |                  0.005 |             660.844 |              877.119 |            0.291 |
| Qwen3-14B think    | utt      |           5 |             700 | 0.494 |    0.439 |    0.549 |         0.540 |        0.028 | 0.331 |       0.967 |             0.178 |          0.841 |       0.839 |              0.623 |    0.502 |         0.530 | ctx+bio 0.520 |                    0.492 |                  0.004 |            1101.407 |             1461.864 |            0.485 |
| Qwen3-14B think    | ctx+bio  |           1 |             700 | 0.517 |    0.462 |    0.571 |       nan     |      nan     | 0.345 |       0.961 |             0.193 |          0.804 |     nan     |              0.584 |    0.520 |         0.530 | ctx+bio 0.520 |                    0.517 |                nan     |             372.680 |              392.011 |            0.139 |
| Qwen3-14B think    | ctx+bio  |           3 |             700 | 0.507 |    0.458 |    0.553 |         0.545 |        0.024 | 0.347 |       0.961 |             0.192 |          0.813 |       0.819 |              0.643 |    0.520 |         0.530 | ctx+bio 0.520 |                    0.505 |                  0.009 |            1118.040 |             1176.032 |            0.416 |
| Qwen3-14B think    | ctx+bio  |           5 |             700 | 0.509 |    0.456 |    0.559 |         0.542 |        0.025 | 0.347 |       0.970 |             0.189 |          0.823 |       0.766 |              0.663 |    0.520 |         0.530 | ctx+bio 0.520 |                    0.508 |                  0.008 |            1863.400 |             1960.053 |            0.694 |
| Llama-3.3-70B      | utt      |           1 |             700 | 0.621 |    0.580 |    0.668 |       nan     |      nan     | 0.486 |       0.789 |             0.429 |          0.526 |     nan     |              0.626 |    0.625 |         0.547 | ctx 0.643     |                    0.621 |                nan     |             220.274 |               55.024 |            0.040 |
| Llama-3.3-70B      | utt      |           3 |             700 | 0.624 |    0.585 |    0.668 |         0.621 |        0.020 | 0.497 |       0.783 |             0.446 |          0.523 |       0.936 |              0.651 |    0.625 |         0.547 | ctx 0.643     |                    0.622 |                  0.005 |             660.823 |              165.071 |            0.119 |
| Llama-3.3-70B      | utt      |           5 |             700 | 0.630 |    0.590 |    0.675 |         0.627 |        0.022 | 0.502 |       0.795 |             0.447 |          0.530 |       0.910 |              0.667 |    0.625 |         0.547 | ctx 0.643     |                    0.626 |                  0.008 |            1101.371 |              275.119 |            0.198 |
| Llama-3.3-70B      | ctx+bio  |           1 |             700 | 0.635 |    0.598 |    0.674 |       nan     |      nan     | 0.529 |       0.772 |             0.492 |          0.509 |     nan     |              0.639 |    0.628 |         0.547 | ctx 0.643     |                    0.635 |                nan     |             365.819 |               61.702 |            0.056 |
| Llama-3.3-70B      | ctx+bio  |           3 |             700 | 0.627 |    0.589 |    0.669 |         0.629 |        0.020 | 0.521 |       0.757 |             0.490 |          0.504 |       0.934 |              0.661 |    0.628 |         0.547 | ctx 0.643     |                    0.630 |                  0.003 |            1097.456 |              185.106 |            0.169 |
| Llama-3.3-70B      | ctx+bio  |           5 |             700 | 0.632 |    0.594 |    0.672 |         0.630 |        0.019 | 0.527 |       0.760 |             0.495 |          0.503 |       0.903 |              0.671 |    0.628 |         0.547 | ctx 0.643     |                    0.631 |                  0.003 |            1829.093 |              308.510 |            0.282 |

## Paired WF1 differences (self-consistency minus reference)

| backbone           | prompt   |   n_samples | vs                     |   d_wf1 |     lo |     hi | sig   |     p |   agreement |
|:-------------------|:---------|------------:|:-----------------------|--------:|-------:|-------:|:------|------:|------------:|
| Llama-3.1-8B       | utt      |           1 | temp-0 same prompt     |  -0.008 | -0.027 |  0.011 | False | 0.410 |       0.873 |
| Llama-3.1-8B       | utt      |           1 | best single (utt)      |  -0.008 | -0.027 |  0.011 | False | 0.410 |       0.873 |
| Llama-3.1-8B       | utt      |           1 | council                |   0.042 |  0.005 |  0.084 | True  | 0.037 |       0.484 |
| Llama-3.1-8B       | utt      |           3 | temp-0 same prompt     |  -0.008 | -0.026 |  0.011 | False | 0.398 |       0.899 |
| Llama-3.1-8B       | utt      |           3 | best single (utt)      |  -0.008 | -0.026 |  0.011 | False | 0.398 |       0.899 |
| Llama-3.1-8B       | utt      |           3 | council                |   0.043 |  0.000 |  0.090 | True  | 0.056 |       0.481 |
| Llama-3.1-8B       | utt      |           5 | temp-0 same prompt     |   0.006 | -0.008 |  0.022 | False | 0.389 |       0.934 |
| Llama-3.1-8B       | utt      |           5 | best single (utt)      |   0.006 | -0.008 |  0.022 | False | 0.389 |       0.934 |
| Llama-3.1-8B       | utt      |           5 | council                |   0.057 |  0.016 |  0.101 | True  | 0.007 |       0.493 |
| Llama-3.1-8B       | utt      |           5 | 1 sample (voting gain) |   0.015 | -0.001 |  0.031 | False | 0.082 |       0.904 |
| Llama-3.1-8B       | ctx+bio  |           1 | temp-0 same prompt     |  -0.035 | -0.065 | -0.006 | True  | 0.020 |       0.807 |
| Llama-3.1-8B       | ctx+bio  |           1 | best single (utt)      |  -0.194 | -0.243 | -0.146 | True  | 0.000 |       0.510 |
| Llama-3.1-8B       | ctx+bio  |           1 | council                |  -0.143 | -0.199 | -0.087 | True  | 0.000 |       0.410 |
| Llama-3.1-8B       | ctx+bio  |           3 | temp-0 same prompt     |  -0.021 | -0.042 | -0.001 | True  | 0.044 |       0.880 |
| Llama-3.1-8B       | ctx+bio  |           3 | best single (utt)      |  -0.180 | -0.225 | -0.137 | True  | 0.000 |       0.544 |
| Llama-3.1-8B       | ctx+bio  |           3 | council                |  -0.130 | -0.181 | -0.077 | True  | 0.000 |       0.436 |
| Llama-3.1-8B       | ctx+bio  |           5 | temp-0 same prompt     |  -0.019 | -0.040 |  0.000 | False | 0.054 |       0.893 |
| Llama-3.1-8B       | ctx+bio  |           5 | best single (utt)      |  -0.178 | -0.223 | -0.136 | True  | 0.000 |       0.553 |
| Llama-3.1-8B       | ctx+bio  |           5 | council                |  -0.128 | -0.180 | -0.075 | True  | 0.000 |       0.436 |
| Llama-3.1-8B       | ctx+bio  |           5 | 1 sample (voting gain) |   0.015 | -0.011 |  0.042 | False | 0.259 |       0.833 |
| Qwen3-14B no think | utt      |           1 | temp-0 same prompt     |  -0.009 | -0.017 | -0.002 | True  | 0.018 |       0.984 |
| Qwen3-14B no think | utt      |           1 | best single (ctx)      |  -0.028 | -0.062 |  0.005 | False | 0.093 |       0.797 |
| Qwen3-14B no think | utt      |           1 | council                |   0.041 |  0.003 |  0.078 | True  | 0.030 |       0.744 |
| Qwen3-14B no think | utt      |           3 | temp-0 same prompt     |  -0.000 | -0.006 |  0.007 | False | 0.983 |       0.984 |
| Qwen3-14B no think | utt      |           3 | best single (ctx)      |  -0.019 | -0.053 |  0.014 | False | 0.241 |       0.799 |
| Qwen3-14B no think | utt      |           3 | council                |   0.050 |  0.012 |  0.086 | True  | 0.008 |       0.746 |
| Qwen3-14B no think | utt      |           5 | temp-0 same prompt     |  -0.004 | -0.010 |  0.002 | False | 0.248 |       0.983 |
| Qwen3-14B no think | utt      |           5 | best single (ctx)      |  -0.023 | -0.057 |  0.011 | False | 0.166 |       0.801 |
| Qwen3-14B no think | utt      |           5 | council                |   0.046 |  0.009 |  0.083 | True  | 0.014 |       0.746 |
| Qwen3-14B no think | utt      |           5 | 1 sample (voting gain) |   0.005 |  0.000 |  0.011 | True  | 0.062 |       0.989 |
| Qwen3-14B no think | ctx+bio  |           1 | temp-0 same prompt     |  -0.002 | -0.015 |  0.011 | False | 0.741 |       0.959 |
| Qwen3-14B no think | ctx+bio  |           1 | best single (ctx)      |  -0.019 | -0.045 |  0.007 | False | 0.171 |       0.850 |
| Qwen3-14B no think | ctx+bio  |           1 | council                |   0.050 |  0.014 |  0.089 | True  | 0.009 |       0.679 |
| Qwen3-14B no think | ctx+bio  |           3 | temp-0 same prompt     |  -0.002 | -0.015 |  0.013 | False | 0.785 |       0.960 |
| Qwen3-14B no think | ctx+bio  |           3 | best single (ctx)      |  -0.018 | -0.046 |  0.008 | False | 0.187 |       0.850 |
| Qwen3-14B no think | ctx+bio  |           3 | council                |   0.051 |  0.015 |  0.087 | True  | 0.006 |       0.683 |
| Qwen3-14B no think | ctx+bio  |           5 | temp-0 same prompt     |  -0.001 | -0.011 |  0.009 | False | 0.781 |       0.970 |
| Qwen3-14B no think | ctx+bio  |           5 | best single (ctx)      |  -0.018 | -0.047 |  0.010 | False | 0.215 |       0.836 |
| Qwen3-14B no think | ctx+bio  |           5 | council                |   0.051 |  0.014 |  0.091 | True  | 0.009 |       0.673 |
| Qwen3-14B no think | ctx+bio  |           5 | 1 sample (voting gain) |   0.001 | -0.011 |  0.011 | False | 0.900 |       0.964 |
| Qwen3-14B think    | utt      |           1 | temp-0 same prompt     |  -0.015 | -0.038 |  0.007 | False | 0.199 |       0.927 |
| Qwen3-14B think    | utt      |           1 | best single (ctx+bio)  |  -0.033 | -0.074 |  0.002 | False | 0.085 |       0.830 |
| Qwen3-14B think    | utt      |           1 | council                |  -0.043 | -0.085 | -0.006 | True  | 0.036 |       0.800 |
| Qwen3-14B think    | utt      |           3 | temp-0 same prompt     |  -0.013 | -0.034 |  0.007 | False | 0.219 |       0.936 |
| Qwen3-14B think    | utt      |           3 | best single (ctx+bio)  |  -0.031 | -0.067 |  0.002 | False | 0.078 |       0.853 |
| Qwen3-14B think    | utt      |           3 | council                |  -0.041 | -0.082 | -0.003 | True  | 0.042 |       0.809 |
| Qwen3-14B think    | utt      |           5 | temp-0 same prompt     |  -0.008 | -0.027 |  0.011 | False | 0.414 |       0.939 |
| Qwen3-14B think    | utt      |           5 | best single (ctx+bio)  |  -0.026 | -0.065 |  0.009 | False | 0.163 |       0.851 |
| Qwen3-14B think    | utt      |           5 | council                |  -0.036 | -0.077 |  0.003 | False | 0.084 |       0.819 |
| Qwen3-14B think    | utt      |           5 | 1 sample (voting gain) |   0.007 | -0.016 |  0.031 | False | 0.573 |       0.939 |
| Qwen3-14B think    | ctx+bio  |           1 | temp-0 same prompt     |  -0.003 | -0.033 |  0.029 | False | 0.877 |       0.884 |
| Qwen3-14B think    | ctx+bio  |           1 | best single (ctx+bio)  |  -0.003 | -0.033 |  0.029 | False | 0.877 |       0.884 |
| Qwen3-14B think    | ctx+bio  |           1 | council                |  -0.012 | -0.054 |  0.028 | False | 0.551 |       0.800 |
| Qwen3-14B think    | ctx+bio  |           3 | temp-0 same prompt     |  -0.013 | -0.038 |  0.011 | False | 0.300 |       0.899 |
| Qwen3-14B think    | ctx+bio  |           3 | best single (ctx+bio)  |  -0.013 | -0.038 |  0.011 | False | 0.300 |       0.899 |
| Qwen3-14B think    | ctx+bio  |           3 | council                |  -0.023 | -0.057 |  0.011 | False | 0.209 |       0.823 |
| Qwen3-14B think    | ctx+bio  |           5 | temp-0 same prompt     |  -0.012 | -0.036 |  0.011 | False | 0.345 |       0.910 |
| Qwen3-14B think    | ctx+bio  |           5 | best single (ctx+bio)  |  -0.012 | -0.036 |  0.011 | False | 0.345 |       0.910 |
| Qwen3-14B think    | ctx+bio  |           5 | council                |  -0.021 | -0.061 |  0.015 | False | 0.280 |       0.814 |
| Qwen3-14B think    | ctx+bio  |           5 | 1 sample (voting gain) |  -0.009 | -0.032 |  0.014 | False | 0.444 |       0.924 |
| Llama-3.3-70B      | utt      |           1 | temp-0 same prompt     |  -0.004 | -0.017 |  0.010 | False | 0.546 |       0.953 |
| Llama-3.3-70B      | utt      |           1 | best single (ctx)      |  -0.022 | -0.054 |  0.012 | False | 0.186 |       0.763 |
| Llama-3.3-70B      | utt      |           1 | council                |   0.074 |  0.037 |  0.115 | True  | 0.000 |       0.627 |
| Llama-3.3-70B      | utt      |           3 | temp-0 same prompt     |  -0.001 | -0.011 |  0.010 | False | 0.868 |       0.969 |
| Llama-3.3-70B      | utt      |           3 | best single (ctx)      |  -0.019 | -0.049 |  0.012 | False | 0.221 |       0.771 |
| Llama-3.3-70B      | utt      |           3 | council                |   0.078 |  0.041 |  0.116 | True  | 0.000 |       0.626 |
| Llama-3.3-70B      | utt      |           5 | temp-0 same prompt     |   0.005 | -0.006 |  0.015 | False | 0.389 |       0.970 |
| Llama-3.3-70B      | utt      |           5 | best single (ctx)      |  -0.014 | -0.043 |  0.017 | False | 0.373 |       0.774 |
| Llama-3.3-70B      | utt      |           5 | council                |   0.083 |  0.046 |  0.122 | True  | 0.000 |       0.624 |
| Llama-3.3-70B      | utt      |           5 | 1 sample (voting gain) |   0.009 | -0.002 |  0.019 | False | 0.113 |       0.970 |
| Llama-3.3-70B      | ctx+bio  |           1 | temp-0 same prompt     |   0.007 | -0.006 |  0.021 | False | 0.280 |       0.957 |
| Llama-3.3-70B      | ctx+bio  |           1 | best single (ctx)      |  -0.008 | -0.033 |  0.014 | False | 0.466 |       0.869 |
| Llama-3.3-70B      | ctx+bio  |           1 | council                |   0.088 |  0.051 |  0.127 | True  | 0.000 |       0.627 |
| Llama-3.3-70B      | ctx+bio  |           3 | temp-0 same prompt     |  -0.001 | -0.015 |  0.012 | False | 0.907 |       0.963 |
| Llama-3.3-70B      | ctx+bio  |           3 | best single (ctx)      |  -0.016 | -0.038 |  0.004 | False | 0.118 |       0.879 |
| Llama-3.3-70B      | ctx+bio  |           3 | council                |   0.080 |  0.041 |  0.121 | True  | 0.000 |       0.627 |
| Llama-3.3-70B      | ctx+bio  |           5 | temp-0 same prompt     |   0.004 | -0.008 |  0.016 | False | 0.513 |       0.969 |
| Llama-3.3-70B      | ctx+bio  |           5 | best single (ctx)      |  -0.012 | -0.033 |  0.009 | False | 0.274 |       0.881 |
| Llama-3.3-70B      | ctx+bio  |           5 | council                |   0.085 |  0.046 |  0.125 | True  | 0.000 |       0.631 |
| Llama-3.3-70B      | ctx+bio  |           5 | 1 sample (voting gain) |  -0.003 | -0.015 |  0.008 | False | 0.574 |       0.970 |
