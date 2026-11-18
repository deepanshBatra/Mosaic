# Tier E -- few-shot diagnosis (utt prompt + 7 training examples, temperature 0)

CIs: dialogue bootstrap (2000). `gap_above_utt_curve`: minority recall minus that of the zero-shot utt prompt's neutral-bias curve (5-sample vote, bias swept) at the same neutral recall; > 0 means more than a threshold shift. Noise floor ~0.01 WF1.

## Systems

| backbone           | system                     |   wf1 |   wf1_lo |   wf1_hi |   mf1 |   R_neutral |   minority_recall |   pred_neutral |   gap_above_utt_curve |   R_anger |   R_disgust |   R_fear |   R_joy |   R_sadness |   R_surprise |    rows |   in_tok |   out_tok |   usd_per_1k |   agree_knn_top1 |   agree_knn_maj |   agree_zero_shot |
|:-------------------|:---------------------------|------:|---------:|---------:|------:|------------:|------------------:|---------------:|----------------------:|----------:|------------:|---------:|--------:|------------:|-------------:|--------:|---------:|----------:|-------------:|-----------------:|----------------:|------------------:|
| (none)             | kNN top-1 (no LLM)         | 0.484 |    0.436 |    0.528 | 0.310 |       0.691 |             0.245 |          0.531 |               nan     |     0.228 |       0.105 |    0.077 |   0.444 |       0.161 |        0.453 | nan     |  nan     |   nan     |      nan     |          nan     |         nan     |           nan     |
| (none)             | kNN majority of 7 (no LLM) | 0.520 |    0.464 |    0.575 | 0.333 |       0.846 |             0.230 |          0.660 |               nan     |     0.174 |       0.053 |    0.077 |   0.398 |       0.161 |        0.520 | nan     |  nan     |   nan     |      nan     |          nan     |         nan     |           nan     |
| Llama-3.1-8B       | zero-shot utt (temp 0)     | 0.540 |    0.501 |    0.579 | 0.380 |       0.567 |             0.377 |          0.337 |                -0.015 |     0.457 |       0.158 |    0.077 |   0.593 |       0.500 |        0.480 | nan     |  nan     |   nan     |      nan     |          nan     |         nan     |           nan     |
| Llama-3.1-8B       | council                    | 0.489 |    0.446 |    0.532 | 0.359 |       0.608 |             0.336 |          0.433 |                -0.052 |     0.391 |       0.368 |    0.154 |   0.269 |       0.286 |        0.547 | nan     |  nan     |   nan     |      nan     |          nan     |         nan     |           nan     |
| Llama-3.1-8B       | fs_retr                    | 0.527 |    0.490 |    0.567 | 0.391 |       0.573 |             0.385 |          0.374 |                -0.006 |     0.402 |       0.211 |    0.154 |   0.500 |       0.429 |        0.613 | 700.000 |  334.999 |    65.389 |        0.022 |            0.486 |           0.527 |             0.641 |
| Llama-3.1-8B       | fs_rand                    | 0.553 |    0.511 |    0.594 | 0.383 |       0.659 |             0.352 |          0.427 |                -0.018 |     0.370 |       0.105 |    0.154 |   0.528 |       0.446 |        0.507 | 700.000 |  363.357 |    57.654 |        0.023 |            0.426 |           0.499 |             0.746 |
| Llama-3.1-8B       | fs_bal                     | 0.562 |    0.520 |    0.604 | 0.382 |       0.715 |             0.331 |          0.469 |                 0.004 |     0.424 |       0.158 |    0.154 |   0.500 |       0.375 |        0.373 | 700.000 |  368.597 |    57.834 |        0.023 |            0.450 |           0.507 |             0.721 |
| Llama-3.1-8B       | fs_retr_nolab              | 0.511 |    0.470 |    0.552 | 0.373 |       0.534 |             0.381 |          0.334 |                -0.014 |     0.402 |       0.158 |    0.154 |   0.454 |       0.464 |        0.653 | 700.000 |  313.020 |    69.543 |        0.021 |            0.376 |           0.444 |             0.689 |
| Qwen3-14B no think | zero-shot utt (temp 0)     | 0.578 |    0.530 |    0.629 | 0.415 |       0.953 |             0.262 |          0.744 |                 0.005 |     0.239 |       0.105 |    0.154 |   0.398 |       0.250 |        0.427 | nan     |  nan     |   nan     |      nan     |          nan     |         nan     |           nan     |
| Qwen3-14B no think | council                    | 0.528 |    0.486 |    0.572 | 0.391 |       0.881 |             0.274 |          0.697 |                -0.004 |     0.250 |       0.211 |    0.231 |   0.204 |       0.214 |        0.533 | nan     |  nan     |   nan     |      nan     |          nan     |         nan     |           nan     |
| Qwen3-14B no think | fs_retr                    | 0.580 |    0.541 |    0.619 | 0.434 |       0.893 |             0.314 |          0.671 |                 0.036 |     0.315 |       0.158 |    0.231 |   0.333 |       0.339 |        0.507 | 700.000 |  312.021 |    53.406 |        0.050 |            0.594 |           0.664 |             0.806 |
| Qwen3-14B no think | fs_rand                    | 0.557 |    0.510 |    0.605 | 0.394 |       0.941 |             0.243 |          0.749 |                -0.030 |     0.261 |       0.105 |    0.154 |   0.352 |       0.250 |        0.333 | 700.000 |  340.520 |    52.069 |        0.053 |            0.534 |           0.640 |             0.906 |
| Qwen3-14B no think | fs_bal                     | 0.576 |    0.528 |    0.624 | 0.425 |       0.938 |             0.284 |          0.721 |                 0.008 |     0.261 |       0.158 |    0.231 |   0.380 |       0.339 |        0.333 | 700.000 |  345.711 |    51.801 |        0.054 |            0.529 |           0.633 |             0.881 |
| Qwen3-14B no think | fs_retr_nolab              | 0.540 |    0.491 |    0.590 | 0.396 |       0.967 |             0.235 |          0.796 |                -0.005 |     0.185 |       0.211 |    0.154 |   0.296 |       0.232 |        0.333 | 700.000 |  290.043 |    53.466 |        0.048 |            0.569 |           0.687 |             0.876 |
| Qwen3-14B think    | zero-shot utt (temp 0)     | 0.502 |    0.447 |    0.557 | 0.338 |       0.961 |             0.184 |          0.829 |                -0.008 |     0.130 |       0.105 |    0.154 |   0.296 |       0.125 |        0.293 | nan     |  nan     |   nan     |      nan     |          nan     |         nan     |           nan     |
| Qwen3-14B think    | council                    | 0.530 |    0.482 |    0.576 | 0.386 |       0.938 |             0.258 |          0.760 |                 0.028 |     0.239 |       0.211 |    0.231 |   0.185 |       0.125 |        0.560 | nan     |  nan     |   nan     |      nan     |          nan     |         nan     |           nan     |
| Qwen3-14B think    | fs_retr                    | 0.541 |    0.495 |    0.585 | 0.380 |       0.947 |             0.239 |          0.754 |                 0.024 |     0.217 |       0.158 |    0.154 |   0.269 |       0.196 |        0.440 | 700.000 |  309.021 |   387.736 |        0.130 |            0.601 |           0.684 |             0.820 |
| Qwen3-14B think    | fs_rand                    | 0.495 |    0.441 |    0.546 | 0.346 |       0.955 |             0.192 |          0.833 |                -0.008 |     0.152 |       0.105 |    0.231 |   0.231 |       0.125 |        0.307 | 700.000 |  337.520 |   335.699 |        0.121 |            0.550 |           0.671 |             0.896 |
| Qwen3-14B think    | fs_bal                     | 0.506 |    0.451 |    0.560 | 0.346 |       0.964 |             0.191 |          0.820 |                 0.003 |     0.163 |       0.158 |    0.154 |   0.278 |       0.089 |        0.307 | 700.000 |  342.711 |   335.349 |        0.122 |            0.550 |           0.661 |             0.884 |
| Qwen3-14B think    | fs_retr_nolab              | 0.496 |    0.445 |    0.547 | 0.345 |       0.958 |             0.189 |          0.823 |                -0.008 |     0.152 |       0.158 |    0.154 |   0.231 |       0.143 |        0.293 | 700.000 |  287.043 |   359.149 |        0.121 |            0.540 |           0.667 |             0.879 |
| Llama-3.3-70B      | zero-shot utt (temp 0)     | 0.625 |    0.584 |    0.671 | 0.491 |       0.801 |             0.428 |          0.534 |                -0.017 |     0.522 |       0.263 |    0.385 |   0.546 |       0.464 |        0.387 | nan     |  nan     |   nan     |      nan     |          nan     |         nan     |           nan     |
| Llama-3.3-70B      | council                    | 0.547 |    0.510 |    0.587 | 0.436 |       0.751 |             0.413 |          0.547 |                -0.048 |     0.261 |       0.474 |    0.385 |   0.269 |       0.304 |        0.787 | nan     |  nan     |   nan     |      nan     |          nan     |         nan     |           nan     |
| Llama-3.3-70B      | fs_retr                    | 0.586 |    0.547 |    0.625 | 0.456 |       0.769 |             0.407 |          0.531 |                -0.048 |     0.457 |       0.263 |    0.462 |   0.435 |       0.321 |        0.507 | 700.000 |  308.999 |    59.190 |        0.050 |            0.560 |           0.606 |             0.726 |
| Llama-3.3-70B      | fs_rand                    | 0.645 |    0.605 |    0.688 | 0.499 |       0.852 |             0.428 |          0.570 |                 0.040 |     0.554 |       0.316 |    0.385 |   0.528 |       0.375 |        0.413 | 700.000 |  337.357 |    54.517 |        0.051 |            0.519 |           0.596 |             0.856 |
| Llama-3.3-70B      | fs_bal                     | 0.630 |    0.588 |    0.674 | 0.485 |       0.822 |             0.433 |          0.550 |                 0.011 |     0.478 |       0.316 |    0.462 |   0.574 |       0.411 |        0.360 | 700.000 |  342.597 |    54.630 |        0.052 |            0.493 |           0.574 |             0.870 |
| Llama-3.3-70B      | fs_retr_nolab              | 0.601 |    0.557 |    0.647 | 0.470 |       0.846 |             0.382 |          0.599 |                -0.007 |     0.424 |       0.316 |    0.385 |   0.472 |       0.321 |        0.373 | 700.000 |  287.020 |    56.527 |        0.047 |            0.474 |           0.574 |             0.811 |
| Gemma-3-27B        | zero-shot utt (temp 0)     | 0.620 |    0.585 |    0.657 | 0.481 |       0.718 |             0.461 |          0.449 |               nan     |     0.489 |       0.368 |    0.308 |   0.583 |       0.446 |        0.573 | nan     |  nan     |   nan     |      nan     |          nan     |         nan     |           nan     |
| Gemma-3-27B        | fs_retr                    | 0.610 |    0.567 |    0.656 | 0.487 |       0.733 |             0.464 |          0.467 |               nan     |     0.424 |       0.263 |    0.538 |   0.556 |       0.375 |        0.627 | 700.000 |  326.583 |    74.877 |        0.038 |            0.577 |           0.599 |             0.730 |
| Gemma-3-27B        | fs_rand                    | 0.635 |    0.597 |    0.674 | 0.501 |       0.783 |             0.469 |          0.509 |               nan     |     0.500 |       0.368 |    0.462 |   0.556 |       0.464 |        0.467 | 700.000 |  355.034 |    68.230 |        0.039 |            0.486 |           0.561 |             0.823 |

## Paired WF1 differences (system minus reference)

| backbone           | question                    | system        |   d_wf1 |     lo |     hi | sig   |     p |   d_pred_neutral |
|:-------------------|:----------------------------|:--------------|--------:|-------:|-------:|:------|------:|-----------------:|
| Llama-3.1-8B       | E1 vs zero-shot utt         | fs_retr       |  -0.012 | -0.051 |  0.028 | False | 0.541 |            0.037 |
| Llama-3.1-8B       | E1 vs zero-shot utt         | fs_rand       |   0.014 | -0.014 |  0.042 | False | 0.358 |            0.090 |
| Llama-3.1-8B       | E1 vs zero-shot utt         | fs_bal        |   0.022 | -0.010 |  0.058 | False | 0.205 |            0.131 |
| Llama-3.1-8B       | E1 vs zero-shot utt         | fs_retr_nolab |  -0.029 | -0.066 |  0.006 | False | 0.122 |           -0.003 |
| Llama-3.1-8B       | E1 vs council               | fs_retr       |   0.038 | -0.011 |  0.092 | False | 0.138 |           -0.059 |
| Llama-3.1-8B       | E1 vs council               | fs_rand       |   0.064 |  0.022 |  0.108 | True  | 0.004 |           -0.006 |
| Llama-3.1-8B       | E1 vs council               | fs_bal        |   0.073 |  0.031 |  0.117 | True  | 0.001 |            0.036 |
| Llama-3.1-8B       | E1 vs council               | fs_retr_nolab |   0.022 | -0.020 |  0.064 | False | 0.316 |           -0.099 |
| Llama-3.1-8B       | E2 retrieved vs random      | fs_retr       |  -0.026 | -0.066 |  0.019 | False | 0.220 |           -0.053 |
| Llama-3.1-8B       | E3 balanced vs random       | fs_bal        |   0.009 | -0.023 |  0.039 | False | 0.589 |            0.041 |
| Llama-3.1-8B       | E4 labels vs no labels      | fs_retr       |   0.016 | -0.020 |  0.058 | False | 0.414 |            0.040 |
| Llama-3.1-8B       | E5 vs kNN majority (no LLM) | fs_retr       |   0.007 | -0.042 |  0.060 | False | 0.777 |           -0.286 |
| Qwen3-14B no think | E1 vs zero-shot utt         | fs_retr       |   0.002 | -0.028 |  0.032 | False | 0.888 |           -0.073 |
| Qwen3-14B no think | E1 vs zero-shot utt         | fs_rand       |  -0.022 | -0.045 |  0.001 | False | 0.071 |            0.004 |
| Qwen3-14B no think | E1 vs zero-shot utt         | fs_bal        |  -0.002 | -0.027 |  0.024 | False | 0.863 |           -0.023 |
| Qwen3-14B no think | E1 vs zero-shot utt         | fs_retr_nolab |  -0.038 | -0.066 | -0.009 | True  | 0.009 |            0.051 |
| Qwen3-14B no think | E1 vs council               | fs_retr       |   0.052 |  0.017 |  0.087 | True  | 0.004 |           -0.026 |
| Qwen3-14B no think | E1 vs council               | fs_rand       |   0.028 | -0.008 |  0.065 | False | 0.131 |            0.051 |
| Qwen3-14B no think | E1 vs council               | fs_bal        |   0.047 |  0.011 |  0.082 | True  | 0.010 |            0.024 |
| Qwen3-14B no think | E1 vs council               | fs_retr_nolab |   0.012 | -0.027 |  0.051 | False | 0.546 |            0.099 |
| Qwen3-14B no think | E2 retrieved vs random      | fs_retr       |   0.024 | -0.007 |  0.053 | False | 0.123 |           -0.077 |
| Qwen3-14B no think | E3 balanced vs random       | fs_bal        |   0.019 | -0.002 |  0.040 | False | 0.073 |           -0.027 |
| Qwen3-14B no think | E4 labels vs no labels      | fs_retr       |   0.040 |  0.005 |  0.078 | True  | 0.031 |           -0.124 |
| Qwen3-14B no think | E5 vs kNN majority (no LLM) | fs_retr       |   0.060 |  0.015 |  0.104 | True  | 0.007 |            0.011 |
| Qwen3-14B think    | E1 vs zero-shot utt         | fs_retr       |   0.039 | -0.003 |  0.080 | False | 0.063 |           -0.074 |
| Qwen3-14B think    | E1 vs zero-shot utt         | fs_rand       |  -0.007 | -0.031 |  0.018 | False | 0.569 |            0.004 |
| Qwen3-14B think    | E1 vs zero-shot utt         | fs_bal        |   0.004 | -0.023 |  0.035 | False | 0.785 |           -0.009 |
| Qwen3-14B think    | E1 vs zero-shot utt         | fs_retr_nolab |  -0.006 | -0.035 |  0.025 | False | 0.698 |           -0.006 |
| Qwen3-14B think    | E1 vs council               | fs_retr       |   0.011 | -0.034 |  0.055 | False | 0.619 |           -0.006 |
| Qwen3-14B think    | E1 vs council               | fs_rand       |  -0.035 | -0.073 |  0.001 | False | 0.062 |            0.073 |
| Qwen3-14B think    | E1 vs council               | fs_bal        |  -0.024 | -0.068 |  0.018 | False | 0.269 |            0.060 |
| Qwen3-14B think    | E1 vs council               | fs_retr_nolab |  -0.034 | -0.073 |  0.002 | False | 0.080 |            0.063 |
| Qwen3-14B think    | E2 retrieved vs random      | fs_retr       |   0.047 |  0.008 |  0.082 | True  | 0.015 |           -0.079 |
| Qwen3-14B think    | E3 balanced vs random       | fs_bal        |   0.011 | -0.013 |  0.036 | False | 0.371 |           -0.013 |
| Qwen3-14B think    | E4 labels vs no labels      | fs_retr       |   0.045 |  0.016 |  0.074 | True  | 0.002 |           -0.069 |
| Qwen3-14B think    | E5 vs kNN majority (no LLM) | fs_retr       |   0.021 | -0.027 |  0.066 | False | 0.367 |            0.094 |
| Llama-3.3-70B      | E1 vs zero-shot utt         | fs_retr       |  -0.039 | -0.075 | -0.004 | True  | 0.033 |           -0.003 |
| Llama-3.3-70B      | E1 vs zero-shot utt         | fs_rand       |   0.019 | -0.001 |  0.042 | False | 0.081 |            0.036 |
| Llama-3.3-70B      | E1 vs zero-shot utt         | fs_bal        |   0.004 | -0.020 |  0.027 | False | 0.730 |            0.016 |
| Llama-3.3-70B      | E1 vs zero-shot utt         | fs_retr_nolab |  -0.024 | -0.053 |  0.003 | False | 0.089 |            0.064 |
| Llama-3.3-70B      | E1 vs council               | fs_retr       |   0.039 |  0.007 |  0.072 | True  | 0.022 |           -0.016 |
| Llama-3.3-70B      | E1 vs council               | fs_rand       |   0.098 |  0.059 |  0.139 | True  | 0.000 |            0.023 |
| Llama-3.3-70B      | E1 vs council               | fs_bal        |   0.083 |  0.044 |  0.123 | True  | 0.000 |            0.003 |
| Llama-3.3-70B      | E1 vs council               | fs_retr_nolab |   0.054 |  0.013 |  0.095 | True  | 0.007 |            0.051 |
| Llama-3.3-70B      | E2 retrieved vs random      | fs_retr       |  -0.059 | -0.097 | -0.022 | True  | 0.002 |           -0.039 |
| Llama-3.3-70B      | E3 balanced vs random       | fs_bal        |  -0.015 | -0.043 |  0.013 | False | 0.306 |           -0.020 |
| Llama-3.3-70B      | E4 labels vs no labels      | fs_retr       |  -0.015 | -0.049 |  0.021 | False | 0.413 |           -0.067 |
| Llama-3.3-70B      | E5 vs kNN majority (no LLM) | fs_retr       |   0.066 |  0.021 |  0.112 | True  | 0.005 |           -0.129 |
| Gemma-3-27B        | E1 vs zero-shot utt         | fs_retr       |  -0.010 | -0.044 |  0.026 | False | 0.588 |            0.019 |
| Gemma-3-27B        | E1 vs zero-shot utt         | fs_rand       |   0.015 | -0.011 |  0.041 | False | 0.270 |            0.060 |
| Gemma-3-27B        | E2 retrieved vs random      | fs_retr       |  -0.024 | -0.060 |  0.014 | False | 0.198 |           -0.041 |
| Gemma-3-27B        | E5 vs kNN majority (no LLM) | fs_retr       |   0.091 |  0.046 |  0.141 | True  | 0.000 |           -0.193 |
