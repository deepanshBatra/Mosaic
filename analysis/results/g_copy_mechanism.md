# G -- copy mechanism behind the retrieval split

top-1 neighbour label is wrong for 50.3% of lines, the majority-of-7 label for 43.7%. Copy effect = agreement with the neighbour label in fs_retr minus in the control (fs_retr_nolab: same examples, labels hidden). CIs: dialogue bootstrap (2000).

## Copy rates and effects

| backbone           |   top1_fs_retr |   top1_when_wrong_fs_retr |   maj_fs_retr |   maj_when_wrong_fs_retr |   top1_fs_retr_nolab |   top1_when_wrong_fs_retr_nolab |   maj_fs_retr_nolab |   maj_when_wrong_fs_retr_nolab |   top1_fs_rand |   top1_when_wrong_fs_rand |   maj_fs_rand |   maj_when_wrong_fs_rand |   top1_zero-shot utt |   top1_when_wrong_zero-shot utt |   maj_zero-shot utt |   maj_when_wrong_zero-shot utt | control       |   copy_effect_top1 |   copy_effect_top1_lo |   copy_effect_top1_hi |   copy_wrong_effect_top1 |   copy_wrong_effect_top1_lo |   copy_wrong_effect_top1_hi |   copy_effect_maj |   copy_effect_maj_lo |   copy_effect_maj_hi |   copy_wrong_effect_maj |   copy_wrong_effect_maj_lo |   copy_wrong_effect_maj_hi |   wf1_nolab_minus_retr |   nolab_lo |   nolab_hi |   wf1_retr_minus_rand |
|:-------------------|---------------:|--------------------------:|--------------:|-------------------------:|---------------------:|--------------------------------:|--------------------:|-------------------------------:|---------------:|--------------------------:|--------------:|-------------------------:|---------------------:|--------------------------------:|--------------------:|-------------------------------:|:--------------|-------------------:|----------------------:|----------------------:|-------------------------:|----------------------------:|----------------------------:|------------------:|---------------------:|---------------------:|------------------------:|---------------------------:|---------------------------:|-----------------------:|-----------:|-----------:|----------------------:|
| Llama-3.1-8B       |          0.486 |                     0.301 |         0.527 |                    0.353 |                0.376 |                           0.179 |               0.444 |                          0.252 |          0.426 |                     0.193 |         0.499 |                    0.255 |                0.421 |                           0.210 |               0.471 |                          0.248 | fs_retr_nolab |              0.110 |                 0.072 |                 0.146 |                    0.122 |                       0.072 |                       0.172 |             0.083 |                0.047 |                0.116 |                   0.101 |                      0.056 |                      0.142 |                 -0.016 |     -0.058 |      0.020 |                -0.026 |
| Qwen3-14B no think |          0.594 |                     0.366 |         0.664 |                    0.444 |                0.569 |                           0.344 |               0.687 |                          0.484 |          0.534 |                     0.301 |         0.640 |                    0.422 |                0.550 |                           0.310 |               0.657 |                          0.428 | fs_retr_nolab |              0.026 |                -0.003 |                 0.052 |                    0.023 |                      -0.020 |                       0.064 |            -0.023 |               -0.052 |                0.005 |                  -0.039 |                     -0.093 |                      0.009 |                 -0.040 |     -0.078 |     -0.005 |                 0.024 |
| Qwen3-14B think    |          0.601 |                     0.398 |         0.684 |                    0.493 |                0.540 |                           0.341 |               0.667 |                          0.507 |          0.550 |                     0.352 |         0.671 |                    0.516 |                0.539 |                           0.327 |               0.661 |                          0.490 | fs_retr_nolab |              0.061 |                 0.035 |                 0.087 |                    0.057 |                       0.022 |                       0.090 |             0.017 |               -0.012 |                0.046 |                  -0.013 |                     -0.069 |                      0.039 |                 -0.045 |     -0.074 |     -0.016 |                 0.047 |
| Llama-3.3-70B      |          0.560 |                     0.335 |         0.606 |                    0.382 |                0.474 |                           0.213 |               0.574 |                          0.310 |          0.519 |                     0.236 |         0.596 |                    0.304 |                0.497 |                           0.236 |               0.571 |                          0.307 | fs_retr_nolab |              0.086 |                 0.051 |                 0.119 |                    0.122 |                       0.070 |                       0.170 |             0.031 |               -0.007 |                0.068 |                   0.072 |                      0.010 |                      0.130 |                  0.015 |     -0.021 |      0.049 |                -0.059 |
| Gemma-3-27B        |          0.577 |                     0.335 |         0.599 |                    0.337 |              nan     |                         nan     |             nan     |                        nan     |          0.486 |                     0.213 |         0.561 |                    0.278 |                0.473 |                           0.210 |               0.523 |                          0.248 | zero-shot utt |              0.104 |                 0.080 |                 0.131 |                    0.125 |                       0.080 |                       0.169 |             0.076 |                0.041 |                0.110 |                   0.088 |                      0.042 |                      0.135 |                nan     |    nan     |    nan     |                -0.024 |

## Per-line retrieval gain (fs_retr - fs_rand correctness)

| backbone           | term                           |   coef |      lo |      hi | sig   |       n |
|:-------------------|:-------------------------------|-------:|--------:|--------:|:------|--------:|
| Llama-3.1-8B       | intercept                      |  0.001 |  -0.069 |   0.065 | False | nan     |
| Llama-3.1-8B       | label disagreement (0-1)       |  0.036 |  -0.136 |   0.228 | False | nan     |
| Llama-3.1-8B       | top-1 label wrong              | -0.084 |  -0.169 |  -0.003 | True  | nan     |
| Llama-3.1-8B       | mean gain | top-1 right        |  0.011 | nan     | nan     |       | 348.000 |
| Llama-3.1-8B       | mean gain | top-1 wrong        | -0.068 | nan     | nan     |       | 352.000 |
| Llama-3.1-8B       | mean gain | 7 agree (dis<=2/7) | -0.034 | nan     | nan     |       | 348.000 |
| Llama-3.1-8B       | mean gain | 7 split (dis>=4/7) | -0.027 | nan     | nan     |       | 183.000 |
| Qwen3-14B no think | intercept                      |  0.039 |  -0.017 |   0.093 | False | nan     |
| Qwen3-14B no think | label disagreement (0-1)       |  0.052 |  -0.120 |   0.234 | False | nan     |
| Qwen3-14B no think | top-1 label wrong              | -0.094 |  -0.155 |  -0.034 | True  | nan     |
| Qwen3-14B no think | mean gain | top-1 right        |  0.055 | nan     | nan     |       | 348.000 |
| Qwen3-14B no think | mean gain | top-1 wrong        | -0.034 | nan     | nan     |       | 352.000 |
| Qwen3-14B no think | mean gain | 7 agree (dis<=2/7) |  0.003 | nan     | nan     |       | 348.000 |
| Qwen3-14B no think | mean gain | 7 split (dis>=4/7) |  0.000 | nan     | nan     |       | 183.000 |
| Qwen3-14B think    | intercept                      |  0.025 |  -0.035 |   0.078 | False | nan     |
| Qwen3-14B think    | label disagreement (0-1)       |  0.108 |  -0.058 |   0.286 | False | nan     |
| Qwen3-14B think    | top-1 label wrong              | -0.067 |  -0.123 |  -0.015 | True  | nan     |
| Qwen3-14B think    | mean gain | top-1 right        |  0.057 | nan     | nan     |       | 348.000 |
| Qwen3-14B think    | mean gain | top-1 wrong        |  0.003 | nan     | nan     |       | 352.000 |
| Qwen3-14B think    | mean gain | 7 agree (dis<=2/7) |  0.023 | nan     | nan     |       | 348.000 |
| Qwen3-14B think    | mean gain | 7 split (dis>=4/7) |  0.066 | nan     | nan     |       | 183.000 |
| Llama-3.3-70B      | intercept                      |  0.018 |  -0.038 |   0.072 | False | nan     |
| Llama-3.3-70B      | label disagreement (0-1)       | -0.118 |  -0.262 |   0.039 | False | nan     |
| Llama-3.3-70B      | top-1 label wrong              | -0.075 |  -0.150 |  -0.000 | True  | nan     |
| Llama-3.3-70B      | mean gain | top-1 right        | -0.017 | nan     | nan     |       | 348.000 |
| Llama-3.3-70B      | mean gain | top-1 wrong        | -0.105 | nan     | nan     |       | 352.000 |
| Llama-3.3-70B      | mean gain | 7 agree (dis<=2/7) | -0.046 | nan     | nan     |       | 348.000 |
| Llama-3.3-70B      | mean gain | 7 split (dis>=4/7) | -0.104 | nan     | nan     |       | 183.000 |
| Gemma-3-27B        | intercept                      |  0.060 |   0.002 |   0.115 | True  | nan     |
| Gemma-3-27B        | label disagreement (0-1)       |  0.002 |  -0.156 |   0.163 | False | nan     |
| Gemma-3-27B        | top-1 label wrong              | -0.171 |  -0.237 |  -0.108 | True  | nan     |
| Gemma-3-27B        | mean gain | top-1 right        |  0.060 | nan     | nan     |       | 348.000 |
| Gemma-3-27B        | mean gain | top-1 wrong        | -0.111 | nan     | nan     |       | 352.000 |
| Gemma-3-27B        | mean gain | 7 agree (dis<=2/7) | -0.006 | nan     | nan     |       | 348.000 |
| Gemma-3-27B        | mean gain | 7 split (dis>=4/7) | -0.060 | nan     | nan     |       | 183.000 |
