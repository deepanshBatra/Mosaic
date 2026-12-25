# Slim-agent pilot (MELD dev: 304-line sample + 402 tuning lines; confirmation set and test untouched)

Base S0 = the single prompt limited to the 6 emotions. N2 adds the previous <=3 lines, N3 agent-chosen Empathy cards (cue + suggests), N4 both, N5 random cards (same count per line as N3). Gate: Llama G1 (single prompt's own neutral call), Qwen G2 (neutral/emotional prompt), locked in gate_pilot. After the gate: gate neutral -> neutral, else the N label. Paired dialogue bootstrap vs the single prompt, 5000 resamples, seed 2026. Temperature 0, max_tokens 200 for every call. A label still invalid after one re-ask -> neutral (single: old regex fallback).

## llama31_8b (gate G1)

### llama31_8b -- sample (304 lines, 30 dialogues, 175 emotional)

'acc on emotional lines' = the N prompt's own label on gold non-neutral lines (all lines, gate ignored); the single prompt may answer neutral there. WF1/MF1 = after the gate.

| system                   |   acc on emotional lines |   WF1 |   MF1 |    dWF1 | dWF1 CI          |   dWF1 p |    dMF1 | dMF1 CI          |   dMF1 p | acc emo CI     |   wrong->right |   right->wrong |   invalid after re-ask |   re-asked |   reused |
|:-------------------------|-------------------------:|------:|------:|--------:|:-----------------|---------:|--------:|:-----------------|---------:|:---------------|---------------:|---------------:|-----------------------:|-----------:|---------:|
| single prompt (7 labels) |                    0.474 | 0.556 | 0.447 | nan     | nan              |  nan     | nan     | nan              |  nan     | nan            |        nan     |        nan     |                nan     |    nan     |  nan     |
| G1 -> N1 S0              |                    0.566 | 0.551 | 0.437 |  -0.005 | [-0.025, +0.018] |    0.630 |  -0.010 | [-0.049, +0.022] |    0.567 | [0.488, 0.644] |          4.000 |          5.000 |                  1.000 |      2.000 |    0.000 |
| G1 -> N2 +ctx            |                    0.600 | 0.568 | 0.485 |   0.011 | [-0.023, +0.050] |    0.545 |   0.038 | [-0.043, +0.093] |    0.284 | [0.544, 0.657] |         15.000 |         11.000 |                  2.000 |      2.000 |    0.000 |
| G1 -> N3 +cards          |                    0.531 | 0.543 | 0.442 |  -0.013 | [-0.050, +0.032] |    0.526 |  -0.005 | [-0.099, +0.050] |    0.897 | [0.456, 0.605] |         11.000 |         14.000 |                  1.000 |      1.000 |    0.000 |
| G1 -> N4 +ctx+cards      |                    0.583 | 0.565 | 0.487 |   0.009 | [-0.025, +0.050] |    0.638 |   0.040 | [-0.024, +0.084] |    0.154 | [0.522, 0.644] |         14.000 |         10.000 |                  1.000 |      1.000 |    0.000 |
| G1 -> N5 +random cards   |                    0.560 | 0.561 | 0.473 |   0.005 | [-0.024, +0.037] |    0.748 |   0.026 | [-0.022, +0.061] |    0.224 | [0.500, 0.626] |         10.000 |          8.000 |                  1.000 |      1.000 |    0.000 |

Predicted share vs true share, on gold emotional lines (gate ignored):

| emotion            |   true share |   single |   N1 S0 |   N2 +ctx |   N3 +cards |   N4 +ctx+cards |   N5 +random cards |
|:-------------------|-------------:|---------:|--------:|----------:|------------:|----------------:|-------------------:|
| neutral (fallback) |        0.000 |    0.200 |   0.006 |     0.011 |       0.006 |           0.006 |              0.006 |
| anger              |        0.240 |    0.183 |   0.171 |     0.211 |       0.257 |           0.246 |              0.171 |
| disgust            |        0.034 |    0.029 |   0.017 |     0.034 |       0.023 |           0.034 |              0.040 |
| fear               |        0.063 |    0.040 |   0.023 |     0.040 |       0.069 |           0.051 |              0.040 |
| joy                |        0.257 |    0.189 |   0.194 |     0.194 |       0.171 |           0.171 |              0.200 |
| sadness            |        0.171 |    0.149 |   0.280 |     0.189 |       0.183 |           0.183 |              0.211 |
| surprise           |        0.234 |    0.211 |   0.309 |     0.320 |       0.291 |           0.309 |              0.331 |

Chosen cards per line: none 0.000, one 0.490, two 0.510. Pick share: emp-01 0.013, emp-02 0.003, emp-03 0.487, emp-04 0.270, emp-05 0.161, emp-06 0.128, emp-07 0.148, emp-08 0.243, emp-11a 0.056, emp-11b 0.000

### llama31_8b -- tune (402 lines, 44 dialogues, 228 emotional)

'acc on emotional lines' = the N prompt's own label on gold non-neutral lines (all lines, gate ignored); the single prompt may answer neutral there. WF1/MF1 = after the gate.

| system                   |   acc on emotional lines |   WF1 |   MF1 |    dWF1 | dWF1 CI          |   dWF1 p |    dMF1 | dMF1 CI          |   dMF1 p | acc emo CI     |   wrong->right |   right->wrong |   invalid after re-ask |   re-asked |   reused |
|:-------------------------|-------------------------:|------:|------:|--------:|:-----------------|---------:|--------:|:-----------------|---------:|:---------------|---------------:|---------------:|-----------------------:|-----------:|---------:|
| single prompt (7 labels) |                    0.557 | 0.577 | 0.459 | nan     | nan              |  nan     | nan     | nan              |  nan     | nan            |        nan     |        nan     |                nan     |    nan     |  nan     |
| G1 -> N1 S0              |                    0.570 | 0.554 | 0.433 |  -0.023 | [-0.038, -0.010] |    0.001 |  -0.027 | [-0.054, -0.006] |    0.029 | [0.495, 0.644] |          1.000 |         11.000 |                  1.000 |      1.000 |    0.000 |
| G1 -> N2 +ctx            |                    0.632 | 0.590 | 0.483 |   0.013 | [-0.005, +0.032] |    0.166 |   0.024 | [-0.012, +0.053] |    0.155 | [0.554, 0.702] |         17.000 |         12.000 |                  0.000 |      2.000 |    0.000 |
| G1 -> N3 +cards          |                    0.570 | 0.558 | 0.444 |  -0.019 | [-0.043, +0.009] |    0.143 |  -0.016 | [-0.053, +0.027] |    0.433 | [0.511, 0.631] |         12.000 |         21.000 |                  1.000 |      2.000 |    0.000 |
| G1 -> N4 +ctx+cards      |                    0.605 | 0.579 | 0.464 |   0.002 | [-0.025, +0.030] |    0.886 |   0.004 | [-0.034, +0.042] |    0.837 | [0.531, 0.675] |         16.000 |         16.000 |                  4.000 |      8.000 |    0.000 |
| G1 -> N5 +random cards   |                    0.566 | 0.561 | 0.435 |  -0.016 | [-0.044, +0.011] |    0.252 |  -0.024 | [-0.073, +0.020] |    0.308 | [0.504, 0.628] |         15.000 |         21.000 |                  5.000 |      7.000 |    0.000 |

Predicted share vs true share, on gold emotional lines (gate ignored):

| emotion            |   true share |   single |   N1 S0 |   N2 +ctx |   N3 +cards |   N4 +ctx+cards |   N5 +random cards |
|:-------------------|-------------:|---------:|--------:|----------:|------------:|----------------:|-------------------:|
| neutral (fallback) |        0.000 |    0.092 |   0.004 |     0.000 |       0.004 |           0.013 |              0.009 |
| anger              |        0.241 |    0.193 |   0.145 |     0.189 |       0.228 |           0.206 |              0.162 |
| disgust            |        0.018 |    0.018 |   0.018 |     0.026 |       0.022 |           0.026 |              0.022 |
| fear               |        0.075 |    0.044 |   0.044 |     0.048 |       0.075 |           0.075 |              0.026 |
| joy                |        0.241 |    0.211 |   0.219 |     0.211 |       0.211 |           0.215 |              0.241 |
| sadness            |        0.171 |    0.167 |   0.259 |     0.184 |       0.162 |           0.140 |              0.184 |
| surprise           |        0.254 |    0.276 |   0.311 |     0.342 |       0.298 |           0.325 |              0.355 |

Chosen cards per line: none 0.000, one 0.475, two 0.525. Pick share: emp-01 0.017, emp-02 0.005, emp-03 0.405, emp-04 0.274, emp-05 0.167, emp-06 0.139, emp-07 0.159, emp-08 0.256, emp-11a 0.097, emp-11b 0.005

### llama31_8b -- combined (706 lines, 74 dialogues, 403 emotional)

'acc on emotional lines' = the N prompt's own label on gold non-neutral lines (all lines, gate ignored); the single prompt may answer neutral there. WF1/MF1 = after the gate.

| system                   |   acc on emotional lines |   WF1 |   MF1 |    dWF1 | dWF1 CI          |   dWF1 p |    dMF1 | dMF1 CI          |   dMF1 p | acc emo CI     |   wrong->right |   right->wrong |   invalid after re-ask |   re-asked |   reused |
|:-------------------------|-------------------------:|------:|------:|--------:|:-----------------|---------:|--------:|:-----------------|---------:|:---------------|---------------:|---------------:|-----------------------:|-----------:|---------:|
| single prompt (7 labels) |                    0.521 | 0.568 | 0.456 | nan     | nan              |  nan     | nan     | nan              |  nan     | nan            |        nan     |        nan     |                nan     |    nan     |  nan     |
| G1 -> N1 S0              |                    0.568 | 0.552 | 0.436 |  -0.016 | [-0.028, -0.004] |    0.009 |  -0.020 | [-0.040, -0.001] |    0.047 | [0.513, 0.620] |          5.000 |         16.000 |                  2.000 |      3.000 |    0.000 |
| G1 -> N2 +ctx            |                    0.618 | 0.580 | 0.487 |   0.012 | [-0.007, +0.030] |    0.205 |   0.031 | [-0.011, +0.064] |    0.097 | [0.568, 0.664] |         32.000 |         23.000 |                  2.000 |      4.000 |    0.000 |
| G1 -> N3 +cards          |                    0.553 | 0.552 | 0.445 |  -0.016 | [-0.037, +0.007] |    0.142 |  -0.011 | [-0.058, +0.027] |    0.623 | [0.507, 0.600] |         23.000 |         35.000 |                  2.000 |      3.000 |    0.000 |
| G1 -> N4 +ctx+cards      |                    0.596 | 0.573 | 0.475 |   0.005 | [-0.017, +0.028] |    0.694 |   0.019 | [-0.017, +0.052] |    0.271 | [0.546, 0.644] |         30.000 |         26.000 |                  5.000 |      9.000 |    0.000 |
| G1 -> N5 +random cards   |                    0.563 | 0.561 | 0.455 |  -0.007 | [-0.026, +0.013] |    0.481 |  -0.000 | [-0.038, +0.033] |    0.997 | [0.518, 0.608] |         25.000 |         29.000 |                  6.000 |      8.000 |    0.000 |

Predicted share vs true share, on gold emotional lines (gate ignored):

| emotion            |   true share |   single |   N1 S0 |   N2 +ctx |   N3 +cards |   N4 +ctx+cards |   N5 +random cards |
|:-------------------|-------------:|---------:|--------:|----------:|------------:|----------------:|-------------------:|
| neutral (fallback) |        0.000 |    0.139 |   0.005 |     0.005 |       0.005 |           0.010 |              0.007 |
| anger              |        0.241 |    0.189 |   0.156 |     0.199 |       0.241 |           0.223 |              0.166 |
| disgust            |        0.025 |    0.022 |   0.017 |     0.030 |       0.022 |           0.030 |              0.030 |
| fear               |        0.069 |    0.042 |   0.035 |     0.045 |       0.072 |           0.065 |              0.032 |
| joy                |        0.248 |    0.201 |   0.208 |     0.203 |       0.194 |           0.196 |              0.223 |
| sadness            |        0.171 |    0.159 |   0.268 |     0.186 |       0.171 |           0.159 |              0.196 |
| surprise           |        0.246 |    0.248 |   0.310 |     0.333 |       0.295 |           0.318 |              0.345 |

Chosen cards per line: none 0.000, one 0.482, two 0.518. Pick share: emp-01 0.016, emp-02 0.004, emp-03 0.441, emp-04 0.272, emp-05 0.164, emp-06 0.135, emp-07 0.154, emp-08 0.251, emp-11a 0.079, emp-11b 0.003

## qwen3_14b_nothink (gate G2)

### qwen3_14b_nothink -- sample (304 lines, 30 dialogues, 175 emotional)

'acc on emotional lines' = the N prompt's own label on gold non-neutral lines (all lines, gate ignored); the single prompt may answer neutral there. WF1/MF1 = after the gate.

| system                   |   acc on emotional lines |   WF1 |   MF1 |    dWF1 | dWF1 CI          |   dWF1 p |    dMF1 | dMF1 CI          |   dMF1 p | acc emo CI     |   wrong->right |   right->wrong |   invalid after re-ask |   re-asked |   reused |
|:-------------------------|-------------------------:|------:|------:|--------:|:-----------------|---------:|--------:|:-----------------|---------:|:---------------|---------------:|---------------:|-----------------------:|-----------:|---------:|
| single prompt (7 labels) |                    0.331 | 0.555 | 0.400 | nan     | nan              |  nan     | nan     | nan              |  nan     | nan            |        nan     |        nan     |                nan     |    nan     |  nan     |
| G2 -> N1 S0              |                    0.600 | 0.575 | 0.435 |   0.019 | [-0.026, +0.070] |    0.425 |   0.036 | [-0.027, +0.081] |    0.212 | [0.519, 0.684] |         23.000 |         23.000 |                  6.000 |     15.000 |    0.000 |
| G2 -> N2 +ctx            |                    0.629 | 0.583 | 0.461 |   0.027 | [-0.032, +0.087] |    0.363 |   0.061 | [-0.032, +0.127] |    0.127 | [0.544, 0.715] |         27.000 |         24.000 |                  4.000 |      5.000 |    0.000 |
| G2 -> N3 +cards          |                    0.566 | 0.572 | 0.468 |   0.016 | [-0.041, +0.078] |    0.591 |   0.068 | [-0.028, +0.145] |    0.124 | [0.509, 0.627] |         26.000 |         28.000 |                  5.000 |      8.000 |   51.000 |
| G2 -> N4 +ctx+cards      |                    0.634 | 0.583 | 0.487 |   0.028 | [-0.043, +0.100] |    0.434 |   0.087 | [-0.024, +0.172] |    0.084 | [0.572, 0.690] |         30.000 |         28.000 |                  8.000 |      9.000 |   51.000 |
| G2 -> N5 +random cards   |                    0.583 | 0.572 | 0.432 |   0.017 | [-0.030, +0.066] |    0.491 |   0.032 | [-0.038, +0.083] |    0.295 | [0.506, 0.664] |         24.000 |         25.000 |                  5.000 |      8.000 |   51.000 |

Predicted share vs true share, on gold emotional lines (gate ignored):

| emotion            |   true share |   single |   N1 S0 |   N2 +ctx |   N3 +cards |   N4 +ctx+cards |   N5 +random cards |
|:-------------------|-------------:|---------:|--------:|----------:|------------:|----------------:|-------------------:|
| neutral (fallback) |        0.000 |    0.583 |   0.029 |     0.011 |       0.023 |           0.029 |              0.023 |
| anger              |        0.240 |    0.080 |   0.171 |     0.160 |       0.166 |           0.217 |              0.149 |
| disgust            |        0.034 |    0.006 |   0.029 |     0.017 |       0.051 |           0.046 |              0.029 |
| fear               |        0.063 |    0.006 |   0.011 |     0.017 |       0.040 |           0.040 |              0.011 |
| joy                |        0.257 |    0.120 |   0.251 |     0.291 |       0.194 |           0.217 |              0.269 |
| sadness            |        0.171 |    0.069 |   0.194 |     0.246 |       0.171 |           0.183 |              0.189 |
| surprise           |        0.234 |    0.131 |   0.314 |     0.257 |       0.354 |           0.269 |              0.331 |

Chosen cards per line: none 0.168, one 0.188, two 0.645. Pick share: emp-01 0.224, emp-02 0.013, emp-03 0.359, emp-04 0.125, emp-05 0.076, emp-06 0.234, emp-07 0.125, emp-08 0.030, emp-11a 0.286, emp-11b 0.007

### qwen3_14b_nothink -- tune (402 lines, 44 dialogues, 228 emotional)

'acc on emotional lines' = the N prompt's own label on gold non-neutral lines (all lines, gate ignored); the single prompt may answer neutral there. WF1/MF1 = after the gate.

| system                   |   acc on emotional lines |   WF1 |   MF1 |    dWF1 | dWF1 CI          |   dWF1 p |    dMF1 | dMF1 CI          |   dMF1 p | acc emo CI     |   wrong->right |   right->wrong |   invalid after re-ask |   re-asked |   reused |
|:-------------------------|-------------------------:|------:|------:|--------:|:-----------------|---------:|--------:|:-----------------|---------:|:---------------|---------------:|---------------:|-----------------------:|-----------:|---------:|
| single prompt (7 labels) |                    0.298 | 0.527 | 0.421 | nan     | nan              |  nan     | nan     | nan              |  nan     | nan            |        nan     |        nan     |                nan     |    nan     |  nan     |
| G2 -> N1 S0              |                    0.610 | 0.572 | 0.478 |   0.045 | [-0.004, +0.093] |    0.071 |   0.057 | [+0.010, +0.110] |    0.025 | [0.532, 0.683] |         40.000 |         35.000 |                  8.000 |     22.000 |    0.000 |
| G2 -> N2 +ctx            |                    0.671 | 0.597 | 0.498 |   0.070 | [+0.023, +0.115] |    0.003 |   0.077 | [+0.005, +0.138] |    0.021 | [0.589, 0.745] |         48.000 |         35.000 |                  6.000 |      9.000 |    0.000 |
| G2 -> N3 +cards          |                    0.575 | 0.561 | 0.425 |   0.034 | [-0.010, +0.080] |    0.142 |   0.004 | [-0.075, +0.080] |    0.920 | [0.516, 0.635] |         37.000 |         37.000 |                  2.000 |      9.000 |   49.000 |
| G2 -> N4 +ctx+cards      |                    0.614 | 0.575 | 0.438 |   0.049 | [+0.001, +0.094] |    0.041 |   0.017 | [-0.071, +0.098] |    0.701 | [0.551, 0.677] |         42.000 |         38.000 |                  5.000 |      6.000 |   49.000 |
| G2 -> N5 +random cards   |                    0.601 | 0.565 | 0.444 |   0.038 | [-0.008, +0.084] |    0.103 |   0.023 | [-0.038, +0.088] |    0.466 | [0.536, 0.668] |         39.000 |         37.000 |                  3.000 |      7.000 |   49.000 |

Predicted share vs true share, on gold emotional lines (gate ignored):

| emotion            |   true share |   single |   N1 S0 |   N2 +ctx |   N3 +cards |   N4 +ctx+cards |   N5 +random cards |
|:-------------------|-------------:|---------:|--------:|----------:|------------:|----------------:|-------------------:|
| neutral (fallback) |        0.000 |    0.575 |   0.035 |     0.018 |       0.009 |           0.018 |              0.013 |
| anger              |        0.241 |    0.096 |   0.145 |     0.162 |       0.189 |           0.193 |              0.149 |
| disgust            |        0.018 |    0.004 |   0.013 |     0.009 |       0.048 |           0.057 |              0.018 |
| fear               |        0.075 |    0.013 |   0.031 |     0.031 |       0.035 |           0.035 |              0.026 |
| joy                |        0.241 |    0.123 |   0.272 |     0.294 |       0.228 |           0.237 |              0.281 |
| sadness            |        0.171 |    0.057 |   0.219 |     0.224 |       0.167 |           0.180 |              0.184 |
| surprise           |        0.254 |    0.132 |   0.285 |     0.263 |       0.325 |           0.281 |              0.329 |

Chosen cards per line: none 0.122, one 0.264, two 0.614. Pick share: emp-01 0.254, emp-02 0.005, emp-03 0.353, emp-04 0.117, emp-05 0.052, emp-06 0.259, emp-07 0.117, emp-08 0.065, emp-11a 0.259, emp-11b 0.012

### qwen3_14b_nothink -- combined (706 lines, 74 dialogues, 403 emotional)

'acc on emotional lines' = the N prompt's own label on gold non-neutral lines (all lines, gate ignored); the single prompt may answer neutral there. WF1/MF1 = after the gate.

| system                   |   acc on emotional lines |   WF1 |   MF1 |    dWF1 | dWF1 CI          |   dWF1 p |    dMF1 | dMF1 CI          |   dMF1 p | acc emo CI     |   wrong->right |   right->wrong |   invalid after re-ask |   re-asked |   reused |
|:-------------------------|-------------------------:|------:|------:|--------:|:-----------------|---------:|--------:|:-----------------|---------:|:---------------|---------------:|---------------:|-----------------------:|-----------:|---------:|
| single prompt (7 labels) |                    0.313 | 0.539 | 0.403 | nan     | nan              |  nan     | nan     | nan              |  nan     | nan            |        nan     |        nan     |                nan     |    nan     |  nan     |
| G2 -> N1 S0              |                    0.605 | 0.573 | 0.457 |   0.034 | [-0.001, +0.069] |    0.063 |   0.054 | [+0.003, +0.096] |    0.021 | [0.548, 0.661] |         63.000 |         58.000 |                 14.000 |     37.000 |    0.000 |
| G2 -> N2 +ctx            |                    0.653 | 0.591 | 0.483 |   0.052 | [+0.014, +0.088] |    0.007 |   0.081 | [+0.024, +0.126] |    0.002 | [0.591, 0.710] |         75.000 |         59.000 |                 10.000 |     14.000 |    0.000 |
| G2 -> N3 +cards          |                    0.571 | 0.565 | 0.445 |   0.026 | [-0.010, +0.063] |    0.168 |   0.042 | [-0.020, +0.094] |    0.150 | [0.529, 0.613] |         63.000 |         65.000 |                  7.000 |     17.000 |  100.000 |
| G2 -> N4 +ctx+cards      |                    0.623 | 0.578 | 0.459 |   0.039 | [-0.003, +0.079] |    0.064 |   0.056 | [-0.015, +0.114] |    0.088 | [0.577, 0.667] |         72.000 |         66.000 |                 13.000 |     15.000 |  100.000 |
| G2 -> N5 +random cards   |                    0.593 | 0.568 | 0.439 |   0.029 | [-0.005, +0.062] |    0.100 |   0.036 | [-0.014, +0.079] |    0.126 | [0.542, 0.644] |         63.000 |         62.000 |                  8.000 |     15.000 |  100.000 |

Predicted share vs true share, on gold emotional lines (gate ignored):

| emotion            |   true share |   single |   N1 S0 |   N2 +ctx |   N3 +cards |   N4 +ctx+cards |   N5 +random cards |
|:-------------------|-------------:|---------:|--------:|----------:|------------:|----------------:|-------------------:|
| neutral (fallback) |        0.000 |    0.578 |   0.032 |     0.015 |       0.015 |           0.022 |              0.017 |
| anger              |        0.241 |    0.089 |   0.156 |     0.161 |       0.179 |           0.203 |              0.149 |
| disgust            |        0.025 |    0.005 |   0.020 |     0.012 |       0.050 |           0.052 |              0.022 |
| fear               |        0.069 |    0.010 |   0.022 |     0.025 |       0.037 |           0.037 |              0.020 |
| joy                |        0.248 |    0.122 |   0.263 |     0.293 |       0.213 |           0.228 |              0.275 |
| sadness            |        0.171 |    0.062 |   0.208 |     0.233 |       0.169 |           0.181 |              0.186 |
| surprise           |        0.246 |    0.132 |   0.298 |     0.261 |       0.337 |           0.275 |              0.330 |

Chosen cards per line: none 0.142, one 0.231, two 0.627. Pick share: emp-01 0.241, emp-02 0.008, emp-03 0.356, emp-04 0.120, emp-05 0.062, emp-06 0.248, emp-07 0.120, emp-08 0.050, emp-11a 0.271, emp-11b 0.010

Logged spend for this pilot (new calls only, smoke tests included): $0.3621 (cap $0.50). Sample-set single / g2 / n1 / card picks are reused from logs/neutral_gate/.
