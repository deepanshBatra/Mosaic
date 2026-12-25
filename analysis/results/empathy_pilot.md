# Empathy-card pilot (dev sample, 304 lines, 30 dialogues)

Paired dialogue bootstrap, 5000 resamples, seed 2026. Deltas are condition minus P0.
Main scoring = council rule (an invalid label counts as neutral). 'strict' = an invalid label counts as wrong.
Flips (wrong->right, right->wrong) use main scoring. 'invalid: off-list' = parsed JSON with a label outside the 7;
'invalid: bad JSON' = unparseable output (mostly unescaped quotes in the reasoning field), scored neutral by the council rule.
Models: Llama 3.1 8B (Groq), Qwen3 14B reasoning off (DeepInfra fp8); temperature 0, max_tokens 1200 for every call.
Total logged spend for the pilot incl. smoke tests: $0.2860 (cap $0.50).

## llama31_8b

| cond   |   WF1 | WF1 CI         |   MF1 | MF1 CI         |   WF1 strict |   MF1 strict |   pred neutral |   invalid label |   none picked |   invalid: off-list |   invalid: bad JSON |   reused P0 |   cost $ |    dWF1 | dWF1 CI          |   dWF1 p |    dMF1 | dMF1 CI          |   dMF1 p |   dWF1 strict | dWF1 strict CI   |   dMF1 strict | dMF1 strict CI   |   wrong->right |   right->wrong |   label changed |
|:-------|------:|:---------------|------:|:---------------|-------------:|-------------:|---------------:|----------------:|--------------:|--------------------:|--------------------:|------------:|---------:|--------:|:-----------------|---------:|--------:|:-----------------|---------:|--------------:|:-----------------|--------------:|:-----------------|---------------:|---------------:|----------------:|
| P0     | 0.299 | [0.237, 0.362] | 0.208 | [0.152, 0.250] |        0.243 |        0.189 |          0.316 |              57 |       nan     |                  57 |                   0 |           0 |    0.019 | nan     | nan              |  nan     | nan     | nan              |  nan     |       nan     | nan              |       nan     | nan              |        nan     |        nan     |         nan     |
| P1     | 0.304 | [0.243, 0.370] | 0.256 | [0.196, 0.303] |        0.232 |        0.232 |          0.164 |              25 |         0.000 |                  25 |                   0 |           0 |    0.027 |   0.005 | [-0.042, +0.053] |    0.846 |   0.048 | [+0.006, +0.087] |    0.019 |        -0.011 | [-0.056, +0.036] |         0.043 | [+0.001, +0.082] |         36.000 |         36.000 |         149.000 |
| P2     | 0.293 | [0.248, 0.346] | 0.235 | [0.178, 0.278] |        0.249 |        0.220 |          0.224 |              31 |       nan     |                  31 |                   0 |           0 |    0.020 |  -0.007 | [-0.055, +0.048] |    0.796 |   0.027 | [-0.025, +0.074] |    0.288 |         0.006 | [-0.040, +0.055] |         0.031 | [-0.019, +0.075] |         29.000 |         37.000 |         136.000 |
| P3     | 0.262 | [0.198, 0.330] | 0.206 | [0.149, 0.251] |        0.205 |        0.187 |          0.188 |              27 |       nan     |                  27 |                   0 |           0 |    0.020 |  -0.037 | [-0.091, +0.020] |    0.185 |  -0.002 | [-0.050, +0.046] |    0.939 |        -0.039 | [-0.083, +0.007] |        -0.002 | [-0.049, +0.042] |         26.000 |         37.000 |         150.000 |

Share of lines on which each card was shown (P1 = agent picked it):

| card    | suggests                          |    P1 |    P2 |    P3 |
|:--------|:----------------------------------|------:|------:|------:|
| emp-01  | sadness when someone dear is lost | 0.013 | 0.105 | 0.125 |
| emp-02  | joy                               | 0.010 | 0.168 | 0.151 |
| emp-03  | anger                             | 0.444 | 0.145 | 0.349 |
| emp-04  | fear                              | 0.260 | 0.145 | 0.089 |
| emp-05  | surprise                          | 0.178 | 0.132 | 0.263 |
| emp-06  | disgust                           | 0.141 | 0.132 | 0.158 |
| emp-07  | joy                               | 0.168 | 0.128 | 0.174 |
| emp-08  | sadness                           | 0.257 | 0.174 | 0.056 |
| emp-09  | neutral                           | 0.013 | 0.155 | 0.306 |
| emp-11a | surprise                          | 0.066 | 0.145 | 0.263 |
| emp-11b | fear                              | 0.010 | 0.132 | 0.066 |

P1 call-1 parse status: {'ok': 304}

## qwen3_14b_nothink

| cond   |   WF1 | WF1 CI         |   MF1 | MF1 CI         |   WF1 strict |   MF1 strict |   pred neutral |   invalid label |   none picked |   invalid: off-list |   invalid: bad JSON |   reused P0 |   cost $ |    dWF1 | dWF1 CI          |   dWF1 p |    dMF1 | dMF1 CI          |   dMF1 p |   dWF1 strict | dWF1 strict CI   |   dMF1 strict | dMF1 strict CI   |   wrong->right |   right->wrong |   label changed |
|:-------|------:|:---------------|------:|:---------------|-------------:|-------------:|---------------:|----------------:|--------------:|--------------------:|--------------------:|------------:|---------:|--------:|:-----------------|---------:|--------:|:-----------------|---------:|--------------:|:-----------------|--------------:|:-----------------|---------------:|---------------:|----------------:|
| P0     | 0.457 | [0.406, 0.507] | 0.345 | [0.276, 0.386] |        0.453 |        0.344 |          0.401 |              14 |       nan     |                   9 |                   5 |           0 |    0.047 | nan     | nan              |  nan     | nan     | nan              |  nan     |       nan     | nan              |       nan     | nan              |        nan     |        nan     |         nan     |
| P1     | 0.447 | [0.398, 0.499] | 0.356 | [0.290, 0.403] |        0.446 |        0.355 |          0.299 |               7 |         0.171 |                   1 |                   6 |          52 |    0.058 |  -0.010 | [-0.050, +0.031] |    0.618 |   0.010 | [-0.031, +0.057] |    0.644 |        -0.007 | [-0.051, +0.040] |         0.012 | [-0.031, +0.058] |         25.000 |         30.000 |          94.000 |
| P2     | 0.449 | [0.392, 0.507] | 0.337 | [0.275, 0.382] |        0.453 |        0.338 |          0.336 |               7 |       nan     |                   1 |                   6 |          52 |    0.041 |  -0.008 | [-0.052, +0.034] |    0.718 |  -0.008 | [-0.040, +0.033] |    0.648 |        -0.000 | [-0.048, +0.050] |        -0.006 | [-0.038, +0.036] |         19.000 |         23.000 |          77.000 |
| P3     | 0.402 | [0.337, 0.467] | 0.309 | [0.238, 0.361] |        0.409 |        0.312 |          0.303 |              12 |       nan     |                   6 |                   6 |           0 |    0.050 |  -0.055 | [-0.102, -0.006] |    0.027 |  -0.036 | [-0.068, +0.001] |    0.040 |        -0.044 | [-0.094, +0.008] |        -0.032 | [-0.065, +0.005] |         18.000 |         36.000 |         103.000 |

Share of lines on which each card was shown (P1 = agent picked it):

| card    | suggests                          |    P1 |    P2 |    P3 |
|:--------|:----------------------------------|------:|------:|------:|
| emp-01  | sadness when someone dear is lost | 0.234 | 0.138 | 0.125 |
| emp-02  | joy                               | 0.013 | 0.138 | 0.151 |
| emp-03  | anger                             | 0.355 | 0.089 | 0.349 |
| emp-04  | fear                              | 0.095 | 0.161 | 0.089 |
| emp-05  | surprise                          | 0.062 | 0.118 | 0.263 |
| emp-06  | disgust                           | 0.214 | 0.132 | 0.158 |
| emp-07  | joy                               | 0.132 | 0.145 | 0.174 |
| emp-08  | sadness                           | 0.033 | 0.115 | 0.056 |
| emp-09  | neutral                           | 0.053 | 0.132 | 0.306 |
| emp-11a | surprise                          | 0.276 | 0.188 | 0.263 |
| emp-11b | fear                              | 0.020 | 0.132 | 0.066 |

P1 call-1 parse status: {'ok': 304}

