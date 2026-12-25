# Why does the split (G2 gate -> N2) help? EXPLORATORY

**Exploratory.** These 706 dev lines (304 sample + 402 tuning, whole dialogues) were used to choose the locked system, and the systems below were built after seeing the confirmation result. Nothing here is a confirmed result. The 403 confirmation lines and test were not read.

Systems (each model uses its own gate and its own N2):

- **A single+ctx**: single prompt + previous <=3 lines (existing logs).
- **B G2 -> N2**: G2 gate (line only) -> N2 on gate-emotional lines, else neutral (existing logs).
- **1 single+ctx gate -> N2**: if A says neutral keep neutral, else use N2's label (free, existing logs).
- **2 G2c -> N2**: the G2 gate prompt plus the previous <=3 lines -> N2.
- **3 single+ctx, G2 rule**: A's prompt with its two neutral rules replaced by one rule worded like G2:

  > - Choose an emotion if the speaker shows anger, disgust, fear, joy, sadness or surprise in this utterance. Choose "neutral" only if the speaker shows none of these, for example when just stating, asking or replying.

Main comparison (set before running): 3 vs B, per model. Temperature 0, max_tokens 200, one re-ask for an invalid label. Paired dialogue bootstrap, 5000 resamples, seed 2026; d = system minus reference. dneutral share is the change in the share of lines predicted neutral.

## Reading (combined 706 lines; exploratory)

1. **Main, 3 vs B.** Qwen: dWF1 +.027 [-.008, +.062], dMF1 +.018 [-.025, +.062]. 70B: dWF1 +.012 [-.015, +.039], dMF1 +.029 [-.002, +.058]. Neither CI excludes 0; the point estimates favour the one-call prompt. Predicted-neutral share is almost the same as B's (Qwen .548 vs .551; 70B .424 vs .416).
2. **For Qwen, the split's gain is explained by the neutral rule.** Replacing the two neutral rules lowered Qwen single+ctx's neutral share from .712 to .548 (gold .429) and raised WF1 by +.051 [+.023, +.082] and MF1 by +.076 [+.017, +.133]. Its neutral decision went from balanced accuracy .706 to .757 (recall of gold-emotional lines .464 -> .672).
3. **Item 1: N2 adds nothing as an emotion picker.** Using single+ctx's own neutral decision as the gate, then N2, equals single+ctx (Qwen dWF1 -.001, 70B +.001). So B's gain over A comes from the gate's neutral decision, not from N2's labels.
4. **Item 2: context does not help the gate.** G2c -> N2 is level with G2 -> N2 (Qwen dWF1 -.005 [-.027, +.015], 70B -.003 [-.030, +.025]); Qwen's G2c says neutral slightly more often (+.030).
5. **70B.** Its single+ctx did not over-predict neutral (.473 vs gold .429) and stays best. The new rule moves it to .424 neutral with no gain (dWF1 -.009 [-.029, +.010]).
6. Results agree in direction on the sample and tuning sets separately (below), but each set alone is small. A claim would need fresh held-out lines: the confirmation lines are already used.

## combined (706 lines, gold neutral share 0.429)

### Qwen

Main: 3 vs B

| system                     |   WF1 |   MF1 |   pred neutral |    dWF1 | dWF1 CI          |   dWF1 p |    dMF1 | dMF1 CI          |   dMF1 p |   dneutral share | dneutral share CI   |
|:---------------------------|------:|------:|---------------:|--------:|:-----------------|---------:|--------:|:-----------------|---------:|-----------------:|:--------------------|
| Qwen B G2 -> N2            | 0.591 | 0.483 |          0.551 | nan     | nan              |  nan     | nan     | nan              |  nan     |          nan     | nan                 |
| Qwen 3 single+ctx, G2 rule | 0.618 | 0.502 |          0.548 |   0.027 | [-0.008, +0.062] |    0.127 |   0.018 | [-0.025, +0.062] |    0.413 |           -0.003 | [-0.041, +0.033]    |

All vs A (single+ctx):

| system                       |   WF1 |   MF1 |   pred neutral |    dWF1 | dWF1 CI          |   dWF1 p |    dMF1 | dMF1 CI          |   dMF1 p |   dneutral share | dneutral share CI   |
|:-----------------------------|------:|------:|---------------:|--------:|:-----------------|---------:|--------:|:-----------------|---------:|-----------------:|:--------------------|
| Qwen A single+ctx            | 0.566 | 0.426 |          0.712 | nan     | nan              |  nan     | nan     | nan              |  nan     |          nan     | nan                 |
| Qwen B G2 -> N2              | 0.591 | 0.483 |          0.551 |   0.024 | [-0.013, +0.062] |    0.200 |   0.058 | [+0.005, +0.103] |    0.022 |           -0.161 | [-0.200, -0.122]    |
| Qwen 1 single+ctx gate -> N2 | 0.565 | 0.436 |          0.718 |  -0.001 | [-0.020, +0.017] |    0.882 |   0.011 | [-0.013, +0.034] |    0.388 |            0.006 | [+0.001, +0.012]    |
| Qwen 2 G2c -> N2             | 0.585 | 0.492 |          0.581 |   0.019 | [-0.020, +0.057] |    0.329 |   0.066 | [+0.001, +0.121] |    0.039 |           -0.132 | [-0.170, -0.092]    |
| Qwen 3 single+ctx, G2 rule   | 0.618 | 0.502 |          0.548 |   0.051 | [+0.023, +0.082] |    0.001 |   0.076 | [+0.017, +0.133] |    0.011 |           -0.164 | [-0.189, -0.139]    |

All vs B (G2 -> N2):

| system                       |   WF1 |   MF1 |   pred neutral |    dWF1 | dWF1 CI          |   dWF1 p |    dMF1 | dMF1 CI          |   dMF1 p |   dneutral share | dneutral share CI   |
|:-----------------------------|------:|------:|---------------:|--------:|:-----------------|---------:|--------:|:-----------------|---------:|-----------------:|:--------------------|
| Qwen B G2 -> N2              | 0.591 | 0.483 |          0.551 | nan     | nan              |  nan     | nan     | nan              |  nan     |          nan     | nan                 |
| Qwen A single+ctx            | 0.566 | 0.426 |          0.712 |  -0.024 | [-0.062, +0.013] |    0.200 |  -0.058 | [-0.103, -0.005] |    0.022 |            0.161 | [+0.122, +0.200]    |
| Qwen 1 single+ctx gate -> N2 | 0.565 | 0.436 |          0.718 |  -0.026 | [-0.058, +0.007] |    0.117 |  -0.047 | [-0.087, -0.002] |    0.033 |            0.167 | [+0.127, +0.206]    |
| Qwen 2 G2c -> N2             | 0.585 | 0.492 |          0.581 |  -0.005 | [-0.027, +0.015] |    0.605 |   0.008 | [-0.027, +0.037] |    0.617 |            0.030 | [+0.007, +0.053]    |
| Qwen 3 single+ctx, G2 rule   | 0.618 | 0.502 |          0.548 |   0.027 | [-0.008, +0.062] |    0.127 |   0.018 | [-0.025, +0.062] |    0.413 |           -0.003 | [-0.041, +0.033]    |

Neutral / not-neutral decision of each system:

| system (its neutral decision)   |   says neutral |   recall gold neutral |   recall gold emotional |   balanced acc |   emotion acc on gold-emotional lines it calls emotional |
|:--------------------------------|---------------:|----------------------:|------------------------:|---------------:|---------------------------------------------------------:|
| Qwen A single+ctx               |          0.712 |                 0.947 |                   0.464 |          0.706 |                                                    0.759 |
| Qwen B G2 -> N2                 |          0.551 |                 0.818 |                   0.650 |          0.734 |                                                    0.683 |
| Qwen 1 single+ctx gate -> N2    |          0.718 |                 0.947 |                   0.454 |          0.701 |                                                    0.765 |
| Qwen 2 G2c -> N2                |          0.581 |                 0.848 |                   0.620 |          0.734 |                                                    0.680 |
| Qwen 3 single+ctx, G2 rule      |          0.548 |                 0.842 |                   0.672 |          0.757 |                                                    0.708 |

Per-emotion F1:

| system                       |   anger |   disgust |   fear |     joy |   neutral |   sadness |   surprise |
|:-----------------------------|--------:|----------:|-------:|--------:|----------:|----------:|-----------:|
| Qwen A single+ctx            |   0.538 |     0.167 |  0.188 |   0.583 |     0.712 |     0.396 |      0.397 |
| Qwen B G2 -> N2              |   0.526 |     0.235 |  0.390 |   0.533 |     0.717 |     0.500 |      0.482 |
| Qwen 1 single+ctx gate -> N2 |   0.514 |     0.167 |  0.294 |   0.583 |     0.709 |     0.400 |      0.388 |
| Qwen 2 G2c -> N2             |   0.537 |     0.375 |  0.359 |   0.506 |     0.721 |     0.506 |      0.438 |
| Qwen 3 single+ctx, G2 rule   |   0.554 |     0.286 |  0.294 |   0.584 |     0.739 |     0.522 |      0.533 |
| support (gold count)         |  97.000 |    10.000 | 28.000 | 100.000 |   303.000 |    69.000 |     99.000 |

### 70B

Main: 3 vs B

| system                    |   WF1 |   MF1 |   pred neutral |    dWF1 | dWF1 CI          |   dWF1 p |    dMF1 | dMF1 CI          |   dMF1 p |   dneutral share | dneutral share CI   |
|:--------------------------|------:|------:|---------------:|--------:|:-----------------|---------:|--------:|:-----------------|---------:|-----------------:|:--------------------|
| 70B B G2 -> N2            | 0.655 | 0.545 |          0.416 | nan     | nan              |  nan     | nan     | nan              |  nan     |          nan     | nan                 |
| 70B 3 single+ctx, G2 rule | 0.668 | 0.574 |          0.424 |   0.012 | [-0.015, +0.039] |    0.377 |   0.029 | [-0.002, +0.058] |    0.061 |            0.007 | [-0.025, +0.039]    |

All vs A (single+ctx):

| system                      |   WF1 |   MF1 |   pred neutral |    dWF1 | dWF1 CI          |   dWF1 p |    dMF1 | dMF1 CI          |   dMF1 p |   dneutral share | dneutral share CI   |
|:----------------------------|------:|------:|---------------:|--------:|:-----------------|---------:|--------:|:-----------------|---------:|-----------------:|:--------------------|
| 70B A single+ctx            | 0.676 | 0.576 |          0.473 | nan     | nan              |  nan     | nan     | nan              |  nan     |          nan     | nan                 |
| 70B B G2 -> N2              | 0.655 | 0.545 |          0.416 |  -0.021 | [-0.050, +0.007] |    0.152 |  -0.031 | [-0.064, +0.003] |    0.069 |           -0.057 | [-0.090, -0.024]    |
| 70B 1 single+ctx gate -> N2 | 0.677 | 0.578 |          0.475 |   0.001 | [-0.008, +0.010] |    0.849 |   0.002 | [-0.010, +0.015] |    0.763 |            0.001 | [+0.000, +0.005]    |
| 70B 2 G2c -> N2             | 0.652 | 0.551 |          0.418 |  -0.024 | [-0.050, +0.001] |    0.071 |  -0.025 | [-0.053, +0.003] |    0.078 |           -0.055 | [-0.090, -0.021]    |
| 70B 3 single+ctx, G2 rule   | 0.668 | 0.574 |          0.424 |  -0.009 | [-0.029, +0.010] |    0.377 |  -0.002 | [-0.021, +0.017] |    0.820 |           -0.050 | [-0.070, -0.031]    |

All vs B (G2 -> N2):

| system                      |   WF1 |   MF1 |   pred neutral |    dWF1 | dWF1 CI          |   dWF1 p |    dMF1 | dMF1 CI          |   dMF1 p |   dneutral share | dneutral share CI   |
|:----------------------------|------:|------:|---------------:|--------:|:-----------------|---------:|--------:|:-----------------|---------:|-----------------:|:--------------------|
| 70B B G2 -> N2              | 0.655 | 0.545 |          0.416 | nan     | nan              |  nan     | nan     | nan              |  nan     |          nan     | nan                 |
| 70B A single+ctx            | 0.676 | 0.576 |          0.473 |   0.021 | [-0.007, +0.050] |    0.152 |   0.031 | [-0.003, +0.064] |    0.069 |            0.057 | [+0.024, +0.090]    |
| 70B 1 single+ctx gate -> N2 | 0.677 | 0.578 |          0.475 |   0.022 | [-0.005, +0.049] |    0.111 |   0.033 | [+0.001, +0.063] |    0.039 |            0.058 | [+0.026, +0.091]    |
| 70B 2 G2c -> N2             | 0.652 | 0.551 |          0.418 |  -0.003 | [-0.030, +0.025] |    0.820 |   0.006 | [-0.021, +0.035] |    0.680 |            0.001 | [-0.029, +0.034]    |
| 70B 3 single+ctx, G2 rule   | 0.668 | 0.574 |          0.424 |   0.012 | [-0.015, +0.039] |    0.377 |   0.029 | [-0.002, +0.058] |    0.061 |            0.007 | [-0.025, +0.039]    |

Neutral / not-neutral decision of each system:

| system (its neutral decision)   |   says neutral |   recall gold neutral |   recall gold emotional |   balanced acc |   emotion acc on gold-emotional lines it calls emotional |
|:--------------------------------|---------------:|----------------------:|------------------------:|---------------:|---------------------------------------------------------:|
| 70B A single+ctx                |          0.473 |                 0.799 |                   0.772 |          0.785 |                                                    0.759 |
| 70B B G2 -> N2                  |          0.416 |                 0.729 |                   0.819 |          0.774 |                                                    0.721 |
| 70B 1 single+ctx gate -> N2     |          0.475 |                 0.799 |                   0.769 |          0.784 |                                                    0.761 |
| 70B 2 G2c -> N2                 |          0.418 |                 0.729 |                   0.816 |          0.773 |                                                    0.714 |
| 70B 3 single+ctx, G2 rule       |          0.424 |                 0.736 |                   0.811 |          0.774 |                                                    0.749 |

Per-emotion F1:

| system                      |   anger |   disgust |   fear |     joy |   neutral |   sadness |   surprise |
|:----------------------------|--------:|----------:|-------:|--------:|----------:|----------:|-----------:|
| 70B A single+ctx            |   0.676 |     0.316 |  0.431 |   0.657 |     0.760 |     0.579 |      0.613 |
| 70B B G2 -> N2              |   0.639 |     0.238 |  0.357 |   0.638 |     0.740 |     0.636 |      0.568 |
| 70B 1 single+ctx gate -> N2 |   0.663 |     0.316 |  0.436 |   0.667 |     0.759 |     0.583 |      0.621 |
| 70B 2 G2c -> N2             |   0.652 |     0.245 |  0.433 |   0.604 |     0.739 |     0.637 |      0.548 |
| 70B 3 single+ctx, G2 rule   |   0.664 |     0.286 |  0.453 |   0.620 |     0.741 |     0.639 |      0.614 |
| support (gold count)        |  97.000 |    10.000 | 28.000 | 100.000 |   303.000 |    69.000 |     99.000 |

## sample (304 lines, gold neutral share 0.424)

### Qwen

Main: 3 vs B

| system                     |   WF1 |   MF1 |   pred neutral |    dWF1 | dWF1 CI          |   dWF1 p |    dMF1 | dMF1 CI          |   dMF1 p |   dneutral share | dneutral share CI   |
|:---------------------------|------:|------:|---------------:|--------:|:-----------------|---------:|--------:|:-----------------|---------:|-----------------:|:--------------------|
| Qwen B G2 -> N2            | 0.583 | 0.461 |          0.579 | nan     | nan              |  nan     | nan     | nan              |  nan     |          nan     | nan                 |
| Qwen 3 single+ctx, G2 rule | 0.614 | 0.494 |          0.556 |   0.031 | [-0.028, +0.090] |    0.298 |   0.033 | [-0.041, +0.097] |    0.350 |           -0.023 | [-0.085, +0.041]    |

All vs A (single+ctx):

| system                       |   WF1 |   MF1 |   pred neutral |    dWF1 | dWF1 CI          |   dWF1 p |    dMF1 | dMF1 CI          |   dMF1 p |   dneutral share | dneutral share CI   |
|:-----------------------------|------:|------:|---------------:|--------:|:-----------------|---------:|--------:|:-----------------|---------:|-----------------:|:--------------------|
| Qwen A single+ctx            | 0.579 | 0.397 |          0.724 | nan     | nan              |  nan     | nan     | nan              |  nan     |          nan     | nan                 |
| Qwen B G2 -> N2              | 0.583 | 0.461 |          0.579 |   0.004 | [-0.053, +0.064] |    0.897 |   0.064 | [-0.013, +0.135] |    0.094 |           -0.145 | [-0.207, -0.084]    |
| Qwen 1 single+ctx gate -> N2 | 0.570 | 0.406 |          0.730 |  -0.009 | [-0.046, +0.028] |    0.631 |   0.009 | [-0.039, +0.052] |    0.713 |            0.007 | [+0.000, +0.017]    |
| Qwen 2 G2c -> N2             | 0.574 | 0.474 |          0.595 |  -0.005 | [-0.064, +0.057] |    0.881 |   0.077 | [-0.029, +0.160] |    0.125 |           -0.128 | [-0.182, -0.069]    |
| Qwen 3 single+ctx, G2 rule   | 0.614 | 0.494 |          0.556 |   0.035 | [-0.006, +0.081] |    0.115 |   0.096 | [-0.001, +0.184] |    0.054 |           -0.168 | [-0.212, -0.125]    |

All vs B (G2 -> N2):

| system                       |   WF1 |   MF1 |   pred neutral |    dWF1 | dWF1 CI          |   dWF1 p |    dMF1 | dMF1 CI          |   dMF1 p |   dneutral share | dneutral share CI   |
|:-----------------------------|------:|------:|---------------:|--------:|:-----------------|---------:|--------:|:-----------------|---------:|-----------------:|:--------------------|
| Qwen B G2 -> N2              | 0.583 | 0.461 |          0.579 | nan     | nan              |  nan     | nan     | nan              |  nan     |          nan     | nan                 |
| Qwen A single+ctx            | 0.579 | 0.397 |          0.724 |  -0.004 | [-0.064, +0.053] |    0.897 |  -0.064 | [-0.135, +0.013] |    0.094 |            0.145 | [+0.084, +0.207]    |
| Qwen 1 single+ctx gate -> N2 | 0.570 | 0.406 |          0.730 |  -0.013 | [-0.061, +0.031] |    0.576 |  -0.055 | [-0.126, +0.007] |    0.114 |            0.151 | [+0.090, +0.214]    |
| Qwen 2 G2c -> N2             | 0.574 | 0.474 |          0.595 |  -0.009 | [-0.035, +0.020] |    0.540 |   0.013 | [-0.028, +0.038] |    0.494 |            0.016 | [-0.023, +0.055]    |
| Qwen 3 single+ctx, G2 rule   | 0.614 | 0.494 |          0.556 |   0.031 | [-0.028, +0.090] |    0.298 |   0.033 | [-0.041, +0.097] |    0.350 |           -0.023 | [-0.085, +0.041]    |

### 70B

Main: 3 vs B

| system                    |   WF1 |   MF1 |   pred neutral |    dWF1 | dWF1 CI          |   dWF1 p |    dMF1 | dMF1 CI          |   dMF1 p |   dneutral share | dneutral share CI   |
|:--------------------------|------:|------:|---------------:|--------:|:-----------------|---------:|--------:|:-----------------|---------:|-----------------:|:--------------------|
| 70B B G2 -> N2            | 0.652 | 0.562 |          0.434 | nan     | nan              |  nan     | nan     | nan              |  nan     |          nan     | nan                 |
| 70B 3 single+ctx, G2 rule | 0.657 | 0.590 |          0.424 |   0.005 | [-0.043, +0.047] |    0.823 |   0.028 | [-0.019, +0.082] |    0.257 |           -0.010 | [-0.059, +0.041]    |

All vs A (single+ctx):

| system                      |   WF1 |   MF1 |   pred neutral |    dWF1 | dWF1 CI          |   dWF1 p |    dMF1 | dMF1 CI          |   dMF1 p |   dneutral share | dneutral share CI   |
|:----------------------------|------:|------:|---------------:|--------:|:-----------------|---------:|--------:|:-----------------|---------:|-----------------:|:--------------------|
| 70B A single+ctx            | 0.675 | 0.603 |          0.484 | nan     | nan              |  nan     | nan     | nan              |  nan     |          nan     | nan                 |
| 70B B G2 -> N2              | 0.652 | 0.562 |          0.434 |  -0.023 | [-0.064, +0.023] |    0.304 |  -0.042 | [-0.104, +0.009] |    0.138 |           -0.049 | [-0.102, +0.000]    |
| 70B 1 single+ctx gate -> N2 | 0.675 | 0.602 |          0.484 |   0.001 | [-0.009, +0.012] |    0.909 |  -0.002 | [-0.011, +0.008] |    0.751 |            0.000 | [+0.000, +0.000]    |
| 70B 2 G2c -> N2             | 0.648 | 0.571 |          0.464 |  -0.026 | [-0.071, +0.017] |    0.235 |  -0.032 | [-0.073, +0.003] |    0.098 |           -0.020 | [-0.064, +0.024]    |
| 70B 3 single+ctx, G2 rule   | 0.657 | 0.590 |          0.424 |  -0.018 | [-0.049, +0.014] |    0.258 |  -0.013 | [-0.044, +0.014] |    0.360 |           -0.059 | [-0.096, -0.028]    |

All vs B (G2 -> N2):

| system                      |   WF1 |   MF1 |   pred neutral |    dWF1 | dWF1 CI          |   dWF1 p |    dMF1 | dMF1 CI          |   dMF1 p |   dneutral share | dneutral share CI   |
|:----------------------------|------:|------:|---------------:|--------:|:-----------------|---------:|--------:|:-----------------|---------:|-----------------:|:--------------------|
| 70B B G2 -> N2              | 0.652 | 0.562 |          0.434 | nan     | nan              |  nan     | nan     | nan              |  nan     |          nan     | nan                 |
| 70B A single+ctx            | 0.675 | 0.603 |          0.484 |   0.023 | [-0.023, +0.064] |    0.304 |   0.042 | [-0.009, +0.104] |    0.138 |            0.049 | [+0.000, +0.102]    |
| 70B 1 single+ctx gate -> N2 | 0.675 | 0.602 |          0.484 |   0.024 | [-0.022, +0.065] |    0.295 |   0.040 | [-0.009, +0.102] |    0.148 |            0.049 | [+0.000, +0.102]    |
| 70B 2 G2c -> N2             | 0.648 | 0.571 |          0.464 |  -0.003 | [-0.045, +0.039] |    0.871 |   0.009 | [-0.038, +0.068] |    0.732 |            0.030 | [-0.021, +0.082]    |
| 70B 3 single+ctx, G2 rule   | 0.657 | 0.590 |          0.424 |   0.005 | [-0.043, +0.047] |    0.823 |   0.028 | [-0.019, +0.082] |    0.257 |           -0.010 | [-0.059, +0.041]    |

## tune (402 lines, gold neutral share 0.433)

### Qwen

Main: 3 vs B

| system                     |   WF1 |   MF1 |   pred neutral |    dWF1 | dWF1 CI          |   dWF1 p |    dMF1 | dMF1 CI          |   dMF1 p |   dneutral share | dneutral share CI   |
|:---------------------------|------:|------:|---------------:|--------:|:-----------------|---------:|--------:|:-----------------|---------:|-----------------:|:--------------------|
| Qwen B G2 -> N2            | 0.597 | 0.498 |          0.530 | nan     | nan              |  nan     | nan     | nan              |  nan     |          nan     | nan                 |
| Qwen 3 single+ctx, G2 rule | 0.621 | 0.502 |          0.542 |   0.024 | [-0.019, +0.067] |    0.267 |   0.004 | [-0.043, +0.056] |    0.868 |            0.012 | [-0.034, +0.055]    |

All vs A (single+ctx):

| system                       |   WF1 |   MF1 |   pred neutral |    dWF1 | dWF1 CI          |   dWF1 p |    dMF1 | dMF1 CI          |   dMF1 p |   dneutral share | dneutral share CI   |
|:-----------------------------|------:|------:|---------------:|--------:|:-----------------|---------:|--------:|:-----------------|---------:|-----------------:|:--------------------|
| Qwen A single+ctx            | 0.556 | 0.449 |          0.704 | nan     | nan              |  nan     | nan     | nan              |  nan     |          nan     | nan                 |
| Qwen B G2 -> N2              | 0.597 | 0.498 |          0.530 |   0.041 | [-0.006, +0.090] |    0.096 |   0.050 | [-0.015, +0.106] |    0.100 |           -0.174 | [-0.225, -0.119]    |
| Qwen 1 single+ctx gate -> N2 | 0.560 | 0.462 |          0.709 |   0.004 | [-0.013, +0.023] |    0.650 |   0.013 | [-0.010, +0.040] |    0.310 |            0.005 | [+0.000, +0.013]    |
| Qwen 2 G2c -> N2             | 0.593 | 0.499 |          0.570 |   0.037 | [-0.013, +0.085] |    0.137 |   0.050 | [+0.004, +0.089] |    0.022 |           -0.134 | [-0.188, -0.077]    |
| Qwen 3 single+ctx, G2 rule   | 0.621 | 0.502 |          0.542 |   0.065 | [+0.026, +0.106] |    0.001 |   0.054 | [+0.000, +0.095] |    0.023 |           -0.162 | [-0.189, -0.132]    |

All vs B (G2 -> N2):

| system                       |   WF1 |   MF1 |   pred neutral |    dWF1 | dWF1 CI          |   dWF1 p |    dMF1 | dMF1 CI          |   dMF1 p |   dneutral share | dneutral share CI   |
|:-----------------------------|------:|------:|---------------:|--------:|:-----------------|---------:|--------:|:-----------------|---------:|-----------------:|:--------------------|
| Qwen B G2 -> N2              | 0.597 | 0.498 |          0.530 | nan     | nan              |  nan     | nan     | nan              |  nan     |          nan     | nan                 |
| Qwen A single+ctx            | 0.556 | 0.449 |          0.704 |  -0.041 | [-0.090, +0.006] |    0.096 |  -0.050 | [-0.106, +0.015] |    0.100 |            0.174 | [+0.119, +0.225]    |
| Qwen 1 single+ctx gate -> N2 | 0.560 | 0.462 |          0.709 |  -0.037 | [-0.082, +0.006] |    0.104 |  -0.036 | [-0.084, +0.021] |    0.160 |            0.179 | [+0.123, +0.231]    |
| Qwen 2 G2c -> N2             | 0.593 | 0.499 |          0.570 |  -0.004 | [-0.036, +0.023] |    0.780 |   0.001 | [-0.045, +0.049] |    0.980 |            0.040 | [+0.013, +0.067]    |
| Qwen 3 single+ctx, G2 rule   | 0.621 | 0.502 |          0.542 |   0.024 | [-0.019, +0.067] |    0.267 |   0.004 | [-0.043, +0.056] |    0.868 |            0.012 | [-0.034, +0.055]    |

### 70B

Main: 3 vs B

| system                    |   WF1 |   MF1 |   pred neutral |    dWF1 | dWF1 CI          |   dWF1 p |    dMF1 | dMF1 CI          |   dMF1 p |   dneutral share | dneutral share CI   |
|:--------------------------|------:|------:|---------------:|--------:|:-----------------|---------:|--------:|:-----------------|---------:|-----------------:|:--------------------|
| 70B B G2 -> N2            | 0.659 | 0.530 |          0.403 | nan     | nan              |  nan     | nan     | nan              |  nan     |          nan     | nan                 |
| 70B 3 single+ctx, G2 rule | 0.676 | 0.554 |          0.423 |   0.017 | [-0.017, +0.048] |    0.318 |   0.024 | [-0.015, +0.056] |    0.185 |            0.020 | [-0.021, +0.061]    |

All vs A (single+ctx):

| system                      |   WF1 |   MF1 |   pred neutral |    dWF1 | dWF1 CI          |   dWF1 p |    dMF1 | dMF1 CI          |   dMF1 p |   dneutral share | dneutral share CI   |
|:----------------------------|------:|------:|---------------:|--------:|:-----------------|---------:|--------:|:-----------------|---------:|-----------------:|:--------------------|
| 70B A single+ctx            | 0.677 | 0.547 |          0.465 | nan     | nan              |  nan     | nan     | nan              |  nan     |          nan     | nan                 |
| 70B B G2 -> N2              | 0.659 | 0.530 |          0.403 |  -0.018 | [-0.055, +0.020] |    0.357 |  -0.017 | [-0.057, +0.024] |    0.413 |           -0.062 | [-0.103, -0.020]    |
| 70B 1 single+ctx gate -> N2 | 0.677 | 0.550 |          0.468 |   0.001 | [-0.013, +0.014] |    0.890 |   0.004 | [-0.015, +0.022] |    0.698 |            0.002 | [+0.000, +0.008]    |
| 70B 2 G2c -> N2             | 0.656 | 0.536 |          0.383 |  -0.021 | [-0.051, +0.010] |    0.191 |  -0.010 | [-0.046, +0.025] |    0.570 |           -0.082 | [-0.126, -0.036]    |
| 70B 3 single+ctx, G2 rule   | 0.676 | 0.554 |          0.423 |  -0.001 | [-0.024, +0.020] |    0.940 |   0.007 | [-0.017, +0.030] |    0.541 |           -0.042 | [-0.066, -0.019]    |

All vs B (G2 -> N2):

| system                      |   WF1 |   MF1 |   pred neutral |    dWF1 | dWF1 CI          |   dWF1 p |    dMF1 | dMF1 CI          |   dMF1 p |   dneutral share | dneutral share CI   |
|:----------------------------|------:|------:|---------------:|--------:|:-----------------|---------:|--------:|:-----------------|---------:|-----------------:|:--------------------|
| 70B B G2 -> N2              | 0.659 | 0.530 |          0.403 | nan     | nan              |  nan     | nan     | nan              |  nan     |          nan     | nan                 |
| 70B A single+ctx            | 0.677 | 0.547 |          0.465 |   0.018 | [-0.020, +0.055] |    0.357 |   0.017 | [-0.024, +0.057] |    0.413 |            0.062 | [+0.020, +0.103]    |
| 70B 1 single+ctx gate -> N2 | 0.677 | 0.550 |          0.468 |   0.018 | [-0.014, +0.051] |    0.269 |   0.021 | [-0.018, +0.055] |    0.262 |            0.065 | [+0.023, +0.105]    |
| 70B 2 G2c -> N2             | 0.656 | 0.536 |          0.383 |  -0.003 | [-0.037, +0.034] |    0.869 |   0.007 | [-0.022, +0.035] |    0.640 |           -0.020 | [-0.058, +0.019]    |
| 70B 3 single+ctx, G2 rule   | 0.676 | 0.554 |          0.423 |   0.017 | [-0.017, +0.048] |    0.318 |   0.024 | [-0.015, +0.056] |    0.185 |            0.020 | [-0.021, +0.061]    |

## Runs

- qwen3_14b_nothink g2c: 706 rows, re-asked 0, still invalid 0, new cost $0.0090
- qwen3_14b_nothink single_ctx_g2rule: 706 rows, re-asked 8, still invalid 8, new cost $0.0343
- llama33_70b g2c: 706 rows, re-asked 1, still invalid 0, new cost $0.0148
- llama33_70b single_ctx_g2rule: 706 rows, re-asked 2, still invalid 1, new cost $0.0333
- Qwen g2c on the sample is the earlier gate-pilot log (logs/neutral_gate), not a new run. Lines still invalid after the re-ask take the first label word in the reply (as in single+ctx).

New spend logged under logs/why_split (smoke included): $0.0919 (cap $0.25).
