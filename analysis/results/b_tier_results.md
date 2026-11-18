# Tier B/C results

Runs found: 51. Logged API spend for these runs: $8.79. CIs: dialogue bootstrap (2000).

## Conditions

| cid              |   n |    wf1 |   wf1_lo |   wf1_hi |    mf1 |    acc |   R_neutral |   minority_recall |   pred_neutral |   parse_not_ok |   cost_usd |
|:-----------------|----:|-------:|---------:|---------:|-------:|-------:|------------:|------------------:|---------------:|---------------:|-----------:|
| LG-utt           | 700 | 0.5396 |   0.5014 |   0.5786 | 0.3797 | 0.5214 |      0.5668 |            0.3773 |         0.3371 |              7 |     0.0122 |
| LG-ctx           | 700 | 0.4394 |   0.3947 |   0.4851 | 0.3749 | 0.4357 |      0.3086 |            0.4503 |         0.1771 |              2 |     0.0161 |
| LG-bio           | 700 | 0.3783 |   0.3367 |   0.4214 | 0.3390 | 0.3971 |      0.2107 |            0.4470 |         0.1143 |              0 |     0.0161 |
| LG-ctx+bio       | 700 | 0.3806 |   0.3337 |   0.4317 | 0.3511 | 0.3943 |      0.2107 |            0.4449 |         0.1157 |              1 |     0.0173 |
| LG-council       | 700 | 0.4890 |   0.4462 |   0.5324 | 0.3595 | 0.4800 |      0.6083 |            0.3357 |         0.4329 |             10 |     0.3244 |
| LG-ctrl1         | 700 | 0.5181 |   0.4752 |   0.5575 | 0.4030 | 0.5200 |      0.6855 |            0.3616 |         0.5014 |             18 |     0.0815 |
| LG-ctrl2         | 700 | 0.5171 |   0.4732 |   0.5580 | 0.3924 | 0.5200 |      0.6944 |            0.3451 |         0.5086 |             19 |     0.0815 |
| LG-ctrl3         | 700 | 0.5145 |   0.4709 |   0.5548 | 0.3967 | 0.5171 |      0.6884 |            0.3549 |         0.5057 |             18 |     0.0815 |
| LG-norule-inv    | 700 | 0.4544 |   0.4118 |   0.4964 | 0.3690 | 0.4271 |      0.4065 |            0.4589 |         0.2586 |             44 |     0.0733 |
| LG-rm-neutral    | 700 | 0.4892 |   0.4415 |   0.5337 | 0.3762 | 0.4700 |      0.5401 |            0.3934 |         0.3657 |             27 |     0.0806 |
| LG-rm-challenge  | 700 | 0.4773 |   0.4364 |   0.5161 | 0.3588 | 0.4543 |      0.5134 |            0.3747 |         0.3500 |             11 |     0.0801 |
| LG-rm-exceptions | 700 | 0.5190 |   0.4748 |   0.5593 | 0.3868 | 0.5314 |      0.7448 |            0.3296 |         0.5757 |             13 |     0.0734 |
| LG-rm-all        | 700 | 0.4722 |   0.4292 |   0.5163 | 0.3850 | 0.4514 |      0.4659 |            0.4520 |         0.3114 |             30 |     0.0727 |
| LG-no-prior      | 700 | 0.4870 |   0.4397 |   0.5310 | 0.3713 | 0.4700 |      0.5341 |            0.3822 |         0.3671 |             24 |     0.0781 |
| LG-packet-only   | 700 | 0.5107 |   0.4650 |   0.5556 | 0.3792 | 0.5286 |      0.7567 |            0.3080 |         0.5900 |             17 |     0.0791 |
| LG-loo-ctx       | 700 | 0.5036 |   0.4642 |   0.5421 | 0.3773 | 0.5100 |      0.7003 |            0.3289 |         0.5386 |             27 |     0.0766 |
| LG-loo-emp       | 700 | 0.5047 |   0.4624 |   0.5453 | 0.3798 | 0.5029 |      0.6409 |            0.3438 |         0.4643 |             10 |     0.0758 |
| LG-loo-shf       | 700 | 0.4593 |   0.4140 |   0.5033 | 0.3251 | 0.4843 |      0.7418 |            0.2485 |         0.6086 |             24 |     0.0767 |
| LG-loo-soc       | 700 | 0.4869 |   0.4441 |   0.5281 | 0.3482 | 0.4729 |      0.5935 |            0.3270 |         0.4200 |             21 |     0.0762 |
| QT-utt           | 700 | 0.5018 |   0.4468 |   0.5568 | 0.3384 | 0.5729 |      0.9614 |            0.1840 |         0.8286 |              1 |     0.0664 |
| QT-ctx           | 700 | 0.4991 |   0.4513 |   0.5458 | 0.3184 | 0.5671 |      0.9466 |            0.1713 |         0.8114 |              1 |     0.0860 |
| QT-bio           | 700 | 0.4656 |   0.4124 |   0.5203 | 0.3030 | 0.5500 |      0.9585 |            0.1578 |         0.8400 |              1 |     0.0905 |
| QT-ctx+bio       | 700 | 0.5200 |   0.4710 |   0.5684 | 0.3548 | 0.5871 |      0.9674 |            0.2000 |         0.8100 |              3 |     0.0967 |
| QT-council       | 700 | 0.5299 |   0.4820 |   0.5758 | 0.3860 | 0.5914 |      0.9377 |            0.2584 |         0.7600 |              2 |     1.1940 |
| QN-utt           | 700 | 0.5780 |   0.5300 |   0.6287 | 0.4152 | 0.6229 |      0.9525 |            0.2622 |         0.7443 |              6 |     0.0277 |
| QN-ctx           | 700 | 0.5974 |   0.5551 |   0.6412 | 0.4560 | 0.6200 |      0.8457 |            0.3466 |         0.6300 |             10 |     0.0391 |
| QN-bio           | 700 | 0.5635 |   0.5254 |   0.6077 | 0.4254 | 0.5771 |      0.7715 |            0.3534 |         0.5571 |             10 |     0.0384 |
| QN-ctx+bio       | 700 | 0.5809 |   0.5420 |   0.6241 | 0.4603 | 0.5971 |      0.7893 |            0.3783 |         0.5757 |              9 |     0.0419 |
| QN-council       | 700 | 0.5284 |   0.4864 |   0.5725 | 0.3906 | 0.5729 |      0.8813 |            0.2738 |         0.6971 |              3 |     0.8049 |
| QT-ctrl1         | 700 | 0.5259 |   0.4809 |   0.5688 | 0.3766 | 0.5857 |      0.9258 |            0.2512 |         0.7543 |              0 |     0.2704 |
| QT-ctrl2         | 700 | 0.5207 |   0.4779 |   0.5624 | 0.3792 | 0.5829 |      0.9288 |            0.2529 |         0.7571 |              0 |     0.2695 |
| QT-rm-all        | 700 | 0.5585 |   0.5188 |   0.5988 | 0.4226 | 0.5986 |      0.8991 |            0.3104 |         0.6929 |              2 |     0.2486 |
| QT-no-prior      | 700 | 0.5361 |   0.4948 |   0.5775 | 0.3933 | 0.5943 |      0.9318 |            0.2673 |         0.7500 |              1 |     0.2671 |
| QT-norule-inv    | 700 | 0.5573 |   0.5196 |   0.5961 | 0.4156 | 0.5886 |      0.8576 |            0.3226 |         0.6543 |              2 |     0.2541 |
| QT-loo-ctx       | 700 | 0.4997 |   0.4541 |   0.5443 | 0.3499 | 0.5700 |      0.9318 |            0.2245 |         0.7771 |              4 |     0.2606 |
| QT-loo-emp       | 700 | 0.4976 |   0.4477 |   0.5451 | 0.3429 | 0.5700 |      0.9407 |            0.2208 |         0.7857 |              1 |     0.2581 |
| QT-loo-shf       | 700 | 0.5059 |   0.4582 |   0.5516 | 0.3679 | 0.5771 |      0.9407 |            0.2397 |         0.7800 |              1 |     0.2591 |
| QT-loo-soc       | 700 | 0.5176 |   0.4708 |   0.5626 | 0.3753 | 0.5771 |      0.9169 |            0.2540 |         0.7414 |              2 |     0.2623 |
| L70-utt          | 700 | 0.6253 |   0.5845 |   0.6711 | 0.4906 | 0.6314 |      0.8012 |            0.4278 |         0.5343 |              1 |     0.0278 |
| L70-ctx          | 700 | 0.6435 |   0.6061 |   0.6815 | 0.5443 | 0.6486 |      0.7953 |            0.4953 |         0.5286 |              1 |     0.0370 |
| L70-bio          | 700 | 0.6159 |   0.5761 |   0.6601 | 0.4930 | 0.6157 |      0.7537 |            0.4577 |         0.4900 |              3 |     0.0374 |
| L70-ctx+bio      | 700 | 0.6278 |   0.5913 |   0.6667 | 0.5294 | 0.6286 |      0.7448 |            0.5010 |         0.4900 |              1 |     0.0395 |
| L70-council      | 700 | 0.5468 |   0.5104 |   0.5868 | 0.4355 | 0.5657 |      0.7507 |            0.4130 |         0.5471 |             16 |     0.7725 |
| L70-ctrl1        | 700 | 0.5495 |   0.5107 |   0.5879 | 0.4434 | 0.5657 |      0.7418 |            0.4263 |         0.5329 |             17 |     0.2043 |
| L70-ctrl2        | 700 | 0.5388 |   0.4997 |   0.5782 | 0.4178 | 0.5586 |      0.7448 |            0.3879 |         0.5529 |             22 |     0.2044 |
| L70-rm-all       | 700 | 0.5155 |   0.4750 |   0.5568 | 0.4082 | 0.5100 |      0.5757 |            0.4496 |         0.4071 |            112 |     0.1858 |
| L70-no-prior     | 700 | 0.5358 |   0.4958 |   0.5766 | 0.4228 | 0.5414 |      0.6617 |            0.4289 |         0.4729 |             27 |     0.1953 |
| QN-ctrl1         | 700 | 0.5220 |   0.4797 |   0.5664 | 0.3835 | 0.5657 |      0.8694 |            0.2778 |         0.6900 |              3 |     0.2033 |
| QN-rm-all        | 700 | 0.5354 |   0.4968 |   0.5746 | 0.4065 | 0.5414 |      0.7359 |            0.3592 |         0.5543 |              9 |     0.1816 |
| QN-no-prior      | 700 | 0.5213 |   0.4771 |   0.5649 | 0.3915 | 0.5600 |      0.8457 |            0.2923 |         0.6800 |              4 |     0.1954 |
| QN-loo-shf       | 700 | 0.5016 |   0.4549 |   0.5449 | 0.3495 | 0.5500 |      0.8754 |            0.2423 |         0.7100 |              4 |     0.1923 |

## Noise floor (identical re-runs)

| controls                     |   wf1_mean |   wf1_range |   label_agreement |
|:-----------------------------|-----------:|------------:|------------------:|
| LG-ctrl1, LG-ctrl2, LG-ctrl3 |     0.5166 |      0.0036 |            0.9848 |
| QT-ctrl1, QT-ctrl2           |     0.5233 |      0.0052 |            0.9729 |
| L70-ctrl1, L70-ctrl2         |     0.5442 |      0.0108 |            0.9343 |

## Paired comparisons (b - a)

| question                                                        | a           | b                |   d_wf1 |      lo |      hi | sig   |      p |   p_perc |   d_mf1 |   d_R_neutral |   d_minority_recall |   agreement |
|:----------------------------------------------------------------|:------------|:-----------------|--------:|--------:|--------:|:------|-------:|---------:|--------:|--------------:|--------------------:|------------:|
| Q1 contamination: +ctx (LG)                                     | LG-utt      | LG-ctx           | -0.1002 | -0.1418 | -0.0622 | True  | 0.0000 |   0.0005 | -0.0049 |       -0.2582 |              0.0729 |      0.6300 |
| Q1 contamination: +bio (LG)                                     | LG-utt      | LG-bio           | -0.1613 | -0.2014 | -0.1200 | True  | 0.0000 |   0.0005 | -0.0407 |       -0.3561 |              0.0696 |      0.5857 |
| Q1 contamination: +ctx+bio (LG)                                 | LG-utt      | LG-ctx+bio       | -0.1591 | -0.2024 | -0.1156 | True  | 0.0000 |   0.0005 | -0.0287 |       -0.3561 |              0.0676 |      0.5543 |
| Q1 contamination: +ctx (QN)                                     | QN-utt      | QN-ctx           |  0.0194 | -0.0135 |  0.0523 | False | 0.2421 |   0.2220 |  0.0408 |       -0.1068 |              0.0844 |      0.8000 |
| Q1 contamination: +bio (QN)                                     | QN-utt      | QN-bio           | -0.0145 | -0.0483 |  0.0223 | False | 0.4183 |   0.4780 |  0.0102 |       -0.1810 |              0.0913 |      0.7200 |
| Q1 contamination: +ctx+bio (QN)                                 | QN-utt      | QN-ctx+bio       |  0.0029 | -0.0375 |  0.0426 | False | 0.8891 |   0.8200 |  0.0451 |       -0.1632 |              0.1161 |      0.7329 |
| Q1 contamination: +ctx (QT)                                     | QT-utt      | QT-ctx           | -0.0027 | -0.0337 |  0.0282 | False | 0.8658 |   0.8960 | -0.0200 |       -0.0148 |             -0.0128 |      0.8557 |
| Q1 contamination: +bio (QT)                                     | QT-utt      | QT-bio           | -0.0362 | -0.0659 | -0.0048 | True  | 0.0197 |   0.0290 | -0.0354 |       -0.0030 |             -0.0262 |      0.8414 |
| Q1 contamination: +ctx+bio (QT)                                 | QT-utt      | QT-ctx+bio       |  0.0182 | -0.0150 |  0.0510 | False | 0.2868 |   0.2880 |  0.0164 |        0.0059 |              0.0159 |      0.8443 |
| Q1 contamination: +ctx (L70)                                    | L70-utt     | L70-ctx          |  0.0182 | -0.0139 |  0.0492 | False | 0.2556 |   0.2760 |  0.0537 |       -0.0059 |              0.0676 |      0.7714 |
| Q1 contamination: +bio (L70)                                    | L70-utt     | L70-bio          | -0.0094 | -0.0387 |  0.0195 | False | 0.5261 |   0.5670 |  0.0023 |       -0.0475 |              0.0299 |      0.7786 |
| Q1 contamination: +ctx+bio (L70)                                | L70-utt     | L70-ctx+bio      |  0.0025 | -0.0317 |  0.0356 | False | 0.8812 |   0.8890 |  0.0387 |       -0.0564 |              0.0732 |      0.7329 |
| Q1 old leaky context baseline -> fixed context baseline (Llama) | L-ctx       | LG-ctx           | -0.0135 | -0.0391 |  0.0139 | False | 0.3130 |   0.3170 | -0.0203 |       -0.0148 |             -0.0241 |      0.8671 |
| Q1 old 5-turn ctx+bio -> 3-turn ctx+bio (Llama)                 | L-ctx+bio   | LG-ctx+bio       |  0.0051 | -0.0101 |  0.0215 | False | 0.5329 |   0.5150 |  0.0020 |        0.0030 |              0.0056 |      0.9029 |
| Q2 thinking on vs off: utt                                      | QN-utt      | QT-utt           | -0.0762 | -0.1081 | -0.0433 | True  | 0.0000 |   0.0010 | -0.0768 |        0.0089 |             -0.0781 |      0.8429 |
| Q2 thinking on vs off: ctx                                      | QN-ctx      | QT-ctx           | -0.0984 | -0.1322 | -0.0675 | True  | 0.0000 |   0.0005 | -0.1376 |        0.1009 |             -0.1753 |      0.7629 |
| Q2 thinking on vs off: bio                                      | QN-bio      | QT-bio           | -0.0980 | -0.1381 | -0.0597 | True  | 0.0000 |   0.0005 | -0.1224 |        0.1869 |             -0.1956 |      0.6786 |
| Q2 thinking on vs off: ctx+bio                                  | QN-ctx+bio  | QT-ctx+bio       | -0.0609 | -0.1003 | -0.0221 | True  | 0.0026 |   0.0030 | -0.1055 |        0.1780 |             -0.1783 |      0.7286 |
| Q2 thinking on vs off: council                                  | QN-council  | QT-council       |  0.0015 | -0.0311 |  0.0334 | False | 0.9303 |   0.8900 | -0.0046 |        0.0564 |             -0.0153 |      0.8214 |
| Q3 council vs same-information single prompt (LG)               | LG-ctx+bio  | LG-council       |  0.1085 |  0.0540 |  0.1632 | True  | 0.0001 |   0.0005 |  0.0084 |        0.3976 |             -0.1092 |      0.4429 |
| Q3 council vs utterance-only (LG)                               | LG-utt      | LG-council       | -0.0506 | -0.0927 | -0.0113 | True  | 0.0133 |   0.0120 | -0.0202 |        0.0415 |             -0.0416 |      0.5057 |
| Q3 council vs same-information single prompt (QN)               | QN-ctx+bio  | QN-council       | -0.0525 | -0.0945 | -0.0138 | True  | 0.0106 |   0.0080 | -0.0697 |        0.0920 |             -0.1045 |      0.6757 |
| Q3 council vs utterance-only (QN)                               | QN-utt      | QN-council       | -0.0496 | -0.0859 | -0.0133 | True  | 0.0077 |   0.0110 | -0.0246 |       -0.0712 |              0.0116 |      0.7500 |
| Q3 council vs same-information single prompt (QT)               | QT-ctx+bio  | QT-council       |  0.0099 | -0.0257 |  0.0459 | False | 0.5798 |   0.5710 |  0.0311 |       -0.0297 |              0.0585 |      0.8100 |
| Q3 council vs utterance-only (QT)                               | QT-utt      | QT-council       |  0.0281 | -0.0142 |  0.0691 | False | 0.1958 |   0.2110 |  0.0475 |       -0.0237 |              0.0744 |      0.7971 |
| Q3 council vs same-information single prompt (L70)              | L70-ctx+bio | L70-council      | -0.0810 | -0.1191 | -0.0420 | True  | 0.0000 |   0.0005 | -0.0938 |        0.0059 |             -0.0880 |      0.6371 |
| Q3 council vs utterance-only (L70)                              | L70-utt     | L70-council      | -0.0784 | -0.1179 | -0.0406 | True  | 0.0001 |   0.0005 | -0.0551 |       -0.0504 |             -0.0148 |      0.6343 |
| Q4 noise: control repeat 1 vs 2 (Llama)                         | LG-ctrl1    | LG-ctrl2         | -0.0010 | -0.0109 |  0.0088 | False | 0.8503 |   0.9270 | -0.0106 |        0.0089 |             -0.0166 |      0.9771 |
| Q4 noise: control repeat 1 vs 3 (Llama)                         | LG-ctrl1    | LG-ctrl3         | -0.0036 | -0.0114 |  0.0039 | False | 0.3578 |   0.3860 | -0.0063 |        0.0030 |             -0.0067 |      0.9857 |
| Q4 noise: control repeat 1 vs 2 (Qwen think)                    | QT-ctrl1    | QT-ctrl2         | -0.0052 | -0.0155 |  0.0051 | False | 0.3357 |   0.3400 |  0.0026 |        0.0030 |              0.0017 |      0.9729 |
| Q4 original Groq council vs same-host aggregator re-run         | L-council   | LG-ctrl1         |  0.0118 | -0.0024 |  0.0265 | False | 0.1019 |   0.1040 |  0.0293 |        0.0030 |              0.0394 |      0.9443 |
| Q4 original Groq council vs full end-to-end re-run              | L-council   | LG-council       | -0.0173 | -0.0513 |  0.0166 | False | 0.3282 |   0.3210 | -0.0143 |       -0.0742 |              0.0135 |      0.6071 |
| Q4 Qwen think council vs aggregator re-run                      | QT-council  | QT-ctrl1         | -0.0040 | -0.0145 |  0.0078 | False | 0.4880 |   0.4830 | -0.0094 |       -0.0119 |             -0.0072 |      0.9714 |
| Q4 noise: control repeat 1 vs 2 (Llama 70B)                     | L70-ctrl1   | L70-ctrl2        | -0.0108 | -0.0247 |  0.0034 | False | 0.1364 |   0.1450 | -0.0257 |        0.0030 |             -0.0384 |      0.9343 |
| Q4 Llama 70B council vs aggregator re-run                       | L70-council | L70-ctrl1        |  0.0027 | -0.0128 |  0.0178 | False | 0.7239 |   0.7060 |  0.0079 |       -0.0089 |              0.0133 |      0.9329 |
| Q4 Qwen no-think council vs aggregator re-run                   | QN-council  | QN-ctrl1         | -0.0064 | -0.0145 |  0.0011 | False | 0.1087 |   0.0940 | -0.0070 |       -0.0119 |              0.0040 |      0.9871 |
| Scale: 8B -> 70B, utterance only                                | LG-utt      | L70-utt          |  0.0856 |  0.0499 |  0.1267 | True  | 0.0000 |   0.0005 |  0.1109 |        0.2344 |              0.0505 |      0.6671 |
| Scale: 8B -> 70B, full council                                  | LG-council  | L70-council      |  0.0578 |  0.0191 |  0.0960 | True  | 0.0033 |   0.0050 |  0.0760 |        0.1424 |              0.0772 |      0.5886 |
| Q5 norule-inv vs same-host control (LG)                         | LG-ctrl1    | LG-norule-inv    | -0.0637 | -0.1003 | -0.0256 | True  | 0.0009 |   0.0005 | -0.0340 |       -0.2789 |              0.0973 |      0.6171 |
| Q5 rm-neutral vs same-host control (LG)                         | LG-ctrl1    | LG-rm-neutral    | -0.0289 | -0.0577 |  0.0001 | False | 0.0506 |   0.0520 | -0.0267 |       -0.1454 |              0.0318 |      0.7343 |
| Q5 rm-challenge vs same-host control (LG)                       | LG-ctrl1    | LG-rm-challenge  | -0.0408 | -0.0687 | -0.0114 | True  | 0.0050 |   0.0050 | -0.0442 |       -0.1721 |              0.0131 |      0.7114 |
| Q5 rm-exceptions vs same-host control (LG)                      | LG-ctrl1    | LG-rm-exceptions |  0.0009 | -0.0255 |  0.0293 | False | 0.9476 |   0.9660 | -0.0161 |        0.0593 |             -0.0320 |      0.7757 |
| Q5 rm-all vs same-host control (LG)                             | LG-ctrl1    | LG-rm-all        | -0.0459 | -0.0770 | -0.0136 | True  | 0.0043 |   0.0030 | -0.0179 |       -0.2196 |              0.0904 |      0.6714 |
| Q5 no-prior vs same-host control (LG)                           | LG-ctrl1    | LG-no-prior      | -0.0311 | -0.0600 | -0.0016 | True  | 0.0377 |   0.0400 | -0.0317 |       -0.1513 |              0.0206 |      0.7114 |
| Q5 packet-only vs same-host control (LG)                        | LG-ctrl1    | LG-packet-only   | -0.0074 | -0.0356 |  0.0219 | False | 0.6170 |   0.6490 | -0.0238 |        0.0712 |             -0.0537 |      0.7671 |
| Q5 loo-ctx vs same-host control (LG)                            | LG-ctrl1    | LG-loo-ctx       | -0.0144 | -0.0404 |  0.0136 | False | 0.2940 |   0.3240 | -0.0257 |        0.0148 |             -0.0327 |      0.7643 |
| Q5 loo-emp vs same-host control (LG)                            | LG-ctrl1    | LG-loo-emp       | -0.0134 | -0.0389 |  0.0127 | False | 0.3159 |   0.3200 | -0.0232 |       -0.0445 |             -0.0179 |      0.7286 |
| Q5 loo-shf vs same-host control (LG)                            | LG-ctrl1    | LG-loo-shf       | -0.0588 | -0.0954 | -0.0240 | True  | 0.0011 |   0.0010 | -0.0779 |        0.0564 |             -0.1131 |      0.7043 |
| Q5 loo-soc vs same-host control (LG)                            | LG-ctrl1    | LG-loo-soc       | -0.0312 | -0.0595 | -0.0032 | True  | 0.0293 |   0.0240 | -0.0547 |       -0.0920 |             -0.0346 |      0.7271 |
| Q5 norule-inv vs same-host control (QT)                         | QT-ctrl1    | QT-norule-inv    |  0.0314 |  0.0112 |  0.0539 | True  | 0.0038 |   0.0010 |  0.0390 |       -0.0682 |              0.0714 |      0.8700 |
| Q5 rm-all vs same-host control (QT)                             | QT-ctrl1    | QT-rm-all        |  0.0326 |  0.0117 |  0.0546 | True  | 0.0027 |   0.0020 |  0.0460 |       -0.0267 |              0.0592 |      0.8986 |
| Q5 no-prior vs same-host control (QT)                           | QT-ctrl1    | QT-no-prior      |  0.0102 | -0.0067 |  0.0277 | False | 0.2513 |   0.2490 |  0.0167 |        0.0059 |              0.0161 |      0.9571 |
| Q5 loo-ctx vs same-host control (QT)                            | QT-ctrl1    | QT-loo-ctx       | -0.0262 | -0.0445 | -0.0099 | True  | 0.0026 |   0.0010 | -0.0267 |        0.0059 |             -0.0267 |      0.9314 |
| Q5 loo-emp vs same-host control (QT)                            | QT-ctrl1    | QT-loo-emp       | -0.0283 | -0.0474 | -0.0094 | True  | 0.0040 |   0.0030 | -0.0337 |        0.0148 |             -0.0305 |      0.9329 |
| Q5 loo-shf vs same-host control (QT)                            | QT-ctrl1    | QT-loo-shf       | -0.0200 | -0.0406 | -0.0008 | True  | 0.0534 |   0.0430 | -0.0087 |        0.0148 |             -0.0115 |      0.9357 |
| Q5 loo-soc vs same-host control (QT)                            | QT-ctrl1    | QT-loo-soc       | -0.0083 | -0.0246 |  0.0076 | False | 0.3122 |   0.3030 | -0.0013 |       -0.0089 |              0.0028 |      0.9600 |
| Q5 rm-all vs same-host control (QN)                             | QN-ctrl1    | QN-rm-all        |  0.0135 | -0.0134 |  0.0394 | False | 0.3114 |   0.3090 |  0.0229 |       -0.1335 |              0.0814 |      0.8257 |
| Q5 no-prior vs same-host control (QN)                           | QN-ctrl1    | QN-no-prior      | -0.0007 | -0.0194 |  0.0169 | False | 0.9422 |   0.9210 |  0.0080 |       -0.0237 |              0.0146 |      0.9186 |
| Q5 loo-shf vs same-host control (QN)                            | QN-ctrl1    | QN-loo-shf       | -0.0203 | -0.0381 | -0.0030 | True  | 0.0250 |   0.0210 | -0.0341 |        0.0059 |             -0.0355 |      0.9071 |
| Q5 rm-all vs same-host control (L70)                            | L70-ctrl1   | L70-rm-all       | -0.0341 | -0.0606 | -0.0065 | True  | 0.0132 |   0.0160 | -0.0352 |       -0.1662 |              0.0233 |      0.8214 |
| Q5 no-prior vs same-host control (L70)                          | L70-ctrl1   | L70-no-prior     | -0.0138 | -0.0325 |  0.0080 | False | 0.1941 |   0.2000 | -0.0206 |       -0.0801 |              0.0026 |      0.8814 |
| Q5 old OpenRouter ablation vs same-host Groq re-run: norule-inv | L-norule    | LG-norule-inv    |  0.0130 | -0.0166 |  0.0432 | False | 0.3920 |   0.3660 | -0.0011 |        0.0148 |              0.0039 |      0.7700 |
| Q5 old OpenRouter ablation vs same-host Groq re-run: loo-ctx    | L-loo-ctx   | LG-loo-ctx       |  0.0110 | -0.0171 |  0.0369 | False | 0.4157 |   0.4310 |  0.0386 |       -0.0356 |              0.0687 |      0.7571 |
| Q5 old OpenRouter ablation vs same-host Groq re-run: loo-emp    | L-loo-emp   | LG-loo-emp       | -0.0067 | -0.0371 |  0.0238 | False | 0.6647 |   0.6810 |  0.0115 |       -0.0534 |              0.0362 |      0.7500 |
| Q5 old OpenRouter ablation vs same-host Groq re-run: loo-shf    | L-loo-shf   | LG-loo-shf       | -0.0030 | -0.0298 |  0.0201 | False | 0.8149 |   0.8040 |  0.0228 |       -0.0415 |              0.0388 |      0.7671 |
| Q5 old OpenRouter ablation vs same-host Groq re-run: loo-soc    | L-loo-soc   | LG-loo-soc       |  0.0203 | -0.0094 |  0.0498 | False | 0.1911 |   0.1910 |  0.0184 |       -0.0475 |              0.0498 |      0.6871 |

## Q6 -- council vs specialist vote on the new councils

| council     |   council_wf1 |   plain_vote_wf1 |   cv_tuned_vote_wf1 |   cv_sd |   gap_to_vote_frontier |   follow_plurality |   overrides_helpful |   overrides_harmful |   override_from_neutral |   errors_with_a_right_specialist |
|:------------|--------------:|-----------------:|--------------------:|--------:|-----------------------:|-------------------:|--------------------:|--------------------:|------------------------:|---------------------------------:|
| LG-council  |        0.4890 |           0.4593 |              0.4777 |  0.0271 |                 0.0140 |             0.6214 |                  79 |                  93 |                     167 |                           0.6291 |
| QN-council  |        0.5284 |           0.5017 |              0.5261 |  0.0220 |                 0.0332 |             0.8143 |                  52 |                  32 |                     111 |                           0.4247 |
| QT-council  |        0.5299 |           0.5105 |              0.5276 |  0.0224 |                 0.0011 |             0.8786 |                  42 |                  17 |                      80 |                           0.3182 |
| L70-council |        0.5468 |           0.5128 |              0.5462 |  0.0236 |                 0.0121 |             0.7314 |                  65 |                  66 |                     176 |                           0.4572 |

## Specialists in the new councils

| council     | specialist               |   acc |   pred_neutral |   wf1 |
|:------------|:-------------------------|------:|---------------:|------:|
| LG-council  | character_profiler       | 0.511 |          0.936 | 0.384 |
| LG-council  | relational_graph_manager | 0.487 |          0.601 | 0.449 |
| LG-council  | social_dynamics_expert   | 0.491 |          0.599 | 0.453 |
| LG-council  | context_manager          | 0.359 |          0.254 | 0.388 |
| LG-council  | emotional_shift_detector | 0.494 |          0.430 | 0.501 |
| LG-council  | empathy_reasoner         | 0.254 |          0.281 | 0.255 |
| QN-council  | character_profiler       | 0.520 |          0.931 | 0.401 |
| QN-council  | relational_graph_manager | 0.526 |          0.831 | 0.441 |
| QN-council  | social_dynamics_expert   | 0.537 |          0.806 | 0.466 |
| QN-council  | context_manager          | 0.501 |          0.537 | 0.494 |
| QN-council  | emotional_shift_detector | 0.561 |          0.656 | 0.529 |
| QN-council  | empathy_reasoner         | 0.407 |          0.450 | 0.418 |
| QT-council  | character_profiler       | 0.540 |          0.870 | 0.439 |
| QT-council  | relational_graph_manager | 0.517 |          0.910 | 0.403 |
| QT-council  | social_dynamics_expert   | 0.559 |          0.857 | 0.473 |
| QT-council  | context_manager          | 0.567 |          0.740 | 0.514 |
| QT-council  | emotional_shift_detector | 0.574 |          0.729 | 0.530 |
| QT-council  | empathy_reasoner         | 0.566 |          0.681 | 0.522 |
| L70-council | character_profiler       | 0.549 |          0.880 | 0.442 |
| L70-council | relational_graph_manager | 0.549 |          0.826 | 0.476 |
| L70-council | social_dynamics_expert   | 0.560 |          0.784 | 0.497 |
| L70-council | context_manager          | 0.549 |          0.497 | 0.535 |
| L70-council | emotional_shift_detector | 0.557 |          0.597 | 0.531 |
| L70-council | empathy_reasoner         | 0.494 |          0.549 | 0.475 |
