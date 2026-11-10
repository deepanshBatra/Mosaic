# A3 -- Neutral vs minority-class operating curve

Vote rule: each class scored by the (confidence-weighted or count) votes of the 6 specialists; a bias b is added to neutral; argmax wins (ties -> earlier label in alphabetical order). b in [-4, 4].

## Where each system sits

`gap_to_vote_frontier` > 0: the system recovers more minority recall than the specialist vote does at the same neutral recall (it adds information); < 0: it sits below the curve (it loses information).

| model                | cid       | kind          |   R_neutral |   minority_recall |   wf1 |   mf1 |   gap_to_vote_frontier |
|:---------------------|:----------|:--------------|------------:|------------------:|------:|------:|-----------------------:|
| Llama-3.1-8B         | L-council | aggregator    |       0.682 |             0.322 | 0.506 | 0.374 |                  0.003 |
| Llama-3.1-8B         | L-agg70B  | aggregator    |       0.599 |             0.366 | 0.509 | 0.381 |                  0.010 |
| Llama-3.1-8B         | L-norule  | aggregator    |       0.392 |             0.455 | 0.441 | 0.370 |                  0.045 |
| Llama-3.1-8B         | L-utt     | single prompt |       0.576 |             0.402 | 0.553 | 0.400 |                  0.038 |
| Llama-3.1-8B         | L-ctx     | single prompt |       0.323 |             0.474 | 0.453 | 0.395 |                  0.025 |
| Llama-3.1-8B         | L-ctx+bio | single prompt |       0.208 |             0.439 | 0.375 | 0.349 |                 -0.021 |
| Qwen3-VL-8B-Thinking | Q-council | aggregator    |       0.769 |             0.330 | 0.545 | 0.396 |                  0.010 |
| Qwen3-VL-8B-Thinking | Q-norule  | aggregator    |       0.300 |             0.387 | 0.404 | 0.331 |                 -0.054 |
| Qwen3-VL-8B-Thinking | Q-utt     | single prompt |       0.780 |             0.340 | 0.569 | 0.425 |                  0.027 |
| Qwen3-VL-8B-Thinking | Q-ctx     | single prompt |       0.680 |             0.407 | 0.584 | 0.443 |                  0.026 |

## What a vote achieves

`untuned_b0`: plain vote. `cv_tuned_mean`: b chosen on a random half of the dialogues, scored on the other half (200 repeats) -- an honest number. `test_oracle_best`: b tuned on the test set itself (upper bound, not reportable as a result).

| model                | vote                     | objective   |   untuned_b0 |   cv_tuned_mean |   cv_tuned_sd |   test_oracle_best |   oracle_bias |
|:---------------------|:-------------------------|:------------|-------------:|----------------:|--------------:|-------------------:|--------------:|
| Llama-3.1-8B         | count vote               | wf1         |       0.4448 |          0.5036 |        0.0254 |             0.5054 |       -1.6000 |
| Llama-3.1-8B         | count vote               | mf1         |       0.2928 |          0.3606 |        0.0279 |             0.3738 |       -1.6000 |
| Llama-3.1-8B         | confidence-weighted vote | wf1         |       0.4639 |          0.4971 |        0.0243 |             0.5095 |       -1.1500 |
| Llama-3.1-8B         | confidence-weighted vote | mf1         |       0.3054 |          0.3526 |        0.0284 |             0.3745 |       -1.3000 |
| Qwen3-VL-8B-Thinking | count vote               | wf1         |       0.5454 |          0.5620 |        0.0219 |             0.5682 |       -2.0000 |
| Qwen3-VL-8B-Thinking | count vote               | mf1         |       0.3864 |          0.4001 |        0.0260 |             0.4156 |       -2.0000 |
| Qwen3-VL-8B-Thinking | confidence-weighted vote | wf1         |       0.5433 |          0.5712 |        0.0213 |             0.5796 |       -2.0000 |
| Qwen3-VL-8B-Thinking | confidence-weighted vote | mf1         |       0.3871 |          0.4071 |        0.0257 |             0.4212 |       -2.0000 |

Figure: `figures/a3_operating_curve.pdf`. Full curves: `a3_operating_curve_points.csv`.
