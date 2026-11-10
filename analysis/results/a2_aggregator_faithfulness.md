# A2 -- Aggregator faithfulness

Plurality = most common label among the 6 specialists (ties -> neutral, else alphabetical). Rows with silent API fallbacks are excluded. `net_override_gain_pts` = (helpful - harmful overrides) as accuracy points.

| metric                                |   L-council |   L-agg70B |   L-norule |   Q-council |   Q-norule |
|:--------------------------------------|------------:|-----------:|-----------:|------------:|-----------:|
| n                                     |     700.000 |    700.000 |    700.000 |     700.000 |    694.000 |
| acc_aggregator                        |       0.509 |      0.497 |      0.419 |       0.561 |      0.388 |
| acc_plurality                         |       0.523 |      0.521 |      0.523 |       0.577 |      0.578 |
| follow_rate                           |       0.646 |      0.566 |      0.467 |       0.829 |      0.473 |
| acc_when_follow                       |       0.611 |      0.636 |      0.612 |       0.617 |      0.616 |
| override_rate                         |       0.354 |      0.434 |      0.533 |       0.171 |      0.527 |
| acc_when_override                     |       0.323 |      0.316 |      0.249 |       0.292 |      0.183 |
| plurality_acc_on_overrides            |       0.363 |      0.372 |      0.445 |       0.383 |      0.544 |
| overrides_helpful                     |      80.000 |     96.000 |     93.000 |      35.000 |     67.000 |
| overrides_harmful                     |      90.000 |    113.000 |    166.000 |      46.000 |    199.000 |
| overrides_both_wrong                  |      78.000 |     95.000 |    114.000 |      39.000 |    100.000 |
| override_to_neutral                   |      16.000 |      8.000 |      0.000 |      10.000 |      2.000 |
| override_from_neutral                 |     196.000 |    252.000 |    353.000 |      73.000 |    334.000 |
| unanimous_rate                        |       0.063 |      0.063 |      0.063 |       0.209 |      0.207 |
| follow_when_unanimous                 |       1.000 |      1.000 |      1.000 |       0.986 |      0.757 |
| acc_when_unanimous                    |       0.727 |      0.727 |      0.727 |       0.815 |      0.639 |
| wrong_rows_with_some_specialist_right |       0.660 |      0.670 |      0.717 |       0.593 |      0.704 |
| wrong_rows_with_plurality_right       |       0.262 |      0.321 |      0.408 |       0.150 |      0.468 |
| net_override_gain_pts                 |      -1.429 |     -2.429 |    -10.429 |      -1.571 |    -19.020 |
| dominant_agent_reported               |       0.986 |      0.986 |      1.000 |       0.979 |      0.996 |
| dominant_agent_holds_final_label      |       0.964 |      0.859 |      0.956 |       0.991 |      0.932 |

## Per specialist

`sole_holder_of_final`: share of rows where this specialist is the ONLY one whose label the aggregator chose.

| run       | specialist   |   agrees_with_final |   specialist_acc |   sole_holder_of_final |   reported_dominant_share |
|:----------|:-------------|--------------------:|-----------------:|-----------------------:|--------------------------:|
| L-council | char         |               0.573 |            0.520 |                  0.010 |                     0.400 |
| L-council | rel          |               0.630 |            0.513 |                  0.000 |                     0.064 |
| L-council | soc          |               0.644 |            0.514 |                  0.000 |                     0.021 |
| L-council | ctx          |               0.347 |            0.237 |                  0.096 |                     0.166 |
| L-council | shift        |               0.617 |            0.491 |                  0.069 |                     0.247 |
| L-council | emp          |               0.301 |            0.233 |                  0.036 |                     0.087 |
| L-agg70B  | char         |               0.489 |            0.520 |                  0.009 |                     0.291 |
| L-agg70B  | rel          |               0.551 |            0.511 |                  0.000 |                     0.044 |
| L-agg70B  | soc          |               0.566 |            0.511 |                  0.001 |                     0.013 |
| L-agg70B  | ctx          |               0.440 |            0.237 |                  0.136 |                     0.261 |
| L-agg70B  | shift        |               0.624 |            0.491 |                  0.056 |                     0.257 |
| L-agg70B  | emp          |               0.317 |            0.234 |                  0.033 |                     0.119 |
| L-norule  | char         |               0.337 |            0.520 |                  0.000 |                     0.200 |
| L-norule  | rel          |               0.456 |            0.513 |                  0.000 |                     0.099 |
| L-norule  | soc          |               0.473 |            0.514 |                  0.001 |                     0.016 |
| L-norule  | ctx          |               0.319 |            0.237 |                  0.070 |                     0.173 |
| L-norule  | shift        |               0.657 |            0.491 |                  0.164 |                     0.311 |
| L-norule  | emp          |               0.403 |            0.233 |                  0.134 |                     0.201 |
| Q-council | char         |               0.754 |            0.537 |                  0.004 |                     0.436 |
| Q-council | rel          |               0.720 |            0.549 |                  0.001 |                     0.070 |
| Q-council | soc          |               0.819 |            0.546 |                  0.001 |                     0.071 |
| Q-council | ctx          |               0.726 |            0.563 |                  0.011 |                     0.124 |
| Q-council | shift        |               0.629 |            0.513 |                  0.011 |                     0.151 |
| Q-council | emp          |               0.464 |            0.401 |                  0.019 |                     0.126 |
| Q-norule  | char         |               0.344 |            0.537 |                  0.003 |                     0.190 |
| Q-norule  | rel          |               0.431 |            0.549 |                  0.001 |                     0.048 |
| Q-norule  | soc          |               0.471 |            0.546 |                  0.000 |                     0.068 |
| Q-norule  | ctx          |               0.484 |            0.565 |                  0.010 |                     0.108 |
| Q-norule  | shift        |               0.555 |            0.514 |                  0.049 |                     0.186 |
| Q-norule  | emp          |               0.637 |            0.396 |                  0.215 |                     0.396 |
