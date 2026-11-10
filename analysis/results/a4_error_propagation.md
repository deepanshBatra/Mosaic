# A4 -- Error propagation through the prior-prediction feedback loop

Only councils (L-council, L-agg70B, Q-council) feed their previous prediction forward. Single-prompt rows show how correlated errors are from dialogue difficulty alone.

`error_lift` = P(err | prev err) - P(err | prev ok). `excess_persistence` = P(pred_t = pred_{t-1}) - P(gold_t = gold_{t-1}). `sticky_error_rate` = P(pred_t = pred_{t-1} | gold changed).

| cid       |   acc |   P_err_given_prev_err |   P_err_given_prev_ok |   pred_persistence |   gold_persistence |   sticky_error_rate |   error_lift |   excess_persistence |
|:----------|------:|-----------------------:|----------------------:|-------------------:|-------------------:|--------------------:|-------------:|---------------------:|
| L-utt     | 0.536 |                  0.540 |                 0.403 |              0.289 |              0.373 |               0.201 |        0.137 |               -0.083 |
| L-ctx     | 0.449 |                  0.559 |                 0.544 |              0.325 |              0.373 |               0.260 |        0.015 |               -0.047 |
| L-ctx+bio | 0.389 |                  0.645 |                 0.588 |              0.359 |              0.373 |               0.315 |        0.058 |               -0.013 |
| L-council | 0.509 |                  0.520 |                 0.459 |              0.417 |              0.373 |               0.346 |        0.061 |                0.044 |
| L-agg70B  | 0.497 |                  0.520 |                 0.484 |              0.345 |              0.373 |               0.286 |        0.036 |               -0.028 |
| Q-utt     | 0.584 |                  0.445 |                 0.376 |              0.420 |              0.373 |               0.305 |        0.069 |                0.047 |
| Q-ctx     | 0.583 |                  0.448 |                 0.383 |              0.358 |              0.373 |               0.253 |        0.065 |               -0.015 |
| Q-council | 0.561 |                  0.472 |                 0.409 |              0.413 |              0.373 |               0.323 |        0.063 |                0.041 |

## Council minus baseline (dialogue bootstrap, 2000 resamples)

| baseline   | council   | statistic          |   council_minus_baseline |   ci_lo |   ci_hi | sig   |
|:-----------|:----------|:-------------------|-------------------------:|--------:|--------:|:------|
| L-ctx+bio  | L-council | error_lift         |                    0.004 |  -0.121 |   0.132 | False |
| L-ctx+bio  | L-council | excess_persistence |                    0.057 |  -0.009 |   0.125 | False |
| L-ctx+bio  | L-council | sticky_error_rate  |                    0.031 |  -0.048 |   0.107 | False |
| L-ctx      | L-council | error_lift         |                    0.047 |  -0.067 |   0.158 | False |
| L-ctx      | L-council | excess_persistence |                    0.092 |   0.035 |   0.149 | True  |
| L-ctx      | L-council | sticky_error_rate  |                    0.086 |   0.012 |   0.159 | True  |
| L-utt      | L-council | error_lift         |                   -0.076 |  -0.178 |   0.022 | False |
| L-utt      | L-council | excess_persistence |                    0.127 |   0.070 |   0.180 | True  |
| L-utt      | L-council | sticky_error_rate  |                    0.146 |   0.074 |   0.217 | True  |
| Q-ctx      | Q-council | error_lift         |                   -0.002 |  -0.098 |   0.101 | False |
| Q-ctx      | Q-council | excess_persistence |                    0.056 |   0.004 |   0.105 | True  |
| Q-ctx      | Q-council | sticky_error_rate  |                    0.070 |   0.014 |   0.126 | True  |
| Q-utt      | Q-council | error_lift         |                   -0.006 |  -0.096 |   0.081 | False |
| Q-utt      | Q-council | excess_persistence |                   -0.007 |  -0.063 |   0.046 | False |
| Q-utt      | Q-council | sticky_error_rate  |                    0.018 |  -0.059 |   0.095 | False |

## Accuracy by position in dialogue

| cid       |   1st |   2nd |   3rd |   4th-6th |   7th+ |
|:----------|------:|------:|------:|----------:|-------:|
| L-utt     | 0.557 | 0.635 | 0.500 |     0.541 |  0.504 |
| L-ctx     | 0.455 | 0.494 | 0.372 |     0.465 |  0.443 |
| L-ctx+bio | 0.466 | 0.318 | 0.397 |     0.416 |  0.364 |
| L-council | 0.489 | 0.506 | 0.487 |     0.557 |  0.489 |
| L-agg70B  | 0.489 | 0.447 | 0.487 |     0.600 |  0.447 |
| Q-utt     | 0.511 | 0.576 | 0.551 |     0.649 |  0.576 |
| Q-ctx     | 0.534 | 0.588 | 0.513 |     0.659 |  0.564 |
| Q-council | 0.545 | 0.541 | 0.513 |     0.649 |  0.527 |

Figure: `figures/a4_accuracy_by_position.pdf`
