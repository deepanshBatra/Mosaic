# A1 -- Sampling validity and the episode-arc confound

Full-test-set conditions used: L-utt, L-ctx, L-bio, L-ctx+bio, L-council, L-agg70B, Q-utt, Q-ctx. Random schemes: 2000 draws each; stratified: 40 independent annealing runs (seeds 1-40).

## Part 1 -- is there clustering / an arc to correct for?

| test                                                     | observed                                                   | null                                         |   p_value |
|:---------------------------------------------------------|:-----------------------------------------------------------|:---------------------------------------------|----------:|
| episode clustering of dialogue emotion mix (TV distance) | same-episode 0.506 vs different-episode 0.500 (gap -0.006) | permutation gap mean -0.000, 95th pct +0.024 |   0.6489  |
| season x emotion (chi-square)                            | chi2=68.9, dof=48, Cramer's V=0.066                        | independence                                 |   0.02551 |
| position-in-dialogue tercile x emotion (chi-square)      | chi2=15.2, dof=12, Cramer's V=0.054                        | independence                                 |   0.2307  |

Label distribution (%) by position within dialogue:

| position   |   anger |   disgust |   fear |   joy |   neutral |   sadness |   surprise |
|:-----------|--------:|----------:|-------:|------:|----------:|----------:|-----------:|
| start      |    13.8 |       2.7 |    1.5 |  15.1 |      49.8 |       7.3 |        9.8 |
| middle     |    12.9 |       2.5 |    2.8 |  13.8 |      46.3 |       9.0 |       12.7 |
| end        |    12.8 |       2.6 |    1.6 |  17.1 |      47.9 |       7.8 |       10.2 |

## Part 2 -- sampling error by scheme

`wf1_rmse`: RMSE of per-condition WF1 vs full set. `delta_rmse` / `sign_flip_rate`: error in the paired deltas L-utt->L-ctx, L-ctx+bio->L-council, L-utt->L-council, Q-utt->Q-ctx, L-council->L-agg70B and how often the sample gets their sign wrong. `kendall_tau_mean`: rank agreement of the 8 conditions with the full set.

| scheme                                         |   draws |   mean_utts |   wf1_rmse |   wf1_abs_bias |   wf1_err_p05 |   wf1_err_p95 |   delta_rmse |   sign_flip_rate |   kendall_tau_mean |   max_class_dev_mean |   neutral_share_sd |
|:-----------------------------------------------|--------:|------------:|-----------:|---------------:|--------------:|--------------:|-------------:|-----------------:|-------------------:|---------------------:|-------------------:|
| random utterances (breaks dialogues)           |    2000 |    700.0000 |     0.0166 |         0.0002 |       -0.0274 |        0.0271 |       0.0172 |           0.0694 |             0.9530 |               0.0183 |             0.0165 |
| random whole dialogues                         |    2000 |    705.8335 |     0.0193 |         0.0005 |       -0.0319 |        0.0325 |       0.0183 |           0.0707 |             0.9474 |               0.0258 |             0.0217 |
| random whole episodes (episode-clustered)      |    2000 |    712.8640 |     0.0183 |         0.0006 |       -0.0297 |        0.0307 |       0.0170 |           0.0710 |             0.9475 |               0.0244 |             0.0197 |
| contiguous Dialogue_ID block                   |    2000 |    705.6765 |     0.0174 |         0.0009 |       -0.0277 |        0.0303 |       0.0195 |           0.0725 |             0.9641 |               0.0224 |             0.0196 |
| contiguous season/episode block (corpus order) |    2000 |    705.8930 |     0.0215 |         0.0012 |       -0.0336 |        0.0347 |       0.0169 |           0.0546 |             0.9367 |               0.0221 |             0.0184 |
| stratified annealing (ours, other seeds)       |      40 |    700.0000 |     0.0165 |         0.0034 |       -0.0296 |        0.0231 |       0.0158 |           0.0550 |             0.9696 |               0.0014 |             0.0011 |
| our subsample (seed 101)                       |       1 |    700.0000 |     0.0199 |         0.0194 |       -0.0251 |       -0.0130 |       0.0062 |           0.0000 |             1.0000 |               0.0011 |           nan      |

## Our subsample vs the full test set

| condition   |   full_2610 |   subsample_700 |   error |
|:------------|------------:|----------------:|--------:|
| L-utt       |      0.5655 |          0.5534 | -0.0122 |
| L-ctx       |      0.4731 |          0.4529 | -0.0202 |
| L-bio       |      0.4076 |          0.3851 | -0.0225 |
| L-ctx+bio   |      0.3989 |          0.3755 | -0.0234 |
| L-council   |      0.5250 |          0.5063 | -0.0186 |
| L-agg70B    |      0.5347 |          0.5087 | -0.0261 |
| Q-utt       |      0.5832 |          0.5686 | -0.0146 |
| Q-ctx       |      0.6016 |          0.5840 | -0.0176 |

Figure: `figures/a1_sampling_error.pdf`
