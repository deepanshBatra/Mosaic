# A6 -- Inference cost per utterance (700-utterance subsample)

Tokens estimated as characters / 4 from prompt templates + logged inputs/outputs. Qwen3-VL-8B-Thinking reasoning tokens are not logged: its output figures are lower bounds. `settings` = generation settings found in the notebook / script that produced the log.

| cid                | model                      |   calls_per_utt |   input_tokens_per_utt |   output_tokens_per_utt | settings                       |   input_x_vs_L-ctx+bio |   input_x_vs_Q-ctx |
|:-------------------|:---------------------------|----------------:|-----------------------:|------------------------:|:-------------------------------|-----------------------:|-------------------:|
| L-utt              | Llama-3.1-8B               |               1 |                  238.6 |                    58.7 | max_tokens=200, temperature=0  |                  nan   |              nan   |
| L-ctx              | Llama-3.1-8B               |               1 |                  320.9 |                    52.8 | max_tokens=200, temperature=0  |                  nan   |              nan   |
| L-bio              | Llama-3.1-8B               |               1 |                  385.8 |                    62.2 | max_tokens=200, temperature=0  |                  nan   |              nan   |
| L-ctx+bio          | Llama-3.1-8B               |               1 |                  330.3 |                    58.9 | max_tokens=200, temperature=0  |                  nan   |              nan   |
| Q-utt              | Qwen3-VL-8B-Thinking       |               1 |                  238.6 |                    52.3 | max_tokens=200, temperature=0  |                  nan   |              nan   |
| Q-ctx              | Qwen3-VL-8B-Thinking       |               1 |                  320.9 |                    56.0 | max_tokens=200, temperature=0  |                  nan   |              nan   |
| L-council          | Llama-3.1-8B               |               7 |                 7547.8 |                  1129.1 | max_tokens=1200, temperature=0 |                   22.9 |              nan   |
| L-agg70B           | Llama-3.1-8B + 3.3-70B agg |               7 |                 7593.0 |                  1200.4 | max_tokens=1200, temperature=0 |                   23.0 |              nan   |
| Q-council          | Qwen3-VL-8B-Thinking       |               7 |                 7469.2 |                  1062.2 | max_tokens=2048, temperature=0 |                  nan   |               23.3 |
| *-norule / *-loo-* | aggregator only            |               1 |                  nan   |                   nan   | max_tokens=2048, temperature=0 |                  nan   |              nan   |

Note the settings differ across conditions (single prompts max_tokens=200, councils 1200, aggregator-only re-runs 2048) -- report this in the paper; a thinking model capped at 200 tokens may truncate its reasoning.
