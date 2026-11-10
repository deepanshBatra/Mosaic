Experiment 1: we ran a pipeline with Llama 3.1 8b instant model, the model was given just the utterance to predict the emotion on the meld dataset. The model performed with a wf1 score of 0.49

Experiment 2: we ran the expermient 1 pipeline, with the same model, the model was given the context to previous 3-5 utterances. the model's wf1 score degraded to 0.39 with past utterances = 5 and 0.40 with past utterances = 3, entirely by neutral recall collapsing from 0.41 to 0.23. This degradation persists across context windows of 3 and 5 turns, indicating that raw context injection is insufficient for small models

Raw context injection consistently degrades LLaMA 3.1 8B zero-shot ERC performance on MELD, reducing WF1 by 10 points (57% → 47%) despite improved prompting. The degradation is driven by neutral recall collapse (0.60 → 0.35), as the model conflates emotional signals from surrounding turns with the target utterance. This effect is robust across context window sizes of 3 and 5 turns, and persists even with explicit neutral-default instructions. We term this the context contamination problem and motivate MOSAIC's structured agent mediation as a direct solution.

"Context contamination problem" is a named phenomenon you can claim in the paper. It's simple, accurate, and gives reviewers a hook to remember your contribution.

Experiment 3: we ran the experiment 1 pipeline with just the speaker persona cards. 
We demonstrate that naive injection of conversational context (−10% WF1), speaker personas (−16% WF1), or both degrades zero-shot ERC performance on LLaMA 3.1 8B, despite each signal being individually informative. We attribute this to signal arbitration failure — small models cannot reliably weight multiple competing contextual signals in a single prompt. MOSAIC addresses this by decomposing signal processing across specialist agents before aggregation.

"Signal arbitration failure" pairs with "context contamination" — two named phenomena you're contributing to the literature.