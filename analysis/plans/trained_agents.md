# Plan: trained agents (SiriuS-style, no repair step) — DailyDialog → MELD dev

Status: **plan only. Nothing trained, nothing deployed, $0 spent.** Written 2026-12-25.
Prices were read on 2026-12-25 and change often. Re-check every price marked *unverified* before any spend.

---

## 0. What SiriuS does, and the version we run

SiriuS ([arXiv 2502.04780](https://arxiv.org/abs/2502.04780), [HTML](https://arxiv.org/html/2502.04780)):

1. Run the multi-agent system on training questions.
2. Keep a trajectory when its final answer is correct. These kept trajectories form the "experience library".
3. Fine-tune each agent with standard SFT on its **own** outputs from the kept trajectories. The paper used the OpenAI fine-tuning API (GPT-3.5, GPT-4o-mini) at temperature 0.
4. *Augmentation (the repair step):* failed trajectories go to a critic that sees the gold answer. Its feedback prompts the agent to regenerate. The result is rephrased so it does not mention the feedback, and added to the library if correct.
5. Optionally repeat. Extra iterations gave only marginal gains in the paper's ablation.

**Our version:** steps 1–3, once (T = 1), with step 4 dropped. Nothing generated with knowledge of the gold label goes into training. Gold labels are used only to decide which of the model's own outputs to keep.

What this means here:
- The N2 and single+ctx prompts already return a one-sentence `reasoning` plus a label. Each kept trajectory is the agent's own full JSON output (reason + label), just as SiriuS keeps its reasoning chains. The G2 gate returns a label only, so A learns from its own kept labels.
- Without repair, the library holds only lines the base model already got right. Training sharpens behaviour the model already shows. It cannot teach the model emotions it never gets right. The rare classes (fear, disgust) will be thinnest. This is the main risk of the design, and the balancing rules in §3 are built around it.

---

## 1. Hosted services that can fine-tune and serve without our own GPU

The table uses official pages read on 2026-12-25, except where a figure is marked *third-party*.

| Service | Llama 3.1 8B | Qwen3 14B | Training price | Serving a trained LoRA |
|---|---|---|---|---|
| **Fireworks AI** | LoRA, dedicated training only | LoRA, dedicated training only | Managed SFT **no longer accepts new jobs**. Dedicated Training API "from $8.00 / GPU-hour". No minimum stated. Neither model is on Serverless Training. | **Dedicated only** for these two bases: H100 80 GB **$8.00/GPU-hour, billed per second**, no charge for start-up. Several LoRAs can share one BF16 base deployment (`--enable-addons`, `firectl load-lora`). Idle deployments scale to zero only after 1 h by default, so delete by hand. Serverless LoRA exists only for 7 other bases, not these two. |
| **Together AI** | LoRA + full (`meta-llama/Meta-Llama-3.1-8B-Instruct-Reference`) | **Not offered** (only Qwen3.5 4B/9B, Qwen3.8 27B) | LoRA SFT **$0.34 / 1M tokens**, full $0.38, **$4.00 minimum per job**. Billed tokens = dataset × epochs + validation. | Serverless LoRA **discontinued**. Dedicated endpoint, H100 80 GB **$5.49/GPU-hour, billed per minute**. Shared multi-LoRA serving only on Qwen3.5-9B / Qwen3.8-27B. The docs warn that some `-Reference` models cannot be deployed. **It is unconfirmed whether this one can.** |
| **Nebius Token Factory** | LoRA + full | LoRA + full | **Unverified**: the price page returned HTTP 403. A Nebius tutorial says $0.40 / 1M tokens for models < 20B (*third-party*). Context length is 8k for all fine-tuning models. | **Serverless LoRA, per-token billing**, but only on Llama-3.1-8B-Instruct and Llama-3.3-70B-Instruct. **No Qwen3 14B LoRA serving listed.** Per-token price not read. |
| **Tinker (Thinking Machines)** | Retired 2026-06-12 | Not listed (Qwen3-8B retired 2026-12-14) | — | Not usable for either model. |
| **Amazon Bedrock** | Customisation available (*third-party*) | — | $1.49 / 1M tokens + $1.95/model/month storage (*third-party*) | Provisioned Throughput, about $24/model-unit-hour (*third-party*). Too costly for this; not considered further. |

Links:
- Fireworks: [pricing](https://fireworks.ai/pricing) · [tunable models](https://docs.fireworks.ai/fine-tuning/models) · [fine-tuning status](https://docs.fireworks.ai/fine-tuning/fine-tuning-models) · [deploying LoRAs](https://docs.fireworks.ai/fine-tuning/deploying-loras) · [serverless LoRA bases](https://docs.fireworks.ai/serverless/specialized-model-inference/overview)
- Together: [pricing](https://www.together.ai/pricing) · [fine-tunable models](https://docs.together.ai/docs/fine-tuning-models) · [LoRA inference (serverless discontinued)](https://docs.together.ai/docs/lora-inference) · [deploying a fine-tuned model](https://docs.together.ai/docs/deploying-a-fine-tuned-model) · [dedicated pricing](https://docs.together.ai/docs/dedicated-endpoints/pricing)
- Nebius: [fine-tuning models](https://docs.tokenfactory.nebius.com/fine-tuning/models) · [fine-tuning overview](https://docs.tokenfactory.nebius.com/fine-tuning/overview) · [prices (403 when read)](https://tokenfactory.nebius.com/organization/prices) · [$0.40 figure, third-party](https://www.runalph.ai/notebooks/nebius/fine-tune-llama)
- Tinker: [models and pricing](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/) · [pricing](https://thinkingmachines.ai/tinker/pricing)
- Bedrock (third-party only): [developersdigest summary](https://www.developersdigest.tech/models/fine-tuning/amazon-bedrock) · official page to check: [aws.amazon.com/bedrock/pricing](https://aws.amazon.com/bedrock/pricing/)

**Choice: Qwen3 14B (no-think) on Fireworks**, dedicated training and one dedicated H100 deployment carrying the A, B and C adapters.
- The current locked system is Qwen3 14B G2 → N2. Training the same base makes "trained vs untrained" a clean comparison.
- Fireworks is the only service found that both trains and serves Qwen3 14B.

**Fallback: Llama 3.1 8B**, on Together (training price confirmed) or Nebius (serverless serving, price unverified). Costed in §5. The catch: the untrained Llama G2 → N2 system has no G2 log on the tune lines. Comparing with an untrained Llama pipeline would need a small extra run, about $0.01, on the 402 tune lines.

---

## 2. DailyDialog checks

Data source: the original `yanran.li` download domain is now parked. The files came from the Hugging Face mirror [`roskoN/dailydialog`](https://huggingface.co/datasets/roskoN/dailydialog) (`train.zip`, `validation.zip`, `test.zip`). The official card is [li2017dailydialog/daily_dialog](https://huggingface.co/datasets/li2017dailydialog/daily_dialog); it serves only a loader script. The files were downloaded to the scratchpad for counting only, and nothing was added to the repo.

**Licence: CC BY-NC-SA 4.0**, per the official card.
- Research use is fine.
- Commercial use is not allowed.
- Anything we release that is derived from it (trained adapters, the kept library) should carry the same licence and a non-commercial note.
- Model licences on top: Qwen3 is Apache 2.0; Llama 3.1 is under the Llama 3.1 Community Licence.

**Label counts.** Computed from the files; every dialogue's text and labels line up.

| split | dialogues | lines | no emotion | happiness | surprise | sadness | anger | disgust | fear |
|---|---|---|---|---|---|---|---|---|---|
| train | 11,118 | 87,170 | 72,143 | 11,182 | 1,600 | 969 | 827 | 303 | 146 |
| validation | 1,000 | 8,069 | 7,108 | 684 | 107 | 79 | 77 | 3 | 11 |
| test | 1,000 | 7,740 | 6,321 | 1,019 | 116 | 102 | 118 | 47 | 17 |
| **all** | 13,118 | 102,979 | 85,572 | 12,885 | 1,823 | 1,150 | 1,022 | 353 | 174 |

- Train is 82.8% no-emotion and 12.8% happiness. The other five emotions together are 4.4%.
- Fear has 146 train lines and disgust 303. These two set the ceiling for balancing.
- Label mapping to MELD: `no_emotion → neutral`, `happiness → joy`. The other five names match MELD.

**Duplicates inside DailyDialog.**
- 632 train dialogues are text duplicates of other train dialogues.
- 86 validation and 111 test dialogues also appear in train.
- We remove all duplicates and use the deduplicated **train split only**. DailyDialog validation and test are not used.

**Overlap with MELD.** Checked against all 1,109 MELD dev lines, on normalised exact text: lowercase, punctuation removed.
- 140 MELD dev lines match some DailyDialog line, but all except one are short stock phrases ("What?", "Hey.", "Yeah!", "Fine.", "Good.").
- Only one match has 6 or more words: "What did you say to him?".
- No MELD dev dialogue has 2 or more such matches. **There is no sign of shared dialogues.** DailyDialog is written practice dialogue; MELD is from *Friends*.
- Rule for the build: drop any DailyDialog dialogue that contains a line of 6 or more words matching a MELD dev line exactly. That removes the one case found.
- **Not checked:** MELD test (off limits) and MELD train (not in the repo). Neither is needed: nothing is trained on MELD, and the evaluation uses dev only.

---

## 3. The three trained models

All three start from Qwen3 14B no-think, one LoRA adapter each.

**Same conversations for all three.** One fixed input pool is drawn from the deduplicated DailyDialog train split with seed 2026, sampling whole dialogues. Every model's library comes from running its untrained agent(s) on exactly this pool, with the same "keep if correct" rule and the same balancing rule.

**The pool:**
- every line in dialogues that contain anger, disgust, fear, sadness or surprise, which gives all 3,845 such lines;
- plus whole dialogues added at random until the pool holds at least **3,000 happiness** and **7,000 no-emotion** lines.

That is about 14k lines. Context for each line is the previous ≤ 3 lines of the same dialogue, the same as N2. DailyDialog has no speaker names, so speakers are written as `A` and `B`, alternating turns. MELD evaluation keeps the real names exactly as the untrained prompts do. This small mismatch is accepted, and stated in the write-up.

**Prompts are unchanged.** A, B and C are trained and evaluated with the existing prompt builders:
- A: G2, from `run_neutral_gate.py`
- B: N2, from `run_slim_agents.py`
- C: single + context, from `run_deliberation.py`

Only training changes between "untrained" and "trained".

### Step 1: build the experience library (inference only)
Run the **untrained** Qwen3 14B through OpenRouter, pinned to DeepInfra as in the earlier pilots. Temperature 0, max_tokens 200, one re-ask for an invalid label.

| agent | run on | trajectory kept when |
|---|---|---|
| A (G2 gate, line only) | every pool line | gold neutral: A says neutral. Gold emotional: A says emotional **and** B gives the gold emotion. This is SiriuS's final-answer reward for the A → B pipeline. |
| B (N2, 6 emotions + previous 3 lines) | every gold-emotional pool line | A says emotional **and** B = gold. B is also run where A said neutral, but those outputs are logged and **not** kept, so the library stays faithful to the pipeline's reward. |
| C (single + context, 7 labels + previous 3 lines) | every pool line | C = gold |

Report the kept count per class before balancing.

### Step 2: balance, with rules fixed now, before seeing the kept counts
Hosted SFT has no class weights, so balancing works by sampling and limited repetition.
- **Cap per class: T = 600 kept examples.** Classes above T are sampled down at random, by dialogue-stratified sampling with seed 2026.
- **Small classes are repeated, at most 3 copies of any example.** Example: 140 kept fear lines become at most 420. A class stays below T if three copies still fall short, and the shortfall is reported. More repetition would mostly teach the model those exact lines.
- **B:** 6 emotions, each at min(T, 3 × kept). At most 3,600 examples.
- **C:** the same 6 emotions built the same way, plus neutral at min(T, kept). At most 4,200 examples. Wherever the same line is kept for both C and B, C uses it, so C's emotional examples overlap B's as far as the filters allow.
- **A:** two classes, 50/50.
  - "Emotional" = A's kept emotional trajectories, with the per-emotion cap T and the ×3 rule, so joy cannot dominate the gate's idea of "emotional".
  - "Neutral" = the same number of A's kept neutral trajectories.
  - At most 7,200 examples.
- Hold out 5% of the pool's dialogues as an in-domain validation set. It is used for the training-loss curve only, never to pick anything on MELD.

Balancing changes the label priors:
- A sees 50% neutral, against about 43% in MELD dev.
- B and C see flat emotion priors, against MELD's skew toward joy, surprise and anger.

We accept this. MELD priors would leak target-domain information, which this plan does not use.

### Step 3: training (fixed in advance; no tuning on MELD)
- LoRA rank 16, alpha 32, dropout 0.05, all attention and MLP projections.
- Learning rate 1e-4 with cosine decay, 3 epochs, one iteration (SiriuS T = 1).
- Loss on the assistant output only: the agent's own JSON, reason + label for B and C, label for A.
- Size estimate, using measured prompt lengths from the logs (G2 ≈ 124, N2 ≈ 281, single+ctx ≈ 295 prompt tokens; ~60 output tokens for N2 and single+ctx) plus about 30 tokens of extra length because DailyDialog lines are longer (13.6 words on average):

  | model | examples (max) | tokens/example | tokens × 3 epochs |
  |---|---|---|---|
  | A | 7,200 | ~130 | ~2.8M |
  | B | 3,600 | ~380 | ~4.1M |
  | C | 4,200 | ~400 | ~5.0M |
  | total | | | **~11.9M** |

---

## 4. Evaluation: the 706 MELD dev lines only

The lines: `data/dev_subsample_300.csv` (304 lines, 30 dialogues) + `data/dev_gate_tune.csv` (402 lines, 44 dialogues).
- Gold mix: neutral 303, joy 100, surprise 99, anger 97, sadness 69, fear 28, disgust 10.
- **`data/dev_gate_confirm.csv` (the 403 confirmation lines) and MELD test are not read, scored or used anywhere.**

**Runs on the trained deployment:**
- A on all 706 lines
- B on **all** 706 lines, so any gate can be combined with any stage 2
- C on all 706 lines
- Same settings as the untrained runs: temperature 0, max_tokens 200, one re-ask.

That is about 2,100 calls.

**Systems compared.** Untrained numbers come from existing logs; their WF1 and MF1 below were computed on 2026-12-25.

| system | WF1 | MF1 | note |
|---|---|---|---|
| Untrained Qwen G2 → N2 (current locked system) | 0.591 | 0.483 | gate balanced accuracy 0.740 |
| Untrained Qwen single + context | 0.566 | 0.426 | |
| Untrained Qwen single | 0.539 | 0.403 | |
| Untrained Llama 3.1 8B single | 0.568 | 0.456 | |
| **Trained A → trained B** | — | — | new |
| **Trained C** | — | — | new |
| Trained A → untrained N2; untrained G2 → trained B | — | — | free to compute; shows which stage the training helps |

**Main comparisons, fixed in advance:**
1. Trained A → B vs trained C, on WF1. This answers whether the split into two agents beats one trained model on the same data.
2. Trained A → B vs untrained G2 → N2, on WF1. This answers whether training on DailyDialog helps the current system.

Secondary measures:
- MF1
- per-emotion F1
- A's balanced accuracy vs G2's 0.740
- predicted-neutral share
- wrong→right and right→wrong counts

Statistics: the same paired dialogue bootstrap as `run_confirmation.py report`, 10,000 resamples, seed 2026. Holm correction across the 4 main tests: 2 comparisons × {WF1, MF1}.

**Caveats to state with the results:**
- **The untrained system has an advantage:** its prompts and gate were chosen on these same 706 lines. The trained models never see MELD.
- **Domain shift:** DailyDialog is written practice dialogue, 83% no-emotion, with A/B speakers. MELD is TV dialogue with named speakers.
- **Power:** 706 lines in 74 dialogues. WF1 bootstrap intervals at this size are expected to be roughly ±0.04 (not measured for this plan), so differences under ~0.03 WF1 will likely not be detectable. Fear (28 lines) and disgust (10) F1 are very noisy.
- If A → B wins on dev, the confirmation set stays untouched until a separate, explicit decision to run it once.

---

## 5. Cost

### Primary: Qwen3 14B on Fireworks

| item | basis | estimate |
|---|---|---|
| Library build (untrained, OpenRouter / DeepInfra) | measured cost per line from logs: G2 $0.000025, N2 $0.000072, single+ctx $0.000074. A on ~14k, B on ~6.8k, C on ~14k lines | $1.9, **budget $2.50** |
| Training, 3 LoRA jobs (Fireworks dedicated) | ~11.9M tokens. Assumed 1.5–3 H100-hours including start-up per job, at $8.00/GPU-h. The rate is official; the GPU-hours are **our estimate**. | $12–24, **cap $24** |
| Serving for evaluation (Fireworks dedicated H100, A/B/C as add-ons on one deployment) | ~2,100 short calls, under 15 min of compute; allow deploy and load time, then delete by hand. Per-second billing at $8.00/h. | $4–8, **cap $16** (covers forgetting to delete within the 1 h auto scale-down) |
| Scoring and bootstrap | local | $0 |
| **Total** | | **$18–34 expected, hard cap $45** |

### Fallback: Llama 3.1 8B on Together

| item | estimate |
|---|---|
| Library build (Llama 3.1 8B via OpenRouter, ~$0.00002/line measured for N2) | ~$1 |
| Untrained Llama G2 on the 402 tune lines, needed for the comparison | ~$0.01 |
| Training: A ~2.8M × $0.34 = $0.95 → $4 minimum; B ~$1.40 → $4; C ~$1.70 → $4 | **$12** |
| Serving: dedicated H100 $5.49/h, one adapter per endpoint, run one after another (~20 min each) | ~$6, **cap $11** |
| **Total** | **~$19, cap $25** |

The Together route only works if the `-Reference` model can be deployed. Nebius would add serverless per-token serving for Llama, but its training and serving prices could not be read.

### Free checks before any spend
1. Fireworks: confirm a BF16 dedicated shape exists for `accounts/fireworks/models/qwen3-14b` with add-ons enabled. Get a training quote from the Dedicated Training API docs. Confirm the current $8/GPU-h rate.
2. Write the library builder and run it on 20 pool lines with a $0.01 budget guard. **This is a spend: ask first.**
3. Set a hard $45 cap with the existing `BudgetGuard` for the OpenRouter part. Set a provider-side spend limit on Fireworks.

---

## 6. Out of scope here
- The repair step (SiriuS augmentation), by design.
- An optional control: SFT on balanced **gold** labels with no keep-if-correct filter, same lines and caps, for C only. It would show what the filter costs. It would add about $8–12 and is not in the total above.
- Any training on MELD; the confirmation lines; MELD test.
