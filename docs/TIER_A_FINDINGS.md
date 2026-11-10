# Tier A findings (log analysis only, no API calls)

Every number below is produced by a script in `analysis/` and written to `analysis/results/`. Re-run with:

```bash
.venv/Scripts/python analysis/paper_tables.py
.venv/Scripts/python analysis/a1_sampling_validity.py     # ~5 min (40 annealing runs, parallel)
.venv/Scripts/python analysis/a2_aggregator_faithfulness.py
.venv/Scripts/python analysis/a3_operating_curve.py       # ~5 min (cross-validated tuning)
.venv/Scripts/python analysis/a4_error_propagation.py
.venv/Scripts/python analysis/a5_redundancy_confusion.py
.venv/Scripts/python analysis/a6_cost.py
```

## Headline

The council's behaviour reduces to **a confidence-weighted vote over its specialists with a neutral bias set by the aggregator's rules.** The LLM aggregator adds no measurable information beyond that vote, its overrides of the specialist plurality are net-harmful in accuracy, and the conservative behaviour originates in the *specialists*, not the aggregator. Separately, the episode-arc confound the draft claims as a contribution does **not** show up in the MELD test set.

---

## A1 — Sampling validity / episode-arc confound → `results/a1_sampling_validity.md`, `figures/a1_sampling_error.pdf`

**There is no evidence of an episode-arc confound.**

| Test (full 2,610-utterance test set) | Result |
|---|---|
| Are dialogues from the same episode more alike in emotion mix? | No: TV distance 0.506 same-episode vs 0.500 different-episode, permutation p = 0.65 |
| Does emotion depend on position in the dialogue? | No: χ² p = 0.23, Cramér's V = 0.054 |
| Does emotion depend on season? | Barely: p = 0.026, Cramér's V = 0.066 |

The test set averages only 1.96 dialogues per episode, so there is little episode structure to cluster on.

Sampling ~700 utterances many times from the 8 conditions that cover the full test set:

| Scheme | WF1 RMSE | Class-mix deviation | Sign flips on paired deltas | Rank τ |
|---|---|---|---|---|
| random whole dialogues | 0.019 | 2.6% | 7.1% | 0.95 |
| random whole episodes (episode-clustered) | 0.018 | 2.4% | 7.1% | 0.95 |
| contiguous season/episode block | 0.022 | 2.2% | 5.5% | 0.94 |
| **stratified annealing (40 seeds)** | **0.017** | **0.14%** | **5.5%** | **0.97** |
| our subsample (seed 101) | 0.020 | 0.11% | 0 / 5 | 1.00 |

- Episode-clustered sampling is **no worse** than random dialogues → the confound is not supported.
- Stratification does what it is designed to do: it pins the class mix and modestly improves delta/rank fidelity.
- Our particular draw is uniformly **≈ 0.012–0.026 WF1 harder** than the full test set for every condition, but preserves the full-set ranking exactly and every paired delta (delta RMSE 0.006).
- ~6–7% sign flips under any ~700 sample → deltas under ~0.02 should not be interpreted without CIs.

**Paper change:** drop "we identify an episode-arc confound" as a contribution. Replace with: whole-dialogue stratified subsample, *tested* for episode/position clustering (absent), validated against the full test set (same ranking, uniform offset).

## A2 — Aggregator faithfulness → `results/a2_aggregator_faithfulness.md`

| | L-council | L-agg70B | Q-council |
|---|---|---|---|
| accuracy: aggregator / specialist plurality | 0.509 / 0.523 | 0.497 / 0.521 | 0.561 / 0.577 |
| follows plurality | 65% | 57% | 83% |
| accuracy when following / overriding | 0.61 / 0.32 | 0.64 / 0.32 | 0.62 / 0.29 |
| overrides helpful / harmful | 80 / 90 | 96 / 113 | 35 / 46 |
| overrides that move **away** from a neutral plurality | 196 of 248 | 252 of 304 | 73 of 120 |
| overrides that move **to** neutral | 16 | 8 | 10 |
| on aggregator errors: some specialist right / plurality right | 66% / 26% | 67% / 32% | 59% / 15% |

- **Overrides are net-harmful in accuracy in every run** (−1.4, −2.4, −1.6 points). The 70B aggregator overrides *more* and is net-worse.
- **The aggregator is not the conservative component.** Its overrides overwhelmingly push *away* from neutral. The neutral pull comes from the specialists (A5).
- WF1 tells a different story for Llama: the overrides take it from 0.447 (plurality) to 0.506, by trading neutral accuracy for class balance. For Qwen they gain nothing (0.548 → 0.545).
- The right answer is often present but held by a minority of specialists (66% of errors), and nothing in the pipeline identifies which minority is right.
- The self-reported `dominant_agent` holds the final label 96–99% of the time (86% for the 70B aggregator) — the explanation field is mostly faithful.

## A3 — Operating curve → `results/a3_operating_curve.md`, `figures/a3_operating_curve.pdf`

A confidence-weighted vote over the cached specialist labels, with a neutral bias b swept from −4 to +4, traces the neutral-recall vs minority-recall trade-off available from the specialists alone.

- **Council runs sit on the vote curve**: gap to the curve +0.003 (L-council), +0.010 (L-agg70B), +0.010 (Q-council) in minority recall at equal neutral recall. The LLM aggregator ≈ a weighted vote at a particular bias.
- **"Conservative bias" is an operating point, not a structural loss.** L-norule lies on the same curve at the other end (+0.045). The aggregator rules choose *where* on the curve the system lands.
- A vote with b tuned on half the dialogues and scored on the other half (200 repeats, honest):

  | | Council WF1 | CV-tuned vote WF1 | Best single prompt WF1 |
  |---|---|---|---|
  | Llama | 0.506 | 0.504 ± 0.025 (count vote) | 0.553 (L-utt) |
  | Qwen | 0.545 | **0.571 ± 0.021** (weighted vote) | 0.584 (Q-ctx) |

- The best bias is always **negative** (anti-neutral): the specialists are too conservative.
- Single-prompt baselines sit *above* the curve (L-utt +0.038, Q-ctx +0.026): one model seeing everything beats six partial views pooled.

## A4 — Error propagation → `results/a4_error_propagation.md`, `figures/a4_accuracy_by_position.pdf`

- **No error cascades.** P(error | previous error) − P(error | previous correct) is the same for the councils as for single-prompt baselines (all differences n.s.).
- **The feedback loop makes labels sticky.** When the gold label changes between consecutive utterances, the council repeats its previous label 7–9 points more often than context baselines (L-council vs L-ctx +0.086, Q-council vs Q-ctx +0.070, both significant; vs L-ctx+bio n.s.).
- No accuracy trend with position in the dialogue.
- → Motivates B5 (remove `prior_council_result`).

## A5 — Specialist redundancy and confusion → `results/a5_redundancy_confusion.md`, `figures/a5_confusion.pdf`

| Llama specialist | accuracy | predicts neutral | neutral recall |
|---|---|---|---|
| character_profiler | 0.52 | **91%** | 0.98 |
| relational_graph_manager | 0.51 | 77% | 0.88 |
| social_dynamics_expert | 0.51 | 74% | 0.86 |
| context_manager | **0.24** | 11% | 0.17 |
| emotional_shift_detector | 0.49 | 34% | 0.52 |
| empathy_reasoner | **0.23** | 26% | 0.25 |

(Gold neutral share: 48%.)

- **Llama specialists split into two broken camps**: three that say "neutral" almost always, and two (context_manager, empathy_reasoner) that are below the majority-class rate and almost never say neutral — contamination reappearing inside individual agents.
- **social_dynamics_expert ≈ relational_graph_manager** (κ = 0.93, correctness correlation 0.96) — it consumes that agent's output and copies it. Effective council size ≈ 5.
- Qwen specialists are more homogeneous (mean κ 0.36 vs 0.21) and all at least moderately competent; all still lean neutral.
- Confusion matrices: L-ctx's failure is neutral → surprise/joy (29% / 26%); the councils' failure is everything → neutral (joy → neutral 47% L-council, 44% Q-council).

## A6 — Cost → `results/a6_cost.md`

| | calls / utt | est. input tokens / utt | est. output tokens / utt |
|---|---|---|---|
| single prompt (ctx+bio) | 1 | ≈ 330 | ≈ 60 |
| council | 7 | ≈ 7,500 (**≈ 23×**) | ≈ 1,100 (lower bound for Qwen) |

Generation settings differ across conditions — single prompts `max_tokens=200`, Llama council 1200, Qwen council 2048, aggregator-only re-runs 2048 — must be reported. The Qwen *thinking* model with `max_tokens=200` in the single-prompt baselines may have had its reasoning truncated.

---

## What this changes in the paper

| Draft claim | Status after Tier A |
|---|---|
| Episode-arc confound in MELD (contribution 3) | **Not supported** → reframe as validated subsample |
| Conservative bias is structural | **Contradicted** → it is an operating point chosen by the aggregator rules (A3), and originates in the specialists (A2, A5) |
| Bottleneck is upstream of the aggregator (Finding 4) | **Reframe**: the information is present (66% of errors have a correct specialist), but neither the LLM aggregator nor a vote can identify the right minority; the LLM aggregator ≈ weighted vote |
| Council recovers neutral recall (Finding 3) | True, but because 3 of 6 specialists say neutral 74–91% of the time |
| New: council ≈ vote + bias; 23× cost; feedback loop → sticky labels; Llama specialists individually contaminated | add |

Implications for Tier B: B5 (no prior feedback) and B3 (decomposed rule removal) are well motivated. A **vote baseline** belongs in the main results table. A natural "fix" experiment is now obvious: replace the LLM aggregator with the CV-tuned weighted vote, or give the aggregator per-specialist reliability estimates.
