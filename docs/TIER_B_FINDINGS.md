# Tier B/C findings: fixed baselines, controls, three more model arms

Runs: 2026-11-11 → 2026-11-16. 56 conditions, every one 700/700 rows on the fixed subsample.
Numbers come from `analysis/b_tier_results.py` → `analysis/results/b_tier_*.csv` and `b_tier_results.md`.
WF1 = weighted F1. CIs are a 2000-sample dialogue-clustered bootstrap. "sig" means the paired 95% CI excludes 0.

## What changed relative to the original experiments

- **One host per model, pinned through OpenRouter with no fallback.**
  - Llama-3.1-8B → Groq, the same host as the original council.
  - Qwen3-14B → DeepInfra fp8.
  - Llama-3.3-70B → DeepInfra fp8.
- **Fixed single-prompt baselines** (`scripts/run_pipeline.py`):
  - Context is the previous ≤3 utterances from the *same dialogue*. The original notebooks leaked context from other dialogues on 36% of rows.
  - "bio" means the bio card only. The original version also included history.
  - ctx+bio uses 3 turns. The original used 5.
- **Failed calls are never logged as neutral.** Every row carries `parse_status`, `finish_reason`, the provider and the cost.
- **Same-host controls.** Re-running the aggregator with nothing changed gives the noise floor that all ablations are compared against.
- **Rule ablations remove the rules** (`council_aggregator_rm_*.txt`). The original "no-rule" prompt inverted them. Both versions are reported.
- **Model arms:**
  - Qwen3-14B with thinking on (QT) and off (QN): same weights, so this is a clean test of reasoning.
  - Llama-3.3-70B (L70): a scale test, with the full council.
  - These replace Qwen3-VL-8B-Thinking, which is no longer served.

## Headline table (WF1, 95% CI)

| | utt | +ctx | +bio | +ctx+bio | council |
|---|---|---|---|---|---|
| Llama-3.1-8B (LG) | **0.540** [.50,.58] | 0.439 | 0.378 | 0.381 | 0.489 |
| Qwen3-14B no-think (QN) | 0.578 | **0.597** | 0.564 | 0.581 | 0.528 |
| Qwen3-14B think (QT) | 0.502 | 0.499 | 0.466 | 0.520 | **0.530** |
| Llama-3.3-70B (L70) | 0.625 | **0.644** [.61,.68] | 0.616 | 0.628 | 0.547 |

## Findings

### F1. Context contamination is a small-model effect, not a general one

- **Llama-8B:** adding context, the bio card, or both lowers WF1 by 0.100, 0.161 and 0.159. All three are significant, and in each case neutral recall collapses (0.57 → 0.21–0.31).
- **The other three models:** QN, QT and L70 show no significant change for any addition (|Δ| ≤ 0.02). The one exception is QT with the bio card (−0.036).
- **The context-leak bug did not cause the original result.** The old leaky L-ctx and the fixed LG-ctx differ by −0.014, which is not significant.

**Paper:** C1 holds only for Llama-3.1-8B. State it that way.

### F2. The council never beats the best single prompt

| model | council − same-information prompt (ctx+bio) | council − utterance only |
|---|---|---|
| LG | **+0.109 (sig)** | −0.051 (sig) |
| QN | −0.053 (sig) | −0.050 (sig) |
| QT | +0.010 (n.s.) | +0.028 (n.s.) |
| L70 | −0.081 (sig) | −0.078 (sig) |

- The council recovers the loss from contamination only where contamination exists, which is Llama-8B.
- For every model except QT, the council is significantly *worse* than the plain utterance-only prompt.
- **The council caps performance at scale.** L70 single prompts score 0.62–0.64, but the L70 council scores 0.547.
- 8B → 70B improves utterance-only by +0.086 and the council by +0.058. Both are significant, but the council gains less.

**Paper:** C2 ("decomposition fixes contamination") becomes conditional. The main negative result is that the council costs about 23× the input tokens and does not beat a single prompt.

### F3. Thinking hurts single prompts and is neutral for the council

- **Single prompts:** QT is below QN by 0.061–0.098 WF1 on all four (all sig) and by 0.08–0.20 in minority recall.
- **The mechanism is over-predicting neutral.** QT labels 81–84% of utterances neutral, against 56–74% for QN. Gold neutral is 48%.
- **Council:** QT vs QN differs by +0.002 (n.s.).
- **Paper:** "more reasoning ⇒ better ERC" does not hold. Reasoning makes this model more conservative.

### F4. The noise floor is small, and the original numbers reproduce

- **Identical re-runs of the aggregator:**

  | model | WF1 range | label agreement |
  |---|---|---|
  | LG | 0.004 | 98.5% |
  | QT | 0.005 | 97.3% |
  | L70 | 0.011 | 93.4% |

- **The original council against a same-host re-run:** every comparison is n.s.
  - L-council vs LG-ctrl1: +0.012.
  - L-council vs the full end-to-end re-run: −0.017.
  - QT, QN and L70 councils vs their own re-runs: |Δ| ≤ 0.006.
- **The old OpenRouter ablations against same-host Groq re-runs:** all n.s., |Δ| ≤ 0.02. **The provider change did not drive the original ablation results.**

### F5. Which rules help depends on the model. They set an operating point and add no information.

Change in WF1 against the same-host control:

| ablation | LG | L70 | QN | QT |
|---|---|---|---|---|
| all three rules removed | **−0.046** | **−0.034** | +0.014 | **+0.033** |
| rules inverted (original "no-rule") | **−0.064** | | | **+0.031** |
| neutral default removed | −0.029 (p≈.05) | | | |
| challenge-non-neutral step removed | **−0.041** | | | |
| surprise/disgust/fear exceptions removed | +0.001 | | | |
| no prior-prediction feedback | **−0.031** | −0.014 | −0.001 | +0.010 |
| packet only (no raw context or bio) | −0.007 | | | |

- **The neutral-leaning rules help the Llama aggregators at both sizes and hurt Qwen-think.** Qwen-think's specialists already predict neutral 68–91% of the time, so rules that push towards neutral overshoot.
- **This matches C4.** The rules move the council along the specialists' vote curve, and the best point depends on where the specialists already sit.
- **Within the rules, the "challenge non-neutral claims" step does the work.** The emotion exceptions do nothing.
- **Prior-prediction feedback helps only Llama-8B.**
- **Raw context is never needed by the aggregator.**

### F6. The emotional-shift detector is the one specialist that matters every time

Change in WF1 when a specialist is dropped from the packet:

| dropped | LG | QT | QN |
|---|---|---|---|
| emotional_shift_detector | **−0.059** | **−0.020** | **−0.020** |
| social_dynamics_expert | **−0.031** | −0.008 | |
| context_manager | −0.014 | **−0.026** | |
| empathy_reasoner | −0.013 | **−0.028** | |

- These effects are 2–6× the noise range.
- **This replaces the earlier claim that no single Qwen specialist matters.** That claim came from the Qwen-VL-8B arm and does not hold for Qwen3-14B.

### F7. The council is a tuned vote: the C3 result replicates on all four councils

| council | council WF1 | plain vote | CV-tuned vote | follows plurality | overrides helpful/harmful | errors with a correct specialist |
|---|---|---|---|---|---|---|
| LG | 0.489 | 0.459 | 0.478 | 62% | 79 / 93 | 63% |
| QN | 0.528 | 0.502 | 0.526 | 81% | 52 / 32 | 42% |
| QT | 0.530 | 0.511 | 0.528 | 88% | 42 / 17 | 32% |
| L70 | 0.547 | 0.513 | 0.546 | 73% | 65 / 66 | 46% |

- **The tuned vote matches the council.** A specialist vote with a neutral bias tuned by cross-validation lands within 0.001–0.011 WF1 of every council, inside the vote's CV standard deviation of about 0.02.
- **C3 needs one correction.** Overrides are net-harmful only for Llama-8B. They are net-helpful for both Qwen arms and break even at 70B. The aggregator still adds nothing beyond what a tuned vote achieves.
- **The specialists are the conservative part, in every council.** character_profiler labels 87–94% of utterances neutral, and relational_graph_manager labels 60–91% neutral.

## Cost

| | |
|---|---|
| Tier B/C runs, summed over the CSVs | **$8.79** |
| Account spend | $9.98 (of $10.92; $0.94 left) |
| Lost to an accidental double run (about $1 of calls written twice, deduplicated) and the rate-limited retries | ≈ $1.2 |
| Llama-8B council (Groq) | $0.32 |
| Qwen-14B council | $0.80 (thinking off) / $1.19 (thinking on) |
| Llama-70B council | $0.77 |
| One aggregator-only run | $0.07–0.27 |
| One single-prompt run | $0.01–0.10 |

## Known issues

- **Out-of-taxonomy labels.** About 0.5–4% of aggregator outputs use labels outside the 7 classes (e.g. "frustration", "amusement"). They are logged as `invalid_label` and scored as neutral, which is how the original pipeline handled them. L70 has the most: 17–27 per run.
- **429 retries.** DeepInfra rate limits interrupted 4 runs. The scripts resumed each one, and no row is a fallback.
- **Two processes wrote at once.** For about an hour two aggregator chains wrote to the same files. Two files ended up with stray header lines, which were removed. Every log was then checked for exactly 700 unique subsample IDs.

## What this does to the paper plan

| claim | status |
|---|---|
| C1 (contamination) | Holds for Llama-8B only (F1) |
| C2 (decomposition fixes it) | Only where contamination exists. Add the negative result that the council ≤ the best single prompt for every model and at 70B (F2) |
| C3 (aggregator ≈ tuned vote) | Replicates ×4. Revise "overrides net-harmful" to "Llama-8B only" (F7) |
| C4 (rules set an operating point) | Strengthened: the best setting of the rules flips sign between model families (F5) |
| C5 (specialist necessity) | Revised: the shift detector matters for all three models tested (F6) |
| C11 (new) | Thinking lowers single-prompt ERC by over-predicting neutral (F3) |
| C12 (new) | Noise floor plus reproduction of the original runs (F4); goes in the evaluation-protocol section |
