# MOSAIC — paper restructure and experiment plan

All numbers below come from `analysis/paper_tables.py` (700-utterance subsample, dialogue-clustered bootstrap 95% CIs). "sig" = CI excludes 0.

> **Updated after Tier A (2026-11-09)** — see [TIER_A_FINDINGS.md](TIER_A_FINDINGS.md) for the evidence behind C3, C4, C7, C8–C10.
>
> **Updated after Tier B/C (2026-11-16)** — see [TIER_B_FINDINGS.md](TIER_B_FINDINGS.md). C1, C2, C3 and C5 were revised and C11–C12 added (table below).

## 1. What the data actually supports

| # | Claim | Evidence | Status |
|---|---|---|---|
| C1 | **Context contamination is a small-model effect.** Injecting context / bio cards into a single prompt hurts Llama-3.1-8B (neutral-recall collapse), but not Qwen3-14B (think or no-think) or Llama-3.3-70B. | LG ctx −0.100, bio −0.161, ctx+bio −0.159 (sig); QN/QT/L70 all n.s. except QT+bio −0.036; leak fix changes nothing (−0.014 n.s.) | ✅ Tier B F1 |
| C1b | The thinking model is robust to the same injection. | Qwen +0.015 (n.s.) | ✅ as "robust", ❌ as "improves" |
| C2 | **Decomposition only helps where contamination exists, and the council never beats the best single prompt.** | council vs ctx+bio: LG +0.109 sig, QN −0.053 sig, QT +0.010, L70 −0.081 sig; council vs utt: LG −0.051, QN −0.050, L70 −0.078 (sig), QT +0.028 n.s.; L70 council 0.547 vs single prompts 0.62–0.64 | ✅ Tier B F2 — the main negative result |
| C2b | …but the council does not beat the best single prompt. | Llama −0.047 vs utt-only (sig); Qwen −0.039 vs ctx (sig) | ✅ must be stated honestly |
| C3 | **The LLM aggregator ≈ a CV-tuned confidence-weighted vote** on all four councils; overrides are net-harmful only for Llama-8B. | CV-tuned vote within 0.001–0.011 of council (LG, QN, QT, L70); overrides helpful/harmful 79/93 LG, 52/32 QN, 42/17 QT, 65/66 L70; original: 80/90 (L), 35/46 (Q) | ✅ A2, A3, Tier B F7 |
| C4 | **"Conservative bias" is an operating point, and it comes from the specialists.** The aggregator rules pick the point on the vote's neutral/minority curve; L-norule lies on the same curve. 3 of 6 Llama specialists predict neutral 74–91% of the time; the aggregator's overrides push *away* from neutral. | Llama disgust 0.21→0.53, fear 0.31→0.46, neutral 0.68→0.39 under rule inversion, ΔMF1 −0.004 (n.s.); 196 of 248 overrides leave a neutral plurality; optimal vote bias is anti-neutral | ✅ A2, A3, A5; replaces current Finding 6 framing |
| C5 | **The emotional-shift detector is the one specialist that matters everywhere**; others depend on the model. | −shf: LG −0.059, QT −0.020, QN −0.020 (sig); −soc LG −0.031 sig; −ctx/−emp QT −0.026/−0.028 sig; noise range 0.004–0.011 | ✅ Tier B F6 (same-host controls) |
| C6 | Small-model specialists are themselves contaminated. | Llama context_manager / empathy_reasoner acc ≈ 0.24, neutral recall 0.17 / 0.25 | ✅ new |
| C7 | Stratified subsample is a faithful proxy for the full test set; **the episode-arc confound is not present** in MELD test. | Same ranking (τ = 1.0), uniform −0.012…−0.026 offset, delta RMSE 0.006; episode clustering p = 0.65, position p = 0.23 | ✅ A1; the confound claim must be dropped |
| C8 | The prior-prediction feedback makes labels sticky but causes no error cascades. | sticky-error rate +0.086 (L vs L-ctx), +0.070 (Q vs Q-ctx), sig; error lift n.s. | ✅ A4 |
| C9 | Llama's specialists are individually contaminated / redundant. | ctx & emp accuracy 0.24; soc ≈ rel (κ 0.93) | ✅ A5 |
| C10 | Cost: 7 calls, ≈23× input tokens per utterance. | | ✅ A6 |
| C11 | **Thinking hurts single-prompt ERC** (same Qwen3-14B weights) by over-predicting neutral; no effect on the council. | QT − QN: −0.061…−0.098 on all single prompts (sig), pred-neutral 81–84% vs 56–74% (gold 48%); council +0.002 n.s. | ✅ Tier B F3 |
| C12 | **Noise floor and reproduction.** Identical aggregator re-runs vary by ≤0.011 WF1; the original council and old OpenRouter ablations reproduce on a pinned host. | ranges 0.004 / 0.005 / 0.011 (LG/QT/L70); all original-vs-re-run deltas n.s. | ✅ Tier B F4 |
| C4b | Rule effects flip sign by model family (operating-point view of C4). | rm-all: LG −0.046, L70 −0.034 (sig), QN +0.014, QT +0.033 (sig) | ✅ Tier B F5 |

Claims to drop or soften: "episode-arc confound" (A1), "bias is structural", "bottleneck is upstream of the aggregator", "7/8 removals hurt", "Qwen improves with context", "DeepSeek parsing failure" (it was empty API responses), "Qwen3 8B" (it is Qwen3-VL-8B-Thinking), and the architecture description (see §3).

## 2. Proposed structure

**Working title:** *Where Does Deliberation Help? Diagnosing a Multi-Agent LLM Council for Zero-Shot Emotion Recognition in Conversation*

1. **Introduction** — single-prompt ERC breaks under multi-signal input; does decomposing into a council help, and where does it fail? Contributions: C1–C2 (contamination, and that decomposition cures it), C3–C4 (the aggregator bottleneck and the neutral-policy dial), evaluation protocol (C7 + clustered CIs).
2. **Related work** — zero-shot / prompted LLM ERC (VowelPrompt, BiosERC, InstructERC …); multi-agent LLM debate, councils and mixture-of-agents; analyses of multi-agent failure modes; neutral-class / imbalance issues on MELD. *Verify every citation before use.*
3. **MOSAIC** — accurate description plus an **information-flow table** (which agent sees which input), the prior-prediction feedback loop, the output schema, and the aggregator policy. Figure.
4. **Evaluation protocol** — subsample construction, validity (C7, A1), metrics (WF1 *and* macro-F1, per-class recall), dialogue-clustered bootstrap, noise floor from repeat runs, disclosure of test-set prompt iteration and of train-label use in bio cards.
5. **Results, by research question**
   - RQ1: Does added context hurt single-prompt ERC, and for which models? (C1)
   - RQ2: Does decomposition recover the loss? (C2, C2b)
   - RQ3: Where is the bottleneck? (C3, C6, 70B aggregator)
   - RQ4: What does the aggregation policy do? (C4 and the operating curve, A3)
   - RQ5: Which specialists matter? (C5, with R1/R2 controls)
6. **Analysis** — error propagation through the prior-prediction loop, aggregator faithfulness (when it overrides the specialist majority, is it right?), confusion matrices, cost (≈7× calls / tokens per utterance).
7. **Discussion, Limitations, Ethics** (Friends data, emotion inference on people, LLM cost). **Appendix**: all prompts, per-class tables, full-test numbers, run settings (provider, max_tokens, temperature).

## 3. Paper–code mismatches to fix in text

- All 6 agents run **per utterance**, sequentially; "Layer 1" does not run once per dialogue.
- Only `social_dynamics_expert` consumes Layer 1 outputs.
- The aggregator receives **all 6** specialist outputs + raw 3-turn context + bio card + **its own previous prediction in the dialogue** (`prior_council_result`).
- Output fields are `meld_label`, `confidence`, `reasoning` + role-specific facts (not `emotion_signal` / `evidence_span`).
- Rule ablation edits only the aggregator prompt and *inverts* the policy ("without defaulting to neutral", removes surprise/disgust/fear exceptions).
- Ablations re-ran only the aggregator on cached specialist outputs and the cached prior prediction, via a different provider.
- The 70B condition re-generated the specialists (5–8% of their outputs differ from the 8B run at temperature 0), so the specialists were not exactly held fixed.

## 4. Experiments

### Tier A — no API calls (analysis of existing logs) — ✅ DONE, see TIER_A_FINDINGS.md

| ID | Experiment | Supports |
|---|---|---|
| A1 | **Episode-arc confound evidence.** On the 8 full-test logs, simulate naive sampling (contiguous dialogue blocks, random utterances, random scenes) vs stratified; compare bias/variance of WF1 against the full set. If no confound shows up, reframe as "stratified + whole-dialogue subsample, validated" (C7). | §4 |
| A2 | **Aggregator faithfulness.** Agreement with specialist plurality; accuracy when it follows vs overrides; which specialist it sides with (`dominant_agent`). | C3 |
| A3 | **Operating curve from cached packets.** Confidence-weighted votes with a neutral threshold swept 0→1 → neutral-recall vs minority-recall / WF1 / MF1 curve; place council, norule and baselines on it. | C4 |
| A4 | **Error propagation.** Accuracy by utterance position; P(error at t ∣ error at t−1) for the council vs single prompt. | §6 |
| A5 | Pairwise specialist error correlation (redundancy) and confusion matrices. | C5, §6 |
| A6 | Token / call cost per condition (prompt lengths × calls). | §6 |

### Tier B — cheap, aggregator-only re-runs on cached packets (~700 calls each) — ✅ DONE, see TIER_B_FINDINGS.md

| ID | Experiment | Status |
|---|---|---|
| B1 | R1 / R2 controls (nothing dropped, OpenRouter) | **ready**: `run_ablation_sprint.py --run-id R1/R2` |
| B2 | Repair silent-neutral rows in Qwen logs (~77 calls) | **ready**: `--repair` |
| B3 | True rule removal, decomposed: (i) no neutral default, (ii) no label exceptions, (iii) no "challenge non-neutral" step — without the anti-neutral sentence | needs 3 prompt files + configs |
| B4 | 2 extra repeat runs of R1/R2 → noise floor | config only |
| B5 | No `prior_council_result` (feedback-loop ablation) | small code change |
| B6 | Aggregator sees the packet only (no raw context / bio) | small code change |

### Tier C — full-pipeline runs (7 calls × 700 per run) — C1 done as Qwen3-14B think/no-think, C3 done as all-70B council; C2, C4 open

| ID | Experiment | Why |
|---|---|---|
| C1 | **Context contamination is a small-model effect.** Injecting context / bio cards into a single prompt hurts Llama-3.1-8B (neutral-recall collapse), but not Qwen3-14B (think or no-think) or Llama-3.3-70B. | LG ctx −0.100, bio −0.161, ctx+bio −0.159 (sig); QN/QT/L70 all n.s. except QT+bio −0.036; leak fix changes nothing (−0.014 n.s.) | ✅ Tier B F1 |
| C2 | **Decomposition only helps where contamination exists, and the council never beats the best single prompt.** | council vs ctx+bio: LG +0.109 sig, QN −0.053 sig, QT +0.010, L70 −0.081 sig; council vs utt: LG −0.051, QN −0.050, L70 −0.078 (sig), QT +0.028 n.s.; L70 council 0.547 vs single prompts 0.62–0.64 | ✅ Tier B F2 — the main negative result |
| C3 | **The LLM aggregator ≈ a CV-tuned confidence-weighted vote** on all four councils; overrides are net-harmful only for Llama-8B. | CV-tuned vote within 0.001–0.011 of council (LG, QN, QT, L70); overrides helpful/harmful 79/93 LG, 52/32 QN, 42/17 QT, 65/66 L70; original: 80/90 (L), 35/46 (Q) | ✅ A2, A3, Tier B F7 |
| C4 | Second dataset — IEMOCAP (request access now) or DailyDialog | tests the neutral-majority explanation of C4 |

**Suggested order:** A1–A6 and B1–B2 first (days, ≈ free) → rewrite §3–§5 → B3–B6 → C1 → C2–C4 if aiming beyond a workshop.

**Venue fit:** as a diagnostic paper — Insights from Negative Results (ACL/EMNLP workshop) or WASSA after Tier A+B; an ARR main/short submission realistically needs C1 + C4.
