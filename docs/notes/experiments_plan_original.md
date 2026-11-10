Before listing, let me map your actual agents to the roles we discussed, because two of them change the experiment design:
Your agent fileRole in pipelineGroupcontext_managerDialogue history + turn trackingContext & temporalemotional_shiftTone/topic transition detectionContext & temporalcharacter_profilerDynamic speaker profile (+ you have static persona too)Speakerrelational_graphInter-character relationship stateSpeakersocial_dynamics_expertGroup/power dynamic, social contextStructuralempathy_reasonerLiteral vs. intended emotion, sarcasmStructuralcouncil_aggregatorChief Justice — final labelAggregator
The static persona files are a separate, pre-computed input — this is important because it lets you run one experiment that directly compares against BiosERC's approach (static LLM bios) without building a full council.

Essential experiment list
Tier 1 — Single-prompt baselines (no agents)
These are your comparison anchors. All on MELD test set first, then IEMOCAP.
E1 — LLaMA 3.1 8B, utterance only, no context, no persona

The absolute floor. Matches the "Zero-Shot Baseline / Transcript" row from VowelPrompt's table.
E2 — LLaMA 3.1 8B, utterance + last-3-turn context, no persona

Matches "Transcript & Context." This is the fairest single-prompt comparison for your council because your agents also receive context.
E3 — LLaMA 3.1 8B, utterance + context + static character persona injected into prompt

This is critical. It tests whether your pre-computed persona files alone (the BiosERC-style approach) give a gain without any agent council at all. If E3 already scores well, you need to prove the full council adds beyond it.

Tier 2 — Full council, model sensitivity
E4 — Full council, all-8B, utterance only (no context fed to agents)

Paired with E1. Isolates the gain from decomposition alone, no context advantage.
E5 — Full council, all-8B, utterance + last-3-turn context fed to agents

Paired with E2. Your all-8B main result.
E6 — Full council, hybrid (8B specialists + 70B council_aggregator), utterance + context

Your headline experiment. This is the number you lead with in the abstract.
E7 — Full council, all-70B, utterance + context

Upper bound. One row in your results table, costs ~$12 on Together.ai for both datasets combined.

Tier 3 — Backward ablation from E6
Remove one specialist at a time from E6 (hybrid, with context). The council_aggregator always stays. Run on MELD first — if time is short, MELD ablation alone is sufficient for a workshop paper.
E8 — E6 minus context_manager
E9 — E6 minus emotional_shift
E10 — E6 minus character_profiler
E11 — E6 minus relational_graph
E12 — E6 minus social_dynamics_expert
E13 — E6 minus empathy_reasoner
E14 — council_aggregator only, no specialist agents, utterance + context fed directly

This is your most important ablation. It answers: does the multi-agent decomposition help beyond just using a stronger model (70B) with a well-written prompt? If E14 scores close to E6, your architecture story weakens. If there's a clear gap, you have a strong argument.

Tier 4 — Static persona ablation (positions against BiosERC)
E15 — Full council, hybrid, utterance + context + static persona injected into all agents

Compare against E6. Does adding the pre-computed persona on top of the dynamic character_profiler help or hurt? This tells you whether your dynamic profiling agent is redundant given the static files.
E16 — Full council, hybrid, utterance + context + static persona, but character_profiler removed

If E15 > E6 and E16 ≈ E15, then the static persona replaces the character_profiler and you should report that as a finding.

Run order (optimized for speed)
Day 1:  E1, E2, E3          ← baselines, ~$1, catch pipeline bugs
Day 2:  E4, E5              ← all-8B council, check if decomposition helps at all
Day 3:  E6                  ← hybrid council, your main result
Day 4:  E14                 ← council_aggregator only, most critical ablation
Day 5:  E8–E13              ← full backward ablation
Day 6:  E7, E15, E16        ← upper bound + persona ablations
Day 7:  Repeat E1–E6 on IEMOCAP

What goes in the paper
Paper sectionExperimentsMain results tableE1, E2, E3, E5, E6, E7 + published baselines (VowelPrompt, GPT-4o)Ablation tableE6 vs. E8–E14Static persona analysisE3, E6, E15, E16Model sensitivityE5, E6, E7 (8B vs. hybrid vs. 70B)