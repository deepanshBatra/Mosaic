#!/usr/bin/env bash
# Tier B/C, Qwen3-14B arm: identical weights with thinking ON vs OFF (DeepInfra fp8, pinned).
# Replaces the Qwen3-VL-8B-Thinking arm (model no longer on OpenRouter).
set -u
cd "$(dirname "$0")/../.."
P=".venv/Scripts/python.exe"; export PYTHONIOENCODING=utf-8
M=qwen/qwen3-14b; PR=DeepInfra
run() { echo; echo "===== $* ====="; "$@" || echo "!!!!! FAILED: $*"; }

for t in think nothink; do
  R=$([ $t = think ] && echo on || echo off)
  for m in utt ctx bio ctxbio; do run $P scripts/run_pipeline.py --mode $m --model $M --provider $PR --reasoning $R --name qwen3_14b_${t}_$m --budget 0.20; done
  run $P scripts/run_pipeline.py --mode council --model $M --provider $PR --reasoning $R --name qwen3_14b_${t}_council --concurrency 6 --budget 1.80
done
# aggregator-only ablations on the thinking council's own cached specialist outputs
C=logs/tier_b/qwen3_14b_think_council.csv
for r in 1 2; do run $P scripts/run_aggregator.py --cache $C --model $M --provider $PR --reasoning on --name qwen3_14b_think_agg_control_r$r --repeat $r --budget 0.50; done
run $P scripts/run_aggregator.py --cache $C --model $M --provider $PR --reasoning on --name qwen3_14b_think_agg_rm_all --prompt council_aggregator_rm_all.txt --budget 0.50
run $P scripts/run_aggregator.py --cache $C --model $M --provider $PR --reasoning on --name qwen3_14b_think_agg_no_prior --no-prior --budget 0.50
run $P scripts/run_aggregator.py --cache $C --model $M --provider $PR --reasoning on --name qwen3_14b_think_agg_norule_inverted --prompt council_aggregator_norule.txt --budget 0.50
for a in context_manager empathy_reasoner emotional_shift_detector social_dynamics_expert; do run $P scripts/run_aggregator.py --cache $C --model $M --provider $PR --reasoning on --name qwen3_14b_think_agg_loo_$a --drop-agent $a --budget 0.50; done
echo "QWEN ARM DONE"
