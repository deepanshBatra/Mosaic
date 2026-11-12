#!/usr/bin/env bash
# Tier B, LLaMA-3.1-8B arm. Everything pinned to Groq -- the same host as the original
# Groq council run, so the controls isolate prompt/manipulation effects from provider effects.
# Order = priority. Each line has its own USD cap; re-running resumes where it stopped.
set -u
cd "$(dirname "$0")/../.."
P=".venv/Scripts/python.exe"; export PYTHONIOENCODING=utf-8
M=meta-llama/llama-3.1-8b-instruct; PR=Groq; C=logs/llama3.1_8b_mosaic_council.csv
run() { echo; echo "===== $* ====="; "$@" || echo "!!!!! FAILED: $*"; }

# fixed single-prompt baselines (same-dialogue 3-turn context; true bio-only)
for m in utt ctx bio ctxbio; do run $P scripts/run_pipeline.py --mode $m --model $M --provider $PR --name llama31_8b_groq_$m --budget 0.10; done
# aggregator-only on the ORIGINAL council's cached specialist outputs
for r in 1 2 3; do run $P scripts/run_aggregator.py --cache $C --model $M --provider $PR --name llama31_8b_groq_agg_control_r$r --repeat $r --budget 0.15; done
run $P scripts/run_aggregator.py --cache $C --model $M --provider $PR --name llama31_8b_groq_agg_norule_inverted --prompt council_aggregator_norule.txt --budget 0.15
for v in rm_neutral_default rm_challenge rm_exceptions rm_all; do run $P scripts/run_aggregator.py --cache $C --model $M --provider $PR --name llama31_8b_groq_agg_$v --prompt council_aggregator_$v.txt --budget 0.15; done
run $P scripts/run_aggregator.py --cache $C --model $M --provider $PR --name llama31_8b_groq_agg_no_prior --no-prior --budget 0.15
run $P scripts/run_aggregator.py --cache $C --model $M --provider $PR --name llama31_8b_groq_agg_packet_only --packet-only --budget 0.15
for a in context_manager empathy_reasoner emotional_shift_detector social_dynamics_expert; do run $P scripts/run_aggregator.py --cache $C --model $M --provider $PR --name llama31_8b_groq_agg_loo_$a --drop-agent $a --budget 0.15; done
# full council, end to end, on the same host (reproducibility of the original run)
run $P scripts/run_pipeline.py --mode council --model $M --provider $PR --name llama31_8b_groq_council --concurrency 6 --budget 0.50
echo "LLAMA ARM DONE"
