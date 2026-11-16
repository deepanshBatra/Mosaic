#!/usr/bin/env bash
# Tier C follow-up, run after run_qwen.sh with leftover credit (priority order; each run is
# budget-capped and BudgetGuard stops everything at the $0.75 account reserve).
#   1. Scale: Llama-3.3-70B (DeepInfra fp8) -- same baselines + full council as the 8B arms.
#   2. 70B aggregator noise floor + key ablations on its own council cache.
#   3. Qwen3-14B no-think aggregator ablations (mirror of the think-arm Q5 set).
set -u
cd "$(dirname "$0")/../.."
P=".venv/Scripts/python.exe"; export PYTHONIOENCODING=utf-8
run() { echo; echo "===== $* ====="; "$@" || echo "!!!!! FAILED: $*"; }
$P -c "import sys; sys.path.insert(0,'scripts'); from openrouter_client import remaining_credit; print(f'[followup] credit left: \${remaining_credit():.2f}')"

M=meta-llama/llama-3.3-70b-instruct; PR=DeepInfra
for m in utt ctx bio ctxbio; do run $P scripts/run_pipeline.py --mode $m --model $M --provider $PR --name llama33_70b_$m --budget 0.15; done
run $P scripts/run_pipeline.py --mode council --model $M --provider $PR --name llama33_70b_council --concurrency 6 --budget 1.50
C=logs/tier_b/llama33_70b_council.csv
for r in 1 2; do run $P scripts/run_aggregator.py --cache $C --model $M --provider $PR --name llama33_70b_agg_control_r$r --repeat $r --budget 0.30; done
run $P scripts/run_aggregator.py --cache $C --model $M --provider $PR --name llama33_70b_agg_rm_all --prompt council_aggregator_rm_all.txt --budget 0.30
run $P scripts/run_aggregator.py --cache $C --model $M --provider $PR --name llama33_70b_agg_no_prior --no-prior --budget 0.30

M=qwen/qwen3-14b; C=logs/tier_b/qwen3_14b_nothink_council.csv
run $P scripts/run_aggregator.py --cache $C --model $M --provider DeepInfra --reasoning off --name qwen3_14b_nothink_agg_control_r1 --repeat 1 --budget 0.35
run $P scripts/run_aggregator.py --cache $C --model $M --provider DeepInfra --reasoning off --name qwen3_14b_nothink_agg_rm_all --prompt council_aggregator_rm_all.txt --budget 0.35
run $P scripts/run_aggregator.py --cache $C --model $M --provider DeepInfra --reasoning off --name qwen3_14b_nothink_agg_no_prior --no-prior --budget 0.35
run $P scripts/run_aggregator.py --cache $C --model $M --provider DeepInfra --reasoning off --name qwen3_14b_nothink_agg_loo_emotional_shift_detector --drop-agent emotional_shift_detector --budget 0.35
$P -c "import sys; sys.path.insert(0,'scripts'); from openrouter_client import remaining_credit; print(f'[followup] credit left: \${remaining_credit():.2f}')"
echo "FOLLOWUP DONE"
