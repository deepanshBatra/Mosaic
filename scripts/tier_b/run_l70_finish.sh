#!/usr/bin/env bash
# Finish the Llama-3.3-70B arm after DeepInfra 429s: resume the council at low concurrency, then its aggregator runs.
set -u
cd "$(dirname "$0")/../.."
P=".venv/Scripts/python.exe"; export PYTHONIOENCODING=utf-8
run() { echo; echo "===== $* ====="; "$@" || echo "!!!!! FAILED: $*"; }
M=meta-llama/llama-3.3-70b-instruct; PR=DeepInfra; C=logs/tier_b/llama33_70b_council.csv
# (council already complete)
for r in 1 2; do run $P scripts/run_aggregator.py --cache $C --model $M --provider $PR --name llama33_70b_agg_control_r$r --repeat $r --concurrency 4 --budget 0.30; done
run $P scripts/run_aggregator.py --cache $C --model $M --provider $PR --name llama33_70b_agg_rm_all --prompt council_aggregator_rm_all.txt --concurrency 4 --budget 0.30
run $P scripts/run_aggregator.py --cache $C --model $M --provider $PR --name llama33_70b_agg_no_prior --no-prior --concurrency 4 --budget 0.30
$P -c "import sys; sys.path.insert(0,'scripts'); from openrouter_client import remaining_credit; print(f'[l70] credit left: \${remaining_credit():.2f}')"
echo "L70 DONE"
