#!/usr/bin/env bash
# Robust finisher for the remaining aggregator runs: waits for network before each run and
# keeps re-passing (runs resume) until every target has 700 rows or MAX_PASSES is reached.
set -u
cd "$(dirname "$0")/../.."
P=".venv/Scripts/python.exe"; export PYTHONIOENCODING=utf-8
MAX_PASSES=${MAX_PASSES:-5}
wait_net() { for i in $(seq 1 120); do $P -c "import socket; socket.gethostbyname('openrouter.ai')" 2>/dev/null && return 0; echo "[net] offline, waiting..."; sleep 30; done; return 1; }
rows() { [ -f "logs/tier_b/$1.csv" ] && $P -c "import pandas as pd,sys;print(len(pd.read_csv(sys.argv[1])))" "logs/tier_b/$1.csv" || echo 0; }
L=meta-llama/llama-3.3-70b-instruct; LC=logs/tier_b/llama33_70b_council.csv
Q=qwen/qwen3-14b; QC=logs/tier_b/qwen3_14b_think_council.csv
JOBS=(
 "llama33_70b_agg_control_r2|--cache $LC --model $L --provider DeepInfra --repeat 2 --concurrency 4 --budget 0.30"
 "llama33_70b_agg_rm_all|--cache $LC --model $L --provider DeepInfra --prompt council_aggregator_rm_all.txt --concurrency 4 --budget 0.30"
 "llama33_70b_agg_no_prior|--cache $LC --model $L --provider DeepInfra --no-prior --concurrency 4 --budget 0.30"
 "qwen3_14b_think_agg_control_r1|--cache $QC --model $Q --provider DeepInfra --reasoning on --repeat 1 --concurrency 6 --budget 0.50"
 "qwen3_14b_think_agg_no_prior|--cache $QC --model $Q --provider DeepInfra --reasoning on --no-prior --concurrency 6 --budget 0.50"
 "qwen3_14b_think_agg_norule_inverted|--cache $QC --model $Q --provider DeepInfra --reasoning on --prompt council_aggregator_norule.txt --concurrency 6 --budget 0.50"
 "qwen3_14b_think_agg_loo_context_manager|--cache $QC --model $Q --provider DeepInfra --reasoning on --drop-agent context_manager --concurrency 6 --budget 0.50"
 "qwen3_14b_think_agg_loo_empathy_reasoner|--cache $QC --model $Q --provider DeepInfra --reasoning on --drop-agent empathy_reasoner --concurrency 6 --budget 0.50"
 "qwen3_14b_think_agg_loo_emotional_shift_detector|--cache $QC --model $Q --provider DeepInfra --reasoning on --drop-agent emotional_shift_detector --concurrency 6 --budget 0.50"
 "qwen3_14b_think_agg_loo_social_dynamics_expert|--cache $QC --model $Q --provider DeepInfra --reasoning on --drop-agent social_dynamics_expert --concurrency 6 --budget 0.50"
)
for pass in $(seq 1 $MAX_PASSES); do
  left=0
  for j in "${JOBS[@]}"; do
    name=${j%%|*}; args=${j#*|}
    [ "$(rows $name)" -ge 700 ] && continue
    left=1; wait_net || { echo "network down for 1h, giving up"; exit 1; }
    echo; echo "===== pass $pass: $name ====="
    $P scripts/run_aggregator.py --name $name $args || echo "!!!!! FAILED: $name"
  done
  [ $left = 0 ] && break
done
for j in "${JOBS[@]}"; do echo "${j%%|*} $(rows ${j%%|*})/700"; done
$P -c "import sys; sys.path.insert(0,'scripts'); from openrouter_client import remaining_credit; print(f'[finish] credit left: \${remaining_credit():.2f}')"
echo "FINISH DONE"
