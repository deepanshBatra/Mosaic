#!/usr/bin/env bash
# Tier E: few-shot diagnosis on the utterance-only prompt, temperature 0, same pinned hosts as Tier B/C.
# Examples (training split only) are fixed in data/fewshot_examples.json -- build once with
#   .venv/Scripts/python.exe scripts/build_fewshot_examples.py
# Modes: fs_retr (7 most similar + labels) | fs_rand (7 random) | fs_bal (one per label) | fs_retr_nolab (retrieved, no labels)
# Output: logs/tier_b/fs/<backbone>_<mode>.csv (resumable).  Analysis: analysis/e_fewshot.py
#   usage: [ONLY="<stem> ..."] bash scripts/tier_b/run_fewshot.sh [MODES="fs_retr fs_rand fs_bal fs_retr_nolab"]
set -u
cd "$(dirname "$0")/../.."
P=".venv/Scripts/python.exe"; export PYTHONIOENCODING=utf-8
MODES=${1:-"fs_retr fs_rand fs_bal fs_retr_nolab"}
run() { echo; echo "===== $* ====="; "$@" || echo "!!!!! FAILED: $*"; }

# stem | model | provider | reasoning | per-run budget (USD, ~2x the expected cost of one 700-utt run)
ARMS=(
  "llama31_8b_groq|meta-llama/llama-3.1-8b-instruct|Groq|none|0.06"
  "qwen3_14b_nothink|qwen/qwen3-14b|DeepInfra|off|0.12"
  "llama33_70b|meta-llama/llama-3.3-70b-instruct|DeepInfra|none|0.12"
  "qwen3_14b_think|qwen/qwen3-14b|DeepInfra|on|0.30"
)
for arm in "${ARMS[@]}"; do
  IFS='|' read -r stem model prov reas bud <<< "$arm"
  if [ -n "${ONLY:-}" ] && [[ " $ONLY " != *" $stem "* ]]; then continue; fi
  for m in $MODES; do
    run $P scripts/run_pipeline.py --mode "$m" --model "$model" --provider "$prov" --reasoning "$reas" \
        --name "fs/${stem}_${m}" --budget "$bud"
  done
done
echo "FEW-SHOT DONE"
