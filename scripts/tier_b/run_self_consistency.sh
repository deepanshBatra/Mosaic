#!/usr/bin/env bash
# Tier D: self-consistency. N independent temperature-0.7 samples of the SAME single prompt,
# majority-voted afterwards by analysis/d_self_consistency.py. Same pinned hosts as Tier B/C.
# Arms: utt (simplest prompt, beat the council for 3/4 backbones) and ctxbio (same information as the council).
# Each sample is its own resumable run: logs/tier_b/sc/<backbone>_<mode>_s<k>.csv
#   usage: [ONLY="<stem> ..."] bash scripts/tier_b/run_self_consistency.sh [N_SAMPLES=5] [MODES="utt ctxbio"]
set -u
cd "$(dirname "$0")/../.."
P=".venv/Scripts/python.exe"; export PYTHONIOENCODING=utf-8
N=${1:-5}; MODES=${2:-"utt ctxbio"}; T=0.7
run() { echo; echo "===== $* ====="; "$@" || echo "!!!!! FAILED: $*"; }

# stem | model | provider | reasoning | per-run budget (USD, ~2x the measured Tier B cost of one 700-utt run)
ARMS=(
  "llama31_8b_groq|meta-llama/llama-3.1-8b-instruct|Groq|none|0.05"
  "qwen3_14b_nothink|qwen/qwen3-14b|DeepInfra|off|0.10"
  "llama33_70b|meta-llama/llama-3.3-70b-instruct|DeepInfra|none|0.10"
  "qwen3_14b_think|qwen/qwen3-14b|DeepInfra|on|0.25"
)
# sample-major order: after k loops every arm has k samples, so N=3 results exist even if credit runs out
for k in $(seq 1 "$N"); do
  for arm in "${ARMS[@]}"; do
    IFS='|' read -r stem model prov reas bud <<< "$arm"
    # optional: ONLY="qwen3_14b_think llama33_70b" restricts to those backbones (run backbones in parallel)
    if [ -n "${ONLY:-}" ] && [[ " $ONLY " != *" $stem "* ]]; then continue; fi
    for m in $MODES; do
      run $P scripts/run_pipeline.py --mode "$m" --model "$model" --provider "$prov" --reasoning "$reas" \
          --temperature $T --name "sc/${stem}_${m}_s${k}" --budget "$bud"
    done
  done
done
echo "SELF-CONSISTENCY DONE"
