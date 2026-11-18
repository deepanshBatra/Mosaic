#!/usr/bin/env bash
# Third model family: Gemma-3-27B-it on DeepInfra (fp8, pinned; same host as Qwen3-14B and Llama-3.3-70B).
# Single prompts utt + ctx (Tier B protocol) and few-shot fs_rand + fs_retr (Tier E protocol), temperature 0.
set -u
cd "$(dirname "$0")/../.."
P=".venv/Scripts/python.exe"; export PYTHONIOENCODING=utf-8
M=google/gemma-3-27b-it; PR=DeepInfra
run() { echo; echo "===== $* ====="; "$@" || echo "!!!!! FAILED: $*"; }
for m in utt ctx; do run $P scripts/run_pipeline.py --mode $m --model $M --provider $PR --name gemma3_27b_$m --budget 0.08 --concurrency 6; done
for m in fs_rand fs_retr; do run $P scripts/run_pipeline.py --mode $m --model $M --provider $PR --name fs/gemma3_27b_$m --budget 0.08 --concurrency 6; done
echo "GEMMA DONE"
