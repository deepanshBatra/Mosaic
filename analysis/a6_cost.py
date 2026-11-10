"""
A6 -- Inference cost per utterance.

Exact: API calls per utterance. Estimated: input / output tokens per utterance, as
characters / 4, rebuilt from the prompt files / notebook templates plus the logged
fields each agent actually receives (see build_user_prompt in the council notebook).
Thinking models' hidden reasoning tokens are not logged, so their output numbers are a
LOWER bound. Also records the generation settings each condition was run with.

Outputs: results/a6_cost.{md,csv}
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import COND, LOGS, ROOT, load_subsample, md_table, write_md, RESULTS  # noqa: E402

PROMPTS = ROOT / "src" / "council_prompts_unsupervised"
NB = ROOT / "notebooks" / "unsupervised"
CHARS_PER_TOKEN = 4.0

AGENT_FILES = {"character_profiler": "character_profiler.txt", "relational_graph_manager": "relational_graph_manager.txt",
               "social_dynamics_expert": "social_dynamics_expert.txt", "context_manager": "context_manager.txt",
               "emotional_shift_detector": "emotional_shift_detector.txt", "empathy_reasoner": "empathy_reasoner.txt",
               "council_aggregator": "council_aggregator.txt"}
# which logged fields each agent's user prompt contains (mirrors build_user_prompt)
AGENT_INPUTS = {
    "character_profiler": ["Utterance", "conversation_history", "speaker_bio_card"],
    "relational_graph_manager": ["Utterance", "conversation_history", "speaker_bio_card"],
    "social_dynamics_expert": ["Utterance", "conversation_history", "character_profiler_output", "relational_graph_output"],
    "context_manager": ["Utterance", "conversation_history"],
    "emotional_shift_detector": ["Utterance", "conversation_history", "speaker_bio_card"],
    "empathy_reasoner": ["Utterance", "conversation_history"],
    "council_aggregator": ["Utterance", "conversation_history", "speaker_bio_card", "prior_council_result", "specialist_analysis_packet"],
}
AGENT_OUTPUTS = {"character_profiler": "character_profiler_output", "relational_graph_manager": "relational_graph_output",
                 "social_dynamics_expert": "social_dynamics_output", "context_manager": "context_manager_output",
                 "emotional_shift_detector": "emotional_shift_output", "empathy_reasoner": "empathy_reasoner_output"}

SINGLE = {"L-utt": "llama3.1_8b_baseline", "L-ctx": "llama3.1_8b_baseline_context",
          "L-bio": "llama3.1_8b_utterance_bio_cards", "L-ctx+bio": "llama3.1_8b_context_bio_cards",
          "Q-utt": "qwen3_8b_baseline", "Q-ctx": "qwen3_8b_baseline_context"}
COUNCIL = {"L-council": "llama3.1_8b_mosaic_council", "L-agg70B": "llama3.3_70b_aggregator_mosaic_council",
           "Q-council": "qwen3_8b_mosaic_council_subset"}


def template_chars(path: Path) -> int:
    ns: dict = {}
    exec(path.read_text(encoding="utf-8"), ns)
    return sum(len(v) for k, v in ns.items() if isinstance(v, str) and (k.endswith("_SYSTEM") or k.endswith("_USER")))


def notebook_source(stem: str) -> str:
    nb = json.loads((NB / f"{stem}.ipynb").read_text(encoding="utf-8"))
    return "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")


def settings(src: str) -> str:
    mt = sorted(set(re.findall(r"max_tokens\s*=\s*(\d+)", src)))
    t = sorted(set(re.findall(r"temperature\s*=\s*([\d.]+)", src)))
    return f"max_tokens={'/'.join(mt) or '?'}, temperature={'/'.join(t) or '?'}"


def clen(df: pd.DataFrame, col: str) -> np.ndarray:
    return df[col].fillna("").astype(str).str.len().values if col in df.columns else np.zeros(len(df))


def main():
    rids = load_subsample()["rid"]
    rows = []
    for cid, stem in SINGLE.items():
        df = pd.read_csv(LOGS / COND[cid].log, low_memory=False)
        df = df[df["record_id"].astype(str).isin(set(rids))]
        src = notebook_source(stem)
        tmpl = sum(len(s) for s in re.findall(r'"""(.*?)"""', src, re.S))
        inp = tmpl + clen(df, "Utterance") + clen(df, "conversation_history") + clen(df, "speaker_bio_card")
        out = clen(df, "raw_response")
        rows.append({"cid": cid, "model": COND[cid].model, "calls_per_utt": 1,
                     "input_tokens_per_utt": inp.mean() / CHARS_PER_TOKEN, "output_tokens_per_utt": out.mean() / CHARS_PER_TOKEN,
                     "settings": settings(src)})
    tmpl = {a: template_chars(PROMPTS / f) for a, f in AGENT_FILES.items()}
    for cid, stem in COUNCIL.items():
        df = pd.read_csv(LOGS / COND[cid].log, low_memory=False)
        df = df[df["record_id"].astype(str).isin(set(rids))]
        inp = sum(tmpl[a] + sum(clen(df, f) for f in fields) for a, fields in AGENT_INPUTS.items())
        out = sum(clen(df, c) for c in AGENT_OUTPUTS.values()) + clen(df, "raw_aggregator_response") \
            if "raw_aggregator_response" in df.columns else sum(clen(df, c) for c in AGENT_OUTPUTS.values()) + clen(df, "reasoning")
        rows.append({"cid": cid, "model": COND[cid].model, "calls_per_utt": len(AGENT_INPUTS),
                     "input_tokens_per_utt": np.mean(inp) / CHARS_PER_TOKEN, "output_tokens_per_utt": np.mean(out) / CHARS_PER_TOKEN,
                     "settings": settings(notebook_source(stem))})
    # run_ablation_sprint.py takes max_tokens from argparse (default 2048, used for every logged run)
    rows.append({"cid": "*-norule / *-loo-*", "model": "aggregator only", "calls_per_utt": 1,
                 "input_tokens_per_utt": np.nan, "output_tokens_per_utt": np.nan,
                 "settings": "max_tokens=2048, temperature=0"})
    R = pd.DataFrame(rows)
    base = R.set_index("cid")
    for c in ("L-council", "L-agg70B"):
        R.loc[R["cid"] == c, "input_x_vs_L-ctx+bio"] = base.loc[c, "input_tokens_per_utt"] / base.loc["L-ctx+bio", "input_tokens_per_utt"]
    R.loc[R["cid"] == "Q-council", "input_x_vs_L-ctx+bio"] = np.nan
    R.loc[R["cid"] == "Q-council", "input_x_vs_Q-ctx"] = base.loc["Q-council", "input_tokens_per_utt"] / base.loc["Q-ctx", "input_tokens_per_utt"]
    R.to_csv(RESULTS / "a6_cost.csv", index=False)
    write_md("a6_cost", [
        "# A6 -- Inference cost per utterance (700-utterance subsample)\n",
        f"Tokens estimated as characters / {CHARS_PER_TOKEN:g} from prompt templates + logged inputs/outputs. "
        "Qwen3-VL-8B-Thinking reasoning tokens are not logged: its output figures are lower bounds. "
        "`settings` = generation settings found in the notebook / script that produced the log.\n",
        md_table(R, floatfmt=".1f"),
        "\nNote the settings differ across conditions (single prompts max_tokens=200, councils 1200, aggregator-only "
        "re-runs 2048) -- report this in the paper; a thinking model capped at 200 tokens may truncate its reasoning.",
    ])
    print(md_table(R, floatfmt=".1f"))


if __name__ == "__main__":
    main()
