"""
generate_ablation_notebooks.py
Generates Jupyter notebooks for all MOSAIC ablation sprint experiments under notebooks/unsupervised/.
Follows the architecture of notebooks/unsupervised/qwen3_8b_mosaic_council_subset.ipynb:
- Automatically picks up from the last spot via processed_ids in logs/
- Stores results in logs/
- Evaluates classification report at the end
"""

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks" / "unsupervised"
NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)

# List of all council ablation notebook specifications
COUNCIL_NOTEBOOKS = [
    {
        "filename": "llama3.1_8b_mosaic_council_ablation_norule.ipynb",
        "title": "A1: LLaMA 3.1 8B MOSAIC Council — Rule Ablation (No Neutral-Default / No Evidence-Auditing)",
        "run_id": "A1",
        "output_stem": "llama3.1_8b_mosaic_council_ablation_norule",
        "model_name": "meta-llama/llama-3.1-8b-instruct",
        "cache_file": "llama3.1_8b_mosaic_council.csv",
        "prompt_file": "council_aggregator_norule.txt",
        "drop_agent": None,
        "baseline_file": "llama3.1_8b_mosaic_council.csv",
        "baseline_wf1": "0.5063",
    },
    {
        "filename": "qwen3_8b_mosaic_council_ablation_norule.ipynb",
        "title": "A2: Qwen3 8B Thinking MOSAIC Council — Rule Ablation (No Neutral-Default / No Evidence-Auditing)",
        "run_id": "A2",
        "output_stem": "qwen3_8b_mosaic_council_ablation_norule",
        "model_name": "qwen/qwen3-vl-8b-thinking",
        "cache_file": "qwen3_8b_mosaic_council_subset.csv",
        "prompt_file": "council_aggregator_norule.txt",
        "drop_agent": None,
        "baseline_file": "qwen3_8b_mosaic_council_subset.csv",
        "baseline_wf1": "0.5446",
    },
    {
        "filename": "llama3.1_8b_mosaic_council_loo_contextmgr.ipynb",
        "title": "B1: LLaMA 3.1 8B MOSAIC Council — Leave-One-Out: Drop context_manager",
        "run_id": "B1",
        "output_stem": "llama3.1_8b_mosaic_council_loo_contextmgr",
        "model_name": "meta-llama/llama-3.1-8b-instruct",
        "cache_file": "llama3.1_8b_mosaic_council.csv",
        "prompt_file": "council_aggregator.txt",
        "drop_agent": "context_manager",
        "baseline_file": "llama3.1_8b_mosaic_council.csv",
        "baseline_wf1": "0.5063",
    },
    {
        "filename": "qwen3_8b_mosaic_council_loo_contextmgr.ipynb",
        "title": "B2: Qwen3 8B Thinking MOSAIC Council — Leave-One-Out: Drop context_manager",
        "run_id": "B2",
        "output_stem": "qwen3_8b_mosaic_council_loo_contextmgr",
        "model_name": "qwen/qwen3-vl-8b-thinking",
        "cache_file": "qwen3_8b_mosaic_council_subset.csv",
        "prompt_file": "council_aggregator.txt",
        "drop_agent": "context_manager",
        "baseline_file": "qwen3_8b_mosaic_council_subset.csv",
        "baseline_wf1": "0.5446",
    },
    {
        "filename": "qwen3_8b_mosaic_council_loo_empathy.ipynb",
        "title": "C1: Qwen3 8B Thinking MOSAIC Council — Leave-One-Out: Drop empathy_reasoner",
        "run_id": "C1",
        "output_stem": "qwen3_8b_mosaic_council_loo_empathy",
        "model_name": "qwen/qwen3-vl-8b-thinking",
        "cache_file": "qwen3_8b_mosaic_council_subset.csv",
        "prompt_file": "council_aggregator.txt",
        "drop_agent": "empathy_reasoner",
        "baseline_file": "qwen3_8b_mosaic_council_subset.csv",
        "baseline_wf1": "0.5446",
    },
    {
        "filename": "qwen3_8b_mosaic_council_loo_socialdyn.ipynb",
        "title": "C2: Qwen3 8B Thinking MOSAIC Council — Leave-One-Out: Drop social_dynamics_expert",
        "run_id": "C2",
        "output_stem": "qwen3_8b_mosaic_council_loo_socialdyn",
        "model_name": "qwen/qwen3-vl-8b-thinking",
        "cache_file": "qwen3_8b_mosaic_council_subset.csv",
        "prompt_file": "council_aggregator.txt",
        "drop_agent": "social_dynamics_expert",
        "baseline_file": "qwen3_8b_mosaic_council_subset.csv",
        "baseline_wf1": "0.5446",
    },
    {
        "filename": "qwen3_8b_mosaic_council_loo_shiftdetect.ipynb",
        "title": "C3: Qwen3 8B Thinking MOSAIC Council — Leave-One-Out: Drop emotional_shift_detector",
        "run_id": "C3",
        "output_stem": "qwen3_8b_mosaic_council_loo_shiftdetect",
        "model_name": "qwen/qwen3-vl-8b-thinking",
        "cache_file": "qwen3_8b_mosaic_council_subset.csv",
        "prompt_file": "council_aggregator.txt",
        "drop_agent": "emotional_shift_detector",
        "baseline_file": "qwen3_8b_mosaic_council_subset.csv",
        "baseline_wf1": "0.5446",
    },
    {
        "filename": "llama3.1_8b_mosaic_council_loo_empathy.ipynb",
        "title": "C4: LLaMA 3.1 8B MOSAIC Council — Leave-One-Out: Drop empathy_reasoner",
        "run_id": "C4",
        "output_stem": "llama3.1_8b_mosaic_council_loo_empathy",
        "model_name": "meta-llama/llama-3.1-8b-instruct",
        "cache_file": "llama3.1_8b_mosaic_council.csv",
        "prompt_file": "council_aggregator.txt",
        "drop_agent": "empathy_reasoner",
        "baseline_file": "llama3.1_8b_mosaic_council.csv",
        "baseline_wf1": "0.5063",
    },
    {
        "filename": "llama3.1_8b_mosaic_council_loo_socialdyn.ipynb",
        "title": "C5: LLaMA 3.1 8B MOSAIC Council — Leave-One-Out: Drop social_dynamics_expert",
        "run_id": "C5",
        "output_stem": "llama3.1_8b_mosaic_council_loo_socialdyn",
        "model_name": "meta-llama/llama-3.1-8b-instruct",
        "cache_file": "llama3.1_8b_mosaic_council.csv",
        "prompt_file": "council_aggregator.txt",
        "drop_agent": "social_dynamics_expert",
        "baseline_file": "llama3.1_8b_mosaic_council.csv",
        "baseline_wf1": "0.5063",
    },
    {
        "filename": "llama3.1_8b_mosaic_council_loo_shiftdetect.ipynb",
        "title": "C6: LLaMA 3.1 8B MOSAIC Council — Leave-One-Out: Drop emotional_shift_detector",
        "run_id": "C6",
        "output_stem": "llama3.1_8b_mosaic_council_loo_shiftdetect",
        "model_name": "meta-llama/llama-3.1-8b-instruct",
        "cache_file": "llama3.1_8b_mosaic_council.csv",
        "prompt_file": "council_aggregator.txt",
        "drop_agent": "emotional_shift_detector",
        "baseline_file": "llama3.1_8b_mosaic_council.csv",
        "baseline_wf1": "0.5063",
    },
]

SINGLE_PROMPT_NOTEBOOKS = [
    {
        "filename": "deepseek_r1_distill_llama8b_baseline.ipynb",
        "title": "D1: DeepSeek-R1-Distill-LLaMA-8B Baseline (Utterance Only, No Council)",
        "run_id": "D1",
        "output_stem": "deepseek_r1_distill_llama8b_baseline",
        "model_name": "deepseek/deepseek-r1-distill-llama-8b",
        "use_context": False,
        "baseline_file": "llama3.1_8b_baseline.csv",
        "baseline_wf1": "0.5534",
    },
    {
        "filename": "deepseek_r1_distill_llama8b_context.ipynb",
        "title": "D2: DeepSeek-R1-Distill-LLaMA-8B Baseline (Utterance + 3-Turn Context, No Council)",
        "run_id": "D2",
        "output_stem": "deepseek_r1_distill_llama8b_context",
        "model_name": "deepseek/deepseek-r1-distill-llama-8b",
        "use_context": True,
        "baseline_file": "llama3.1_8b_baseline_context.csv",
        "baseline_wf1": "0.4529",
    },
]


def make_code_cell(source_str: str):
    lines = [l + "\n" for l in source_str.strip().split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def make_markdown_cell(source_str: str):
    lines = [l + "\n" for l in source_str.strip().split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": lines,
    }


def build_council_notebook(spec: dict):
    cells = []
    drop_str = f"'{spec['drop_agent']}'" if spec["drop_agent"] else "None"

    # Cell 0: Markdown
    md_text = f"""# {spec['title']}

**Experiment Run ID:** `{spec['run_id']}`  
**Population:** `meld_test_subsample_700.csv` (700 utterances, 88 dialogues)  
**Aggregator Model:** `{spec['model_name']}`  
**Specialist Source Cache:** `logs/{spec['cache_file']}`  
**Aggregator Prompt:** `src/council_prompts_unsupervised/{spec['prompt_file']}`  
**Dropped Specialist:** `{spec['drop_agent'] if spec['drop_agent'] else 'None (Full Packet)'}`  
**Output CSV:** `logs/{spec['output_stem']}.csv`  
**Compare Against:** `logs/{spec['baseline_file']}` (Baseline WF1: `{spec['baseline_wf1']}`)

*Automatic Checkpointing:* Results are saved per-utterance to `logs/{spec['output_stem']}.csv`. If interrupted, re-running this notebook automatically picks up from the last unprocessed utterance.
"""
    cells.append(make_markdown_cell(md_text))

    # Cell 1: Setup, Paths, API Client
    cell1 = f'''import hashlib
import json
import os
import re
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from dotenv import load_dotenv
from openrouter import OpenRouter
from sklearn.metrics import classification_report, accuracy_score, f1_score

PROJECT_ROOT = Path(r"C:/Users/deepa/Mosaic")
DATA_PATH = PROJECT_ROOT / "data" / "meld_test_subsample_700.csv"
CACHE_PATH = PROJECT_ROOT / "logs" / "{spec['cache_file']}"
LOG_DIR = PROJECT_ROOT / "logs"
PROMPTS_DIR = PROJECT_ROOT / "src" / "council_prompts_unsupervised"
PROMPT_FILE = PROMPTS_DIR / "{spec['prompt_file']}"
OUTPUT_STEM = "{spec['output_stem']}"
OUTPUT_CSV = LOG_DIR / f"{{OUTPUT_STEM}}.csv"
MODEL_NAME = "{spec['model_name']}"
DROP_AGENT = {drop_str}
DEFAULT_LABELS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]

load_dotenv(PROJECT_ROOT / ".env")


def resolve_api_key() -> str:
    key = (
        os.environ.get("COUNCIL_AGGREGATOR")
        or os.environ.get("QWEN_8B_BASELINE")
        or os.environ.get("LLAMA_8B_BASELINE")
        or os.environ.get("OPENROUTER_API_KEY")
    )
    if not key:
        raise ValueError("No OpenRouter API key found in .env")
    return key


def get_client() -> OpenRouter:
    return OpenRouter(api_key=resolve_api_key())


client = get_client()
print(f"Initialized OpenRouter client for model: {{MODEL_NAME}}")
'''
    cells.append(make_code_cell(cell1))

    # Cell 2: Prompt loading and Specialist Packet Preparation
    cell2 = '''def load_aggregator_prompt(prompt_path: Path):
    namespace = {}
    with open(prompt_path, "r", encoding="utf-8") as f:
        exec(f.read(), namespace)
    system_prompt = namespace["COUNCIL_AGGREGATOR_SYSTEM"]
    user_prompt = namespace["COUNCIL_AGGREGATOR_USER"]
    prompt_hash = hashlib.sha256((system_prompt + "\\n" + user_prompt).encode("utf-8")).hexdigest()[:12]
    return system_prompt, user_prompt, prompt_hash


system_prompt, user_template, prompt_hash = load_aggregator_prompt(PROMPT_FILE)
print(f"Loaded aggregator prompt from {PROMPT_FILE.name} (Hash: {prompt_hash})")


def format_specialist_packet(packet_raw: str, drop_agent: str = None) -> str:
    if not drop_agent:
        return packet_raw
    try:
        packet_obj = json.loads(packet_raw)
        if drop_agent in packet_obj:
            del packet_obj[drop_agent]
        return json.dumps(packet_obj, indent=2, ensure_ascii=False)
    except Exception:
        return packet_raw
'''
    cells.append(make_code_cell(cell2))

    # Cell 3: Parsing, Output Construction, and Checkpoint Helpers
    cell3 = '''def extract_json_payload(raw_text: str) -> dict:
    text = raw_text.strip()
    try:
        payload = json.loads(text)
        return payload if isinstance(payload, dict) else {}
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = text[start : end + 1]
        try:
            payload = json.loads(candidate)
            return payload if isinstance(payload, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def coerce_agent_output(raw_text: str) -> dict:
    payload = extract_json_payload(raw_text)
    if not isinstance(payload, dict):
        payload = {}
    payload.setdefault("agent", "council_aggregator")
    payload.setdefault("confidence", 0.0)
    payload.setdefault("predicted_emotion", "neutral")
    payload.setdefault("council_reasoning", "")
    return payload


def get_agent_label(output: dict) -> str:
    label = str(output.get("predicted_emotion") or output.get("meld_label") or "neutral").strip().lower()
    return label if label in DEFAULT_LABELS else "neutral"


def get_agent_confidence(output: dict) -> float:
    try:
        return float(output.get("confidence", 0.0))
    except (TypeError, ValueError):
        return 0.0


def load_processed_ids(csv_path: Path) -> set[str]:
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return set()
    df = pd.read_csv(csv_path)
    if "Dialogue_ID" in df.columns and "Utterance_ID" in df.columns:
        return set(df["Dialogue_ID"].astype(str).str.strip() + "_" + df["Utterance_ID"].astype(str).str.strip())
    return set()


def append_result(csv_path: Path, result_row: dict) -> None:
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    res_df = pd.DataFrame([result_row])
    res_df.to_csv(csv_path, mode="a", header=write_header, index=False)
'''
    cells.append(make_code_cell(cell3))

    # Cell 4: API Invocation with Retry
    cell4 = f'''def call_aggregator(user_prompt: str, max_retries: int = 5) -> tuple[dict, str]:
    for attempt in range(max_retries):
        try:
            resp = client.chat.send(
                model=MODEL_NAME,
                messages=[
                    {{"role": "system", "content": system_prompt}},
                    {{"role": "user", "content": user_prompt}},
                ],
                temperature=0,
                max_tokens=2048,
            )
            raw_text = resp.choices[0].message.content or ""
            payload = coerce_agent_output(raw_text)
            return payload, raw_text.strip()
        except Exception as err:
            wait_time = min(2 ** attempt * 2 + 1, 30)
            print(f"  [Attempt {{attempt+1}}/{{max_retries}}] Error: {{err}}. Retrying in {{wait_time}}s...")
            time.sleep(wait_time)
    print(f"  [FAILED after {{max_retries}} attempts]")
    return {{"predicted_emotion": "neutral", "confidence": 0.0, "council_reasoning": "Fallback on error"}}, ""
'''
    cells.append(make_code_cell(cell4))

    # Cell 5: Main Experiment Runner (Auto-pick up from last spot)
    cell5 = f'''def run_experiment(concurrency: int = 8) -> pd.DataFrame:
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load Subsample and Cached Specialist Data
    sub_df = pd.read_csv(DATA_PATH)
    cache_df = pd.read_csv(CACHE_PATH)

    sub_df["match_key"] = sub_df["Dialogue_ID"].astype(str).str.strip() + "_" + sub_df["Utterance_ID"].astype(str).str.strip()
    cache_df["match_key"] = cache_df["Dialogue_ID"].astype(str).str.strip() + "_" + cache_df["Utterance_ID"].astype(str).str.strip()
    cache_subset = cache_df.drop_duplicates(subset=["match_key"])

    merged = sub_df.merge(cache_subset, on="match_key", how="inner", suffixes=("", "_cache"))
    total_utterances = len(merged)
    print(f"Loaded {{total_utterances}} target utterances from {{DATA_PATH.name}} matched with {{CACHE_PATH.name}}")

    # 2. Check for existing progress (automatic pickup)
    processed_keys = load_processed_ids(OUTPUT_CSV)
    print(f"Existing checkpoint rows: {{len(processed_keys)}}/{{total_utterances}}")
    print(f"Results output path: {{OUTPUT_CSV}}")

    items_to_process = [
        (idx, row) for idx, row in merged.iterrows()
        if (str(row["Dialogue_ID"]).strip() + "_" + str(row["Utterance_ID"]).strip()) not in processed_keys
    ]

    if not items_to_process:
        print("All utterances are already processed. Proceeding directly to evaluation.")
    else:
        print(f"Processing remaining {{len(items_to_process)}} utterances (concurrency={{concurrency}})...")

        import threading
        file_lock = threading.Lock()
        completed_count = len(processed_keys)

        def process_item(item):
            nonlocal completed_count
            idx, row = item
            key = str(row["Dialogue_ID"]).strip() + "_" + str(row["Utterance_ID"]).strip()

            specialist_packet_str = format_specialist_packet(row["specialist_analysis_packet"], DROP_AGENT)

            user_prompt = user_template.format(
                speaker=row.get("Speaker", ""),
                utterance=row.get("Utterance", ""),
                context=row.get("conversation_history", ""),
                bio_card=row.get("speaker_bio_card", ""),
                prior_council_result=row.get("prior_council_result", "No prior council result available."),
                specialist_analysis_packet=specialist_packet_str,
            )

            payload, raw_response = call_aggregator(user_prompt)

            pred_emotion = get_agent_label(payload)
            confidence = get_agent_confidence(payload)
            reasoning = str(payload.get("council_reasoning") or payload.get("reasoning") or "").strip()
            gold_emotion = str(row.get("Emotion", row.get("gold_emotion", ""))).strip().lower()
            rec_id = str(row.get("Recognition_ID", row.get("record_id", f"{{row['Dialogue_ID']}}_{{row['Utterance_ID']}}")))

            result_row = {{
                "record_id": rec_id,
                "Dialogue_ID": row["Dialogue_ID"],
                "Utterance_ID": row["Utterance_ID"],
                "Season": row.get("Season", ""),
                "Episode": row.get("Episode", ""),
                "Speaker": row.get("Speaker", ""),
                "Utterance": row.get("Utterance", ""),
                "gold_label": gold_emotion,
                "gold_emotion": gold_emotion,
                "predicted_label": pred_emotion,
                "predicted_emotion": pred_emotion,
                "confidence": confidence,
                "reasoning": reasoning,
                "agent_agreement": payload.get("agent_agreement", ""),
                "dominant_agent": payload.get("dominant_agent", ""),
                "bio_card_changed_decision": payload.get("bio_card_changed_decision", False),
                "prior_context_changed_decision": payload.get("prior_context_changed_decision", False),
                "is_correct": int(pred_emotion == gold_emotion),
                "raw_aggregator_response": raw_response,
                "dropped_agent": DROP_AGENT or "none",
                "prompt_hash": prompt_hash,
                "model_name": MODEL_NAME,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            }}

            with file_lock:
                append_result(OUTPUT_CSV, result_row)
                completed_count += 1
                if completed_count % 25 == 0 or completed_count == total_utterances:
                    print(f"Progress: {{completed_count}}/{{total_utterances}} completed (latest: {{key}} -> {{pred_emotion}})")

            return result_row

        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = [executor.submit(process_item, it) for it in items_to_process]
            for fut in as_completed(futures):
                try:
                    fut.result()
                except Exception as exc:
                    print(f"Worker generated error: {{exc}}")

        # Reorder to match canonical subsample 700 exactly
        final_df = pd.read_csv(OUTPUT_CSV)
        final_df["match_key"] = final_df["Dialogue_ID"].astype(str).str.strip() + "_" + final_df["Utterance_ID"].astype(str).str.strip()
        final_df = final_df.drop_duplicates(subset=["match_key"])
        ordered_df = sub_df[["match_key"]].merge(final_df, on="match_key", how="inner").drop(columns=["match_key"])
        ordered_df.to_csv(OUTPUT_CSV, index=False)
        print(f"All {{len(ordered_df)}} rows ordered and saved to {{OUTPUT_CSV}}.")

    return pd.read_csv(OUTPUT_CSV)


results_df = run_experiment(concurrency=8)
'''
    cells.append(make_code_cell(cell5))

    # Cell 6: Evaluation
    cell6 = f'''# Evaluation and Comparison
results_df = pd.read_csv(OUTPUT_CSV)

y_true = results_df["gold_emotion"].astype(str).str.strip().str.lower()
y_pred_raw = results_df["predicted_emotion"].astype(str).str.strip().str.lower()
y_pred = y_pred_raw.where(y_pred_raw.isin(DEFAULT_LABELS), "unknown")

acc = accuracy_score(y_true, y_pred)
wf1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
mf1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

print("=" * 72)
print(f"EXPERIMENT RESULTS: {{OUTPUT_STEM}}")
print("=" * 72)
print(f"Total Rows: {{len(results_df)}}/700")
print(f"Accuracy:    {{acc:.4f}}")
print(f"Weighted F1: {{wf1:.4f}} (Baseline {{'{spec['baseline_file']}'}}: {spec['baseline_wf1']})")
print(f"Macro F1:    {{mf1:.4f}}")
print()
print("Classification Report:")
print(classification_report(y_true, y_pred, labels=DEFAULT_LABELS, target_names=DEFAULT_LABELS, digits=4, zero_division=0))
'''
    cells.append(make_code_cell(cell6))

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3 (.venv)", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    return nb


def build_single_prompt_notebook(spec: dict):
    cells = []
    ctx_mode = "Utterance + Context" if spec["use_context"] else "Utterance Only"

    md_text = f"""# {spec['title']}

**Experiment Run ID:** `{spec['run_id']}`  
**Population:** `meld_test_subsample_700.csv` (700 utterances, 88 dialogues)  
**Model:** `{spec['model_name']}`  
**Mode:** `{ctx_mode}` (No Council Decomposition)  
**Output CSV:** `logs/{spec['output_stem']}.csv`  
**Compare Against:** `logs/{spec['baseline_file']}` (Baseline WF1: `{spec['baseline_wf1']}`)

*Automatic Checkpointing:* Results are saved per-utterance to `logs/{spec['output_stem']}.csv`. If interrupted, re-running this notebook automatically picks up from the last unprocessed utterance.
"""
    cells.append(make_markdown_cell(md_text))

    cell1 = f'''import hashlib
import json
import os
import re
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from dotenv import load_dotenv
from openrouter import OpenRouter
from sklearn.metrics import classification_report, accuracy_score, f1_score

PROJECT_ROOT = Path(r"C:/Users/deepa/Mosaic")
DATA_PATH = PROJECT_ROOT / "data" / "meld_test_subsample_700.csv"
FULL_TEST_PATH = PROJECT_ROOT / "data" / "test_sent_emo.csv"
LOG_DIR = PROJECT_ROOT / "logs"
OUTPUT_STEM = "{spec['output_stem']}"
OUTPUT_CSV = LOG_DIR / f"{{OUTPUT_STEM}}.csv"
MODEL_NAME = "{spec['model_name']}"
USE_CONTEXT = {spec['use_context']}
DEFAULT_LABELS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]

load_dotenv(PROJECT_ROOT / ".env")


def resolve_api_key() -> str:
    key = (
        os.environ.get("DEEPSEEK_API_KEY")
        or os.environ.get("COUNCIL_AGGREGATOR")
        or os.environ.get("QWEN_8B_BASELINE")
        or os.environ.get("OPENROUTER_API_KEY")
    )
    if not key:
        raise ValueError("No API key found in .env")
    return key


client = OpenRouter(api_key=resolve_api_key())
print(f"Initialized client for single-prompt baseline: {{MODEL_NAME}} (use_context={{USE_CONTEXT}})")
'''
    cells.append(make_code_cell(cell1))

    cell2 = '''SYSTEM_PROMPT = """You are an expert emotion classifier.
Classify the emotion of the target utterance into exactly one of: anger, disgust, fear, joy, neutral, sadness, surprise.
Return JSON only:
{
  "predicted_emotion": "<anger|disgust|fear|joy|neutral|sadness|surprise>",
  "confidence": 0.0,
  "reasoning": "<one sentence>"
}"""

USER_UTT_ONLY = """SPEAKER: {speaker}
TARGET UTTERANCE: "{utterance}"

Classify the emotion of the speaker."""

USER_CONTEXT = """CONVERSATION EXCERPT:
{context}

SPEAKER: {speaker}
TARGET UTTERANCE: "{utterance}"

Classify the emotion of the speaker in the target utterance given the conversational context."""
'''
    cells.append(make_code_cell(cell2))

    cell3 = '''def extract_json_payload(raw_text: str) -> dict:
    text = raw_text.strip()
    try:
        payload = json.loads(text)
        return payload if isinstance(payload, dict) else {}
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = text[start : end + 1]
        try:
            payload = json.loads(candidate)
            return payload if isinstance(payload, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def coerce_output(raw_text: str) -> dict:
    payload = extract_json_payload(raw_text)
    if not isinstance(payload, dict):
        payload = {}
    payload.setdefault("predicted_emotion", "neutral")
    payload.setdefault("confidence", 0.0)
    payload.setdefault("reasoning", "")
    return payload


def get_label(output: dict) -> str:
    label = str(output.get("predicted_emotion") or output.get("emotion") or "neutral").strip().lower()
    return label if label in DEFAULT_LABELS else "neutral"


def load_processed_ids(csv_path: Path) -> set[str]:
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return set()
    df = pd.read_csv(csv_path)
    if "Dialogue_ID" in df.columns and "Utterance_ID" in df.columns:
        return set(df["Dialogue_ID"].astype(str).str.strip() + "_" + df["Utterance_ID"].astype(str).str.strip())
    return set()


def append_result(csv_path: Path, result_row: dict) -> None:
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    res_df = pd.DataFrame([result_row])
    res_df.to_csv(csv_path, mode="a", header=write_header, index=False)
'''
    cells.append(make_code_cell(cell3))

    cell4 = f'''def run_experiment(concurrency: int = 8) -> pd.DataFrame:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    sub_df = pd.read_csv(DATA_PATH)
    full_df = pd.read_csv(FULL_TEST_PATH)

    processed_keys = load_processed_ids(OUTPUT_CSV)
    print(f"Existing checkpoint rows: {{len(processed_keys)}}/{{len(sub_df)}}")

    # Map dialogue turns to build 3-turn context if needed
    context_map = {{}}
    if USE_CONTEXT:
        for d_id, group in full_df.groupby("Dialogue_ID"):
            sorted_g = group.sort_values("Utterance_ID")
            history = []
            for _, r in sorted_g.iterrows():
                u_id = r["Utterance_ID"]
                context_str = "\\n".join(history[-3:]) if history else "No prior turns."
                context_map[(str(d_id), str(u_id))] = context_str
                history.append(f"{{r.get('Speaker', 'Speaker')}}: \\"{{r.get('Utterance', '')}}\\"")

    items_to_process = [
        (idx, row) for idx, row in sub_df.iterrows()
        if (str(row["Dialogue_ID"]).strip() + "_" + str(row["Utterance_ID"]).strip()) not in processed_keys
    ]

    if not items_to_process:
        print("All utterances already processed.")
    else:
        print(f"Processing {{len(items_to_process)}} utterances (concurrency={{concurrency}})...")

        import threading
        file_lock = threading.Lock()
        completed_count = len(processed_keys)

        def process_item(item):
            nonlocal completed_count
            idx, row = item
            d_id = str(row["Dialogue_ID"]).strip()
            u_id = str(row["Utterance_ID"]).strip()
            speaker = row.get("Speaker", "")
            utterance = row.get("Utterance", "")

            if USE_CONTEXT:
                ctx = context_map.get((d_id, u_id), "No prior turns.")
                user_msg = USER_CONTEXT.format(context=ctx, speaker=speaker, utterance=utterance)
            else:
                user_msg = USER_UTT_ONLY.format(speaker=speaker, utterance=utterance)

            # API call with retry
            raw_text = ""
            payload = {{"predicted_emotion": "neutral", "confidence": 0.0, "reasoning": ""}}
            for attempt in range(5):
                try:
                    resp = client.chat.send(
                        model=MODEL_NAME,
                        messages=[
                            {{"role": "system", "content": SYSTEM_PROMPT}},
                            {{"role": "user", "content": user_msg}},
                        ],
                        temperature=0,
                        max_tokens=1024,
                    )
                    raw_text = resp.choices[0].message.content or ""
                    payload = coerce_output(raw_text)
                    break
                except Exception as e:
                    time.sleep(min(2 ** attempt * 2 + 1, 30))

            pred_emotion = get_label(payload)
            confidence = float(payload.get("confidence", 0.0))
            reasoning = str(payload.get("reasoning", "")).strip()
            gold_emotion = str(row.get("Emotion", "")).strip().lower()
            rec_id = str(row.get("Recognition_ID", f"{{d_id}}_{{u_id}}"))

            result_row = {{
                "record_id": rec_id,
                "Dialogue_ID": d_id,
                "Utterance_ID": u_id,
                "Season": row.get("Season", ""),
                "Episode": row.get("Episode", ""),
                "Speaker": speaker,
                "Utterance": utterance,
                "gold_label": gold_emotion,
                "gold_emotion": gold_emotion,
                "predicted_label": pred_emotion,
                "predicted_emotion": pred_emotion,
                "confidence": confidence,
                "reasoning": reasoning,
                "is_correct": int(pred_emotion == gold_emotion),
                "raw_response": raw_text,
                "model_name": MODEL_NAME,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            }}

            with file_lock:
                append_result(OUTPUT_CSV, result_row)
                completed_count += 1
                if completed_count % 25 == 0 or completed_count == len(sub_df):
                    print(f"Progress: {{completed_count}}/{{len(sub_df)}} completed (latest: {{d_id}}_{{u_id}} -> {{pred_emotion}})")

            return result_row

        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = [executor.submit(process_item, it) for it in items_to_process]
            for fut in as_completed(futures):
                try:
                    fut.result()
                except Exception as exc:
                    print(f"Worker generated error: {{exc}}")

        # Reorder to match subsample exactly
        final_df = pd.read_csv(OUTPUT_CSV)
        sub_df["match_key"] = sub_df["Dialogue_ID"].astype(str).str.strip() + "_" + sub_df["Utterance_ID"].astype(str).str.strip()
        final_df["match_key"] = final_df["Dialogue_ID"].astype(str).str.strip() + "_" + final_df["Utterance_ID"].astype(str).str.strip()
        final_df = final_df.drop_duplicates(subset=["match_key"])
        ordered_df = sub_df[["match_key"]].merge(final_df, on="match_key", how="inner").drop(columns=["match_key"])
        ordered_df.to_csv(OUTPUT_CSV, index=False)
        print(f"All {{len(ordered_df)}} rows saved to {{OUTPUT_CSV}}.")

    return pd.read_csv(OUTPUT_CSV)


results_df = run_experiment(concurrency=8)
'''
    cells.append(make_code_cell(cell4))

    cell5 = f'''# Evaluation and Comparison
results_df = pd.read_csv(OUTPUT_CSV)

y_true = results_df["gold_emotion"].astype(str).str.strip().str.lower()
y_pred_raw = results_df["predicted_emotion"].astype(str).str.strip().str.lower()
y_pred = y_pred_raw.where(y_pred_raw.isin(DEFAULT_LABELS), "unknown")

acc = accuracy_score(y_true, y_pred)
wf1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
mf1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

print("=" * 72)
print(f"EXPERIMENT RESULTS: {{OUTPUT_STEM}}")
print("=" * 72)
print(f"Total Rows: {{len(results_df)}}/700")
print(f"Accuracy:    {{acc:.4f}}")
print(f"Weighted F1: {{wf1:.4f}} (Baseline {{'{spec['baseline_file']}'}}: {spec['baseline_wf1']})")
print(f"Macro F1:    {{mf1:.4f}}")
print()
print("Classification Report:")
print(classification_report(y_true, y_pred, labels=DEFAULT_LABELS, target_names=DEFAULT_LABELS, digits=4, zero_division=0))
'''
    cells.append(make_code_cell(cell5))

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3 (.venv)", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    return nb


def main():
    generated_files = []

    # Generate council ablation notebooks
    for spec in COUNCIL_NOTEBOOKS:
        target_path = NOTEBOOKS_DIR / spec["filename"]
        nb_json = build_council_notebook(spec)
        with open(target_path, "w", encoding="utf-8") as f:
            json.dump(nb_json, f, indent=1, ensure_ascii=False)
        generated_files.append(target_path)
        print(f"Generated: {target_path.name}")

    # Generate single prompt baseline notebooks
    for spec in SINGLE_PROMPT_NOTEBOOKS:
        target_path = NOTEBOOKS_DIR / spec["filename"]
        nb_json = build_single_prompt_notebook(spec)
        with open(target_path, "w", encoding="utf-8") as f:
            json.dump(nb_json, f, indent=1, ensure_ascii=False)
        generated_files.append(target_path)
        print(f"Generated: {target_path.name}")

    print(f"\nSuccessfully generated {len(generated_files)} Jupyter notebooks under {NOTEBOOKS_DIR}")


if __name__ == "__main__":
    main()
