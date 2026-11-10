"""
run_ablation_sprint.py - Unified Runner for MOSAIC Council Ablation Experiments
Supports:
  Day 1: Rule Ablation (A1, A2)
  Day 2: Leave-One-Out context_manager (B1, B2)
  Day 3: Leave-One-Out empathy, socialdyn, shiftdetect (C1-C6)
"""

import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openrouter import OpenRouter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
LOGS_DIR = PROJECT_ROOT / "logs"
PROMPTS_DIR = PROJECT_ROOT / "src" / "council_prompts_unsupervised"

DEFAULT_LABELS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]

load_dotenv(PROJECT_ROOT / ".env")

RUN_CONFIGS = {
    "A1": {
        "name": "A1_llama3.1_8b_mosaic_council_ablation_norule",
        "model": "meta-llama/llama-3.1-8b-instruct",
        "cache_csv": LOGS_DIR / "llama3.1_8b_mosaic_council.csv",
        "prompt_file": PROMPTS_DIR / "council_aggregator_norule.txt",
        "drop_agent": None,
        "output_csv": LOGS_DIR / "llama3.1_8b_mosaic_council_ablation_norule.csv",
        "description": "Day 1 Rule Ablation: LLaMA 3.1 8B, rule-stripped prompt, full L2 packet",
    },
    "A2": {
        "name": "A2_qwen3_8b_mosaic_council_ablation_norule",
        "model": "qwen/qwen3-vl-8b-thinking",
        "cache_csv": LOGS_DIR / "qwen3_8b_mosaic_council_subset.csv",
        "prompt_file": PROMPTS_DIR / "council_aggregator_norule.txt",
        "drop_agent": None,
        "output_csv": LOGS_DIR / "qwen3_8b_mosaic_council_ablation_norule.csv",
        "description": "Day 1 Rule Ablation: Qwen3 8B Thinking, rule-stripped prompt, full L2 packet",
    },
    "B1": {
        "name": "B1_llama3.1_8b_mosaic_council_loo_contextmgr",
        "model": "meta-llama/llama-3.1-8b-instruct",
        "cache_csv": LOGS_DIR / "llama3.1_8b_mosaic_council.csv",
        "prompt_file": PROMPTS_DIR / "council_aggregator.txt",
        "drop_agent": "context_manager",
        "output_csv": LOGS_DIR / "llama3.1_8b_mosaic_council_loo_contextmgr.csv",
        "description": "Day 2 LOO: LLaMA 3.1 8B, drop context_manager",
    },
    "B2": {
        "name": "B2_qwen3_8b_mosaic_council_loo_contextmgr",
        "model": "qwen/qwen3-vl-8b-thinking",
        "cache_csv": LOGS_DIR / "qwen3_8b_mosaic_council_subset.csv",
        "prompt_file": PROMPTS_DIR / "council_aggregator.txt",
        "drop_agent": "context_manager",
        "output_csv": LOGS_DIR / "qwen3_8b_mosaic_council_loo_contextmgr.csv",
        "description": "Day 2 LOO: Qwen3 8B Thinking, drop context_manager",
    },
    "C1": {
        "name": "C1_qwen3_8b_mosaic_council_loo_empathy",
        "model": "qwen/qwen3-vl-8b-thinking",
        "cache_csv": LOGS_DIR / "qwen3_8b_mosaic_council_subset.csv",
        "prompt_file": PROMPTS_DIR / "council_aggregator.txt",
        "drop_agent": "empathy_reasoner",
        "output_csv": LOGS_DIR / "qwen3_8b_mosaic_council_loo_empathy.csv",
        "description": "Day 3 LOO: Qwen3 8B Thinking, drop empathy_reasoner",
    },
    "C2": {
        "name": "C2_qwen3_8b_mosaic_council_loo_socialdyn",
        "model": "qwen/qwen3-vl-8b-thinking",
        "cache_csv": LOGS_DIR / "qwen3_8b_mosaic_council_subset.csv",
        "prompt_file": PROMPTS_DIR / "council_aggregator.txt",
        "drop_agent": "social_dynamics_expert",
        "output_csv": LOGS_DIR / "qwen3_8b_mosaic_council_loo_socialdyn.csv",
        "description": "Day 3 LOO: Qwen3 8B Thinking, drop social_dynamics_expert",
    },
    "C3": {
        "name": "C3_qwen3_8b_mosaic_council_loo_shiftdetect",
        "model": "qwen/qwen3-vl-8b-thinking",
        "cache_csv": LOGS_DIR / "qwen3_8b_mosaic_council_subset.csv",
        "prompt_file": PROMPTS_DIR / "council_aggregator.txt",
        "drop_agent": "emotional_shift_detector",
        "output_csv": LOGS_DIR / "qwen3_8b_mosaic_council_loo_shiftdetect.csv",
        "description": "Day 3 LOO: Qwen3 8B Thinking, drop emotional_shift_detector",
    },
    "C4": {
        "name": "C4_llama3.1_8b_mosaic_council_loo_empathy",
        "model": "meta-llama/llama-3.1-8b-instruct",
        "cache_csv": LOGS_DIR / "llama3.1_8b_mosaic_council.csv",
        "prompt_file": PROMPTS_DIR / "council_aggregator.txt",
        "drop_agent": "empathy_reasoner",
        "output_csv": LOGS_DIR / "llama3.1_8b_mosaic_council_loo_empathy.csv",
        "description": "Day 3 LOO: LLaMA 3.1 8B, drop empathy_reasoner",
    },
    "C5": {
        "name": "C5_llama3.1_8b_mosaic_council_loo_socialdyn",
        "model": "meta-llama/llama-3.1-8b-instruct",
        "cache_csv": LOGS_DIR / "llama3.1_8b_mosaic_council.csv",
        "prompt_file": PROMPTS_DIR / "council_aggregator.txt",
        "drop_agent": "social_dynamics_expert",
        "output_csv": LOGS_DIR / "llama3.1_8b_mosaic_council_loo_socialdyn.csv",
        "description": "Day 3 LOO: LLaMA 3.1 8B, drop social_dynamics_expert",
    },
    "C6": {
        "name": "C6_llama3.1_8b_mosaic_council_loo_shiftdetect",
        "model": "meta-llama/llama-3.1-8b-instruct",
        "cache_csv": LOGS_DIR / "llama3.1_8b_mosaic_council.csv",
        "prompt_file": PROMPTS_DIR / "council_aggregator.txt",
        "drop_agent": "emotional_shift_detector",
        "output_csv": LOGS_DIR / "llama3.1_8b_mosaic_council_loo_shiftdetect.csv",
        "description": "Day 3 LOO: LLaMA 3.1 8B, drop emotional_shift_detector",
    },
    # --- Controls (added after the sprint) -------------------------------------------
    # The A/B/C runs re-run ONLY the aggregator, via OpenRouter, on specialist outputs
    # cached from the original full-council run (LLaMA: Groq llama-3.1-8b-instant,
    # max_tokens=1200). R1/R2 re-run the aggregator with NOTHING dropped and the standard
    # prompt, so ablation deltas can be measured against a same-provider, same-settings
    # reference instead of the original run.
    "R1": {
        "name": "R1_llama3.1_8b_mosaic_council_reagg_control",
        "model": "meta-llama/llama-3.1-8b-instruct",
        "cache_csv": LOGS_DIR / "llama3.1_8b_mosaic_council.csv",
        "prompt_file": PROMPTS_DIR / "council_aggregator.txt",
        "drop_agent": None,
        "output_csv": LOGS_DIR / "llama3.1_8b_mosaic_council_reagg_control.csv",
        "description": "Control: LLaMA 3.1 8B (OpenRouter), full packet, standard prompt",
    },
    "R2": {
        "name": "R2_qwen3_8b_mosaic_council_reagg_control",
        "model": "qwen/qwen3-vl-8b-thinking",
        "cache_csv": LOGS_DIR / "qwen3_8b_mosaic_council_subset.csv",
        "prompt_file": PROMPTS_DIR / "council_aggregator.txt",
        "drop_agent": None,
        "output_csv": LOGS_DIR / "qwen3_8b_mosaic_council_reagg_control.csv",
        "description": "Control: Qwen3-VL 8B Thinking (OpenRouter), full packet, standard prompt",
    },
}


def load_prompts(prompt_file: Path):
    namespace = {}
    with open(prompt_file, "r", encoding="utf-8") as f:
        exec(f.read(), namespace)
    system_prompt = namespace["COUNCIL_AGGREGATOR_SYSTEM"]
    user_prompt = namespace["COUNCIL_AGGREGATOR_USER"]
    prompt_hash = hashlib.sha256((system_prompt + "\n" + user_prompt).encode("utf-8")).hexdigest()[:12]
    return system_prompt, user_prompt, prompt_hash


def extract_json_payload(raw_text: str) -> dict:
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


def get_parse_status(raw_text: str) -> str:
    """Classify how the final label was obtained, so silent defaults are visible in logs.

    ok            -> valid JSON with a valid label field
    invalid_label -> JSON parsed but label missing/invalid (get_agent_label maps it to neutral)
    no_json       -> no parseable JSON (label defaults to neutral)
    """
    payload = extract_json_payload(raw_text)
    if not payload:
        return "no_json"
    label = str(payload.get("predicted_emotion") or payload.get("meld_label") or "").strip().lower()
    return "ok" if label in DEFAULT_LABELS else "invalid_label"


class AggregatorCallFailed(Exception):
    pass


def call_aggregator_with_retry(client: OpenRouter, model: str, system_prompt: str, user_prompt: str, max_retries: int = 5, max_tokens: int = 2048) -> tuple[dict, str, str]:
    """Call the aggregator. Returns (payload, raw_text, finish_reason).

    Raises AggregatorCallFailed instead of silently returning "neutral". Older
    versions of this script wrote a neutral fallback row on failure, which inflated
    neutral predictions in some Qwen logs (see analysis/paper_tables.py, api_fail column).
    An empty completion (e.g. a thinking model exhausting max_tokens on its reasoning
    trace) is treated as a retryable failure too.
    """
    last_err = None
    for attempt in range(max_retries):
        try:
            resp = client.chat.send(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0,
                max_tokens=max_tokens,
            )
            choice = resp.choices[0]
            raw_text = (choice.message.content or "").strip()
            finish_reason = str(getattr(choice, "finish_reason", "") or "")
            if not raw_text:
                raise RuntimeError(f"empty completion (finish_reason={finish_reason or 'unknown'})")
            payload = coerce_agent_output(raw_text)
            return payload, raw_text, finish_reason
        except Exception as err:
            last_err = err
            wait_time = min(2 ** attempt * 2 + 1, 30)
            print(f"  [Attempt {attempt+1}/{max_retries}] Error: {err}. Retrying in {wait_time}s...")
            time.sleep(wait_time)
    raise AggregatorCallFailed(f"failed after {max_retries} attempts: {last_err}")


def load_dataset_and_cache(subsample_csv: Path, cache_csv: Path) -> pd.DataFrame:
    sub_df = pd.read_csv(subsample_csv)
    cache_df = pd.read_csv(cache_csv)

    # Key matching
    sub_df["match_key"] = sub_df["Dialogue_ID"].astype(str).str.strip() + "_" + sub_df["Utterance_ID"].astype(str).str.strip()
    cache_df["match_key"] = cache_df["Dialogue_ID"].astype(str).str.strip() + "_" + cache_df["Utterance_ID"].astype(str).str.strip()

    cache_subset = cache_df.drop_duplicates(subset=["match_key"])
    merged = sub_df.merge(cache_subset, on="match_key", how="inner", suffixes=("", "_cache"))

    if len(merged) != len(sub_df):
        print(f"[WARNING] Subsample length is {len(sub_df)}, but matched cache length is {len(merged)}")
    return merged


def execute_run(config_id: str, concurrency: int = 8, limit: int = None, force: bool = False, max_tokens: int = 2048, repair: bool = False):
    if config_id not in RUN_CONFIGS:
        raise ValueError(f"Unknown config_id: {config_id}. Choose from {list(RUN_CONFIGS.keys())}")

    cfg = dict(RUN_CONFIGS[config_id])
    if repair:
        # Non-destructive repair: copy the existing log minus its failed rows (empty
        # aggregator response = old silent neutral fallback) into <stem>_repaired.csv,
        # then fill in only those rows. The original log is never modified.
        src_csv = cfg["output_csv"]
        if not src_csv.exists():
            raise FileNotFoundError(f"--repair needs an existing log: {src_csv}")
        repaired_csv = src_csv.with_name(src_csv.stem + "_repaired.csv")
        if not repaired_csv.exists():
            src_df = pd.read_csv(src_csv)
            raw = src_df["raw_aggregator_response"].fillna("").astype(str).str.strip()
            keep = src_df[raw != ""]
            keep.to_csv(repaired_csv, index=False)
            print(f"[repair] {len(src_df) - len(keep)} failed rows in {src_csv.name} will be re-run into {repaired_csv.name}")
        cfg["output_csv"] = repaired_csv
    print("=" * 78)
    print(f"STARTING RUN [{config_id}]: {cfg['description']}")
    print(f"Model: {cfg['model']}")
    print(f"Prompt: {cfg['prompt_file'].name}")
    print(f"Drop agent: {cfg['drop_agent']}")
    print(f"Cache input: {cfg['cache_csv'].name}")
    print(f"Output CSV: {cfg['output_csv'].name}")
    print("=" * 78)

    system_prompt, user_template, prompt_hash = load_prompts(cfg["prompt_file"])
    print(f"Prompt hash: {prompt_hash}")

    api_key = os.getenv("COUNCIL_AGGREGATOR") or os.getenv("QWEN_8B_BASELINE") or os.getenv("LLAMA_8B_BASELINE") or os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("No OpenRouter API key found in environment (.env).")
    client = OpenRouter(api_key=api_key)

    subsample_csv = DATA_DIR / "meld_test_subsample_700.csv"
    data = load_dataset_and_cache(subsample_csv, cfg["cache_csv"])
    if limit is not None and limit > 0:
        data = data.head(limit)
    total_rows = len(data)

    output_csv = cfg["output_csv"]
    processed_keys = set()
    failed_keys: list[str] = []

    if output_csv.exists() and force:
        # Previously --force appended duplicates and then kept the OLD row on dedupe,
        # so it never actually re-ran anything. Move the old file aside instead.
        backup = output_csv.with_name(f"{output_csv.stem}.bak_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
        output_csv.rename(backup)
        print(f"--force: moved existing output to {backup.name}")

    if output_csv.exists() and not force:
        try:
            existing_df = pd.read_csv(output_csv)
            if "Dialogue_ID" in existing_df.columns and "Utterance_ID" in existing_df.columns:
                processed_keys = set(
                    existing_df["Dialogue_ID"].astype(str).str.strip() + "_" + existing_df["Utterance_ID"].astype(str).str.strip()
                )
                print(f"Found existing progress: {len(processed_keys)}/{total_rows} utterances already completed.")
        except Exception as e:
            print(f"Could not read existing output file ({e}), starting fresh.")

    file_lock = threading.Lock()
    progress_lock = threading.Lock()
    completed_counter = len(processed_keys)

    def process_row(row_tuple):
        nonlocal completed_counter
        idx, row = row_tuple
        key = str(row["Dialogue_ID"]).strip() + "_" + str(row["Utterance_ID"]).strip()
        if key in processed_keys:
            return None

        # Build specialist analysis packet (filter if drop_agent is set)
        specialist_packet_raw = row["specialist_analysis_packet"]
        drop_agent = cfg["drop_agent"]
        if drop_agent:
            try:
                packet_obj = json.loads(specialist_packet_raw)
                if drop_agent in packet_obj:
                    del packet_obj[drop_agent]
                specialist_packet_str = json.dumps(packet_obj, indent=2, ensure_ascii=False)
            except Exception:
                specialist_packet_str = specialist_packet_raw
        else:
            specialist_packet_str = specialist_packet_raw

        user_prompt = user_template.format(
            speaker=row.get("Speaker", ""),
            utterance=row.get("Utterance", ""),
            context=row.get("conversation_history", ""),
            bio_card=row.get("speaker_bio_card", ""),
            prior_council_result=row.get("prior_council_result", "No prior council result available."),
            specialist_analysis_packet=specialist_packet_str,
        )

        try:
            payload, raw_response, finish_reason = call_aggregator_with_retry(
                client=client,
                model=cfg["model"],
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                max_tokens=max_tokens,
            )
        except AggregatorCallFailed as err:
            # Do NOT write a row: the utterance stays unprocessed and is retried on the next run.
            print(f"  [{config_id}] {key}: {err} -- not written, will retry on next run")
            with progress_lock:
                failed_keys.append(key)
            return None

        pred_emotion = get_agent_label(payload)
        confidence = get_agent_confidence(payload)
        reasoning = str(payload.get("council_reasoning") or payload.get("reasoning") or "").strip()
        gold_emotion = str(row.get("Emotion", row.get("gold_emotion", ""))).strip().lower()

        rec_id = str(row.get("Recognition_ID", row.get("record_id", f"{row['Dialogue_ID']}_{row['Utterance_ID']}")))

        result_row = {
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
            "parse_status": get_parse_status(raw_response),
            "finish_reason": finish_reason,
            "max_tokens": max_tokens,
            "dropped_agent": drop_agent or "none",
            "prompt_hash": prompt_hash,
            "model_name": cfg["model"],
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }

        with file_lock:
            write_header = not output_csv.exists() or output_csv.stat().st_size == 0
            res_df = pd.DataFrame([result_row])
            res_df.to_csv(output_csv, mode="a", header=write_header, index=False)

        with progress_lock:
            completed_counter += 1
            if completed_counter % 25 == 0 or completed_counter == total_rows:
                print(f"[{config_id}] Progress: {completed_counter}/{total_rows} utterances completed.")

        return result_row

    items_to_process = [(idx, row) for idx, row in data.iterrows() if (str(row["Dialogue_ID"]).strip() + "_" + str(row["Utterance_ID"]).strip()) not in processed_keys]

    if not items_to_process:
        print(f"[{config_id}] All {total_rows} utterances are already processed.")
    else:
        print(f"[{config_id}] Dispatching {len(items_to_process)} utterances with concurrency={concurrency}...")
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = [executor.submit(process_row, item) for item in items_to_process]
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as exc:
                    print(f"Worker generated exception: {exc}")

    # Reorder according to original subsample sequence
    if output_csv.exists():
        final_df = pd.read_csv(output_csv)
        sub_df = pd.read_csv(subsample_csv)
        sub_df["match_key"] = sub_df["Dialogue_ID"].astype(str).str.strip() + "_" + sub_df["Utterance_ID"].astype(str).str.strip()
        final_df["match_key"] = final_df["Dialogue_ID"].astype(str).str.strip() + "_" + final_df["Utterance_ID"].astype(str).str.strip()
        final_df = final_df.drop_duplicates(subset=["match_key"])

        ordered_df = sub_df[["match_key"]].merge(final_df, on="match_key", how="inner").drop(columns=["match_key"])
        ordered_df.to_csv(output_csv, index=False)
        print(f"[{config_id}] Final output verified & ordered: {len(ordered_df)} rows saved to {output_csv}")
        if "parse_status" in ordered_df.columns:
            print(f"[{config_id}] parse_status counts: {ordered_df['parse_status'].fillna('legacy').value_counts().to_dict()}")
        missing = total_rows - len(ordered_df)
        if missing:
            print(f"[{config_id}] WARNING: {missing} utterances still missing ({len(failed_keys)} failed this run). "
                  f"Re-run the same command to retry them.")


def main():
    parser = argparse.ArgumentParser(description="Run MOSAIC Ablation Sprint")
    parser.add_argument("--run-id", type=str, required=True, help=f"Run ID: {', '.join(RUN_CONFIGS)}")
    parser.add_argument("--concurrency", type=int, default=8, help="Number of concurrent threads (default: 8)")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of utterances (for smoke testing)")
    parser.add_argument("--force", action="store_true", help="Re-run from scratch (existing CSV is moved to a .bak file)")
    parser.add_argument("--max-tokens", type=int, default=2048, help="Aggregator max_tokens (default 2048, the value used for all logged runs)")
    parser.add_argument("--repair", action="store_true",
                        help="Re-run only rows whose aggregator call failed in the existing log; writes <stem>_repaired.csv, original untouched")
    args = parser.parse_args()
    if args.force and args.repair:
        parser.error("--force and --repair are mutually exclusive")

    execute_run(args.run_id, concurrency=args.concurrency, limit=args.limit, force=args.force,
                max_tokens=args.max_tokens, repair=args.repair)


if __name__ == "__main__":
    main()
