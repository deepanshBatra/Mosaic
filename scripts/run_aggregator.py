"""
run_aggregator.py -- re-run ONLY the council aggregator on cached specialist outputs.

Generalises run_ablation_sprint.py (kept for the record) with a pinned provider, real
cost accounting, and the Tier B manipulations:

  --prompt FILE      aggregator prompt (e.g. council_aggregator_rm_all.txt)
  --drop-agent A     remove one specialist from the packet (leave-one-out)
  --no-prior         replace the prior-prediction feedback with "No prior council result available."
  --packet-only      hide the raw context and bio card (aggregator sees utterance + packet only)
  --repeat N         tag for repeat runs of an identical configuration (noise floor)

Inputs (packets, context, bio, prior) come from --cache, a full-council log. Output:
logs/tier_b/<name>.csv with the same columns as the original ablation logs plus usage.

Example
  python scripts/run_aggregator.py --cache logs/llama3.1_8b_mosaic_council.csv \\
      --model meta-llama/llama-3.1-8b-instruct --provider Groq --name llama_groq_agg_control --budget 0.3
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from openrouter_client import LLM, BudgetExceeded, BudgetGuard, CallFailed  # noqa: E402
from run_pipeline import LABELS, OUT_DIR, PROMPTS_DIR, ROOT, agent_conf, agent_label, agent_label_valid, \
    coerce_agent_output  # noqa: E402

SUBSAMPLE = ROOT / "data" / "meld_test_subsample_700.csv"
SPECIALISTS = ["character_profiler", "relational_graph_manager", "social_dynamics_expert",
               "context_manager", "emotional_shift_detector", "empathy_reasoner"]
NO_PRIOR = "No prior council result available."


def load_prompt(path: Path):
    ns: dict = {}
    exec(path.read_text(encoding="utf-8"), ns)
    s, u = ns["COUNCIL_AGGREGATOR_SYSTEM"], ns["COUNCIL_AGGREGATOR_USER"]
    return s, u, hashlib.sha256((s + "\n" + u).encode("utf-8")).hexdigest()[:12]


def s(v) -> str:
    return "" if pd.isna(v) else str(v)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True, help="full-council log providing packets / context / bio / prior")
    ap.add_argument("--model", required=True)
    ap.add_argument("--provider", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--prompt", default="council_aggregator.txt")
    ap.add_argument("--drop-agent", default=None, choices=SPECIALISTS)
    ap.add_argument("--no-prior", action="store_true")
    ap.add_argument("--packet-only", action="store_true")
    ap.add_argument("--repeat", type=int, default=0)
    ap.add_argument("--reasoning", choices=["on", "off", "none"], default="none")
    ap.add_argument("--max-tokens", type=int, default=None, help="default 1200 (4096 if reasoning on)")
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--budget", type=float, required=True)
    ap.add_argument("--reserve", type=float, default=0.75)
    a = ap.parse_args()
    max_tokens = a.max_tokens or (4096 if a.reasoning == "on" else 1200)

    system, template, phash = load_prompt(PROMPTS_DIR / a.prompt)
    sub = pd.read_csv(SUBSAMPLE)
    cache = pd.read_csv(ROOT / a.cache if not Path(a.cache).is_absolute() else a.cache, low_memory=False)
    cache["record_id"] = cache["record_id"].astype(str)
    cache = cache.drop_duplicates("record_id", keep="last").set_index("record_id")
    rows = cache.reindex(sub["Recognition_ID"].astype(str))
    missing = rows["specialist_analysis_packet"].isna().sum()
    assert missing == 0, f"{missing} subsample rows missing from cache {a.cache}"
    if a.limit:
        rows = rows.head(a.limit)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{a.name}.csv"
    done = set(pd.read_csv(out)["record_id"].astype(str)) if out.exists() and out.stat().st_size else set()
    budget = BudgetGuard(a.budget, reserve_usd=a.reserve)
    budget.start()
    llm = LLM(a.model, a.provider, max_tokens, reasoning={"on": True, "off": False, "none": None}[a.reasoning], budget=budget)
    lock, failed = threading.Lock(), []
    gold_col = "gold_emotion" if "gold_emotion" in rows.columns else "Emotion"
    print(f"[{a.name}] prompt={a.prompt} ({phash}) drop={a.drop_agent} no_prior={a.no_prior} packet_only={a.packet_only} "
          f"| {len(done)} done, {len(rows) - len(done)} to run")

    def work(item):
        rid, r = item
        packet = s(r["specialist_analysis_packet"])
        if a.drop_agent:
            obj = json.loads(packet)
            obj.pop(a.drop_agent, None)
            packet = json.dumps(obj, indent=2, ensure_ascii=False)
        prior = NO_PRIOR if a.no_prior else (s(r.get("prior_council_result")) or NO_PRIOR)
        context = "(not provided)" if a.packet_only else s(r.get("conversation_history"))
        bio = "(not provided)" if a.packet_only else s(r.get("speaker_bio_card"))
        user = template.format(speaker=s(r["Speaker"]), utterance=s(r["Utterance"]), context=context, bio_card=bio,
                               prior_council_result=prior, specialist_analysis_packet=packet)
        try:
            res = llm.chat([{"role": "system", "content": system}, {"role": "user", "content": user}])
        except CallFailed as e:
            failed.append(rid)
            print(f"  FAILED {rid}: {e}")
            return
        p = coerce_agent_output(res.text, "council_aggregator")
        pred, gold = agent_label(p), s(r[gold_col]).strip().lower()
        row = {"record_id": rid, "Dialogue_ID": r["Dialogue_ID"], "Utterance_ID": r["Utterance_ID"], "Season": r["Season"],
               "Episode": r["Episode"], "Speaker": r["Speaker"], "Utterance": r["Utterance"], "gold_emotion": gold,
               "predicted_emotion": pred, "confidence": agent_conf(p), "reasoning": s(p.get("council_reasoning") or p.get("reasoning")),
               "agent_agreement": p.get("agent_agreement", ""), "dominant_agent": p.get("dominant_agent", ""),
               "is_correct": int(pred == gold), "parse_status": "ok" if agent_label_valid(p) else "invalid_label",
               "raw_aggregator_response": res.text, "finish_reason": res.finish_reason, "provider": res.provider,
               "prompt_tokens": res.prompt_tokens, "completion_tokens": res.completion_tokens,
               "reasoning_tokens": res.reasoning_tokens, "cost_usd": res.cost,
               "run_name": a.name, "cache": Path(a.cache).name, "model_name": a.model, "provider_requested": a.provider,
               "prompt_file": a.prompt, "prompt_hash": phash, "dropped_agent": a.drop_agent or "none",
               "no_prior": a.no_prior, "packet_only": a.packet_only, "repeat": a.repeat,
               "reasoning_mode": a.reasoning, "max_tokens": max_tokens, "timestamp_utc": datetime.now(timezone.utc).isoformat()}
        with lock:
            pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists() or out.stat().st_size == 0, index=False)

    items = [(rid, r) for rid, r in rows.iterrows() if rid not in done]
    try:
        with ThreadPoolExecutor(max_workers=a.concurrency) as ex:
            futs = [ex.submit(work, it) for it in items]
            for k, f in enumerate(as_completed(futs), 1):
                f.result()
                if k % 100 == 0:
                    print(f"  [{a.name}] {k}/{len(items)} spent ${budget.spent:.3f}")
    except BudgetExceeded as e:
        print(f"BUDGET STOP: {e}")
    finally:
        if out.exists():
            df = pd.read_csv(out).drop_duplicates("record_id", keep="last")
            order = {rid: k for k, rid in enumerate(sub["Recognition_ID"].astype(str))}
            df = df.sort_values("record_id", key=lambda x: x.map(order))
            df.to_csv(out, index=False)
            print(f"[{a.name}] {len(df)}/{len(rows)} rows | acc {(df.predicted_emotion == df.gold_emotion).mean():.4f} | "
                  f"session ${budget.spent:.3f} | total logged ${df.cost_usd.sum():.3f} | failed {len(failed)} | "
                  f"parse {df.parse_status.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
