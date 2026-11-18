"""
run_pipeline.py -- single-prompt baselines and the full MOSAIC council via OpenRouter.

Reproduces the notebook pipelines (same prompt text, parsing, specialist packet, prior-
prediction feedback) with three deliberate fixes, all logged per row:
  * context is ALWAYS the previous <=3 utterances of the SAME dialogue. The original
    llama3.1_8b_baseline_context / qwen3_8b_baseline_context notebooks took the previous
    3 rows of the file, which crossed into a different dialogue for 36% of subsample rows;
    the context+bio notebooks used 5 turns while the council used 3.
  * "bio" really is bio-card only (the original utterance_bio_cards notebook also passed
    5 turns of history).
  * one pinned provider, real token/cost accounting, failed calls are never written.

Modes: utt | ctx | bio | ctxbio | council, plus the few-shot variants of utt (Tier E):
  fs_retr (7 most similar training utterances + labels) | fs_rand (7 random) | fs_bal (one per label) |
  fs_retr_nolab (the retrieved 7 without labels). Examples: data/fewshot_examples.json (scripts/build_fewshot_examples.py).
Evaluation set: data/meld_test_subsample_700.csv.

Examples
  python scripts/run_pipeline.py --mode ctx --model meta-llama/llama-3.1-8b-instruct --provider Groq --name llama31_8b_groq_ctx
  python scripts/run_pipeline.py --mode council --model qwen/qwen3-14b --provider DeepInfra --reasoning on --name qwen3_14b_think_council
  python scripts/run_pipeline.py --mode utt --model meta-llama/llama-3.1-8b-instruct --provider Groq --temperature 0.7 --name sc/llama31_8b_groq_utt_s1
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from openrouter_client import LLM, BudgetExceeded, BudgetGuard, CallFailed  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SUBSAMPLE = ROOT / "data" / "meld_test_subsample_700.csv"
PROMPTS_DIR = ROOT / "src" / "council_prompts_unsupervised"
BIO_CARD_PATH = ROOT / "logs" / "speaker_bio_cards.txt"
NB_DIR = ROOT / "notebooks" / "unsupervised"
OUT_DIR = ROOT / "logs" / "tier_b"
LABELS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
CONTEXT_WINDOW = 3
FEWSHOT_PATH = ROOT / "data" / "fewshot_examples.json"
FEWSHOT_MODES = {"fs_retr": ("retr", True), "fs_rand": ("rand", True), "fs_bal": ("bal", True), "fs_retr_nolab": ("retr", False)}

# ============================================================== shared helpers (from the notebooks)
def clean_ascii(text) -> str:
    if pd.isna(text):
        return ""
    return unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode("ascii")


def load_bio_cards(path: Path) -> dict:
    cards = {}
    with open(path, "r", encoding="ascii", errors="ignore") as fh:
        for line in fh:
            line = clean_ascii(line).strip()
            if not line or line.startswith("=") or line.startswith("SPEAKER BIO CARDS") or line.startswith("Format:"):
                continue
            if ": " in line:
                name, persona = line.split(": ", 1)
                cards[name.strip().lower()] = persona.strip()
    return cards


def extract_json_payload(raw_text: str) -> dict:
    text = raw_text.strip()
    try:
        p = json.loads(text)
        return p if isinstance(p, dict) else {}
    except json.JSONDecodeError:
        pass
    s, e = text.find("{"), text.rfind("}")
    if s != -1 and e > s:
        try:
            p = json.loads(text[s:e + 1])
            return p if isinstance(p, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def normalize_prediction(raw_text: str) -> str:
    t = re.sub(r"[\r\n\t]+", " ", raw_text.strip().lower())
    for label in LABELS:
        if re.search(rf"\b{re.escape(label)}\b", t):
            return label
    return re.split(r"\s+|[,.;:!?]", t)[0].strip() or "unknown"


def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(SUBSAMPLE)
    for c in ("Speaker", "Utterance", "Emotion"):
        df[c] = df[c].map(clean_ascii)
    df["record_id"] = df["Recognition_ID"].astype(str)
    return df.sort_values(["Dialogue_ID", "Utterance_ID"]).reset_index(drop=True)


def context_for(df: pd.DataFrame, i: int) -> str:
    """Previous <= CONTEXT_WINDOW utterances of the SAME dialogue (df sorted by dialogue, utterance)."""
    d = df.at[i, "Dialogue_ID"]
    prev = df.iloc[max(0, i - CONTEXT_WINDOW):i]
    prev = prev[prev["Dialogue_ID"] == d]
    return "\n".join(f"{r.record_id} | {r.Speaker.strip() or 'Unknown'}: {r.Utterance.strip()}" for r in prev.itertuples())


# ============================================================== single-prompt baselines
def notebook_system_prompt(stem: str) -> str:
    nb = json.loads((NB_DIR / f"{stem}.ipynb").read_text(encoding="utf-8"))
    src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    return re.search(r'SYSTEM_PROMPT\s*=\s*"""(.*?)"""', src, re.S).group(1)


USER_PROMPT_E1 = "Classify the emotion for each of the following utterances.\n\nUtterances:\n{utterances}\n\nReturn JSON only."
SYSTEM_PROMPTS = {  # exact text of the original notebooks
    "utt": "llama3.1_8b_baseline", "ctx": "llama3.1_8b_baseline_context",
    "bio": "llama3.1_8b_utterance_bio_cards", "ctxbio": "llama3.1_8b_context_bio_cards",
    **{m: "llama3.1_8b_baseline" for m in FEWSHOT_MODES},  # few-shot = the utt prompt + an example block
}


def current_block(rid, speaker, utterance) -> str:
    return (f"Current utterance:\nrecognition_id: {rid}\nspeaker: {speaker.strip()}\n"
            f"allowed_labels: [{', '.join(LABELS)}]\nutterance_text: \"\"\"{utterance.strip()}\"\"\"\n\n"
            "Return exactly one prediction item in JSON. No extra text.")


def fewshot_block(examples: list[dict], with_labels: bool) -> str:
    if with_labels:
        lines = "\n".join(f'"{e["utterance"]}" -> {e["label"]}' for e in examples)
        return f"Here are some labelled example utterances from the same TV show, for reference:\n{lines}\n\n"
    lines = "\n".join(f'"{e["utterance"]}"' for e in examples)
    return f"Here are some example utterances from the same TV show, for reference:\n{lines}\n\n"


def build_single_prompt(mode: str, system: str, rid, speaker, utterance, history, bio, examples=None) -> str:
    if mode in FEWSHOT_MODES:
        block = fewshot_block(examples, FEWSHOT_MODES[mode][1])
        return f"{system}\nUser: {block}{USER_PROMPT_E1.format(utterances=utterance.strip())}\nAssistant: "
    if mode == "utt":
        return f"{system}\nUser: {USER_PROMPT_E1.format(utterances=utterance.strip())}\nAssistant: "
    hist = history.strip() or "No previous conversation history available."
    biob = bio.strip() or "No speaker bio card available."
    parts = [system]
    if mode in ("ctx", "ctxbio"):
        parts.append(f"Conversation history (previous utterances):\n{hist}\n")
    if mode in ("bio", "ctxbio"):
        parts.append(f"Speaker bio card (only for the current speaker):\n{biob}\n")
    parts.append(current_block(rid, speaker, utterance))
    return "\n".join(parts)


def parse_single(raw_text: str) -> tuple[str, str, str]:
    p = extract_json_payload(raw_text)
    preds = p.get("predictions", []) if isinstance(p, dict) else []
    if isinstance(preds, list) and preds and isinstance(preds[0], dict):
        lab = str(preds[0].get("predicted_emotion", "")).strip().lower()
        if lab in LABELS:
            return lab, str(preds[0].get("reasoning", "")).strip(), "ok"
    if isinstance(p, dict) and str(p.get("predicted_emotion", "")).strip().lower() in LABELS:
        return str(p["predicted_emotion"]).strip().lower(), str(p.get("reasoning", "")), "ok_flat"
    lab = normalize_prediction(raw_text)
    return lab, "", ("regex" if lab in LABELS else "unparsed")


# ============================================================== council (from the council notebooks)
PROMPT_PREFIXES = {"character_profiler": "CHARACTER_PROFILER", "relational_graph_manager": "RELATIONAL_GRAPH",
                   "social_dynamics_expert": "SOCIAL_DYNAMICS", "context_manager": "CONTEXT_MANAGER",
                   "emotional_shift_detector": "EMOTIONAL_SHIFT", "empathy_reasoner": "EMPATHY_REASONER",
                   "council_aggregator": "COUNCIL_AGGREGATOR"}
SPECIALIST_FACT_FIELDS = {
    "character_profiler": ["baseline_arousal_match", "trigger_detected", "trigger_description", "masking_detected",
                           "masked_emotion", "deviation_type", "sarcasm_probability", "primary_tag", "meld_label"],
    "relational_graph_manager": ["addressee", "relationship_type", "power_dynamic", "implicit_tension",
                                 "tension_description", "relational_effect", "amplified_emotion", "meld_label"],
    "social_dynamics_expert": ["reports_agree", "dominant_signal", "social_performance_detected", "performance_description",
                               "relational_override", "override_reason", "synthesized_tag", "meld_label"],
    "context_manager": ["context_dominant_emotion", "utterance_relation_to_context", "trigger_turn",
                        "context_supports_neutral", "ambiguous_utterance", "meld_label"],
    "emotional_shift_detector": ["prior_speaker_emotion", "valence_change", "arousal_change", "shift_type",
                                 "shift_trigger", "genuine_shift", "meld_label"],
    "empathy_reasoner": ["literal_emotion", "pragmatic_gap_detected", "gap_type", "underlying_emotion",
                         "disgust_check", "fear_sadness_check", "surface_is_true", "meld_label"],
}
LAYER1 = ["character_profiler", "relational_graph_manager", "context_manager", "emotional_shift_detector", "empathy_reasoner"]
OUTPUT_COLS = {"character_profiler": "character_profiler_output", "relational_graph_manager": "relational_graph_output",
               "social_dynamics_expert": "social_dynamics_output", "context_manager": "context_manager_output",
               "emotional_shift_detector": "emotional_shift_output", "empathy_reasoner": "empathy_reasoner_output"}


def load_council_prompts(aggregator_file: str) -> dict:
    files = {a: PROMPTS_DIR / f"{a}.txt" for a in PROMPT_PREFIXES}
    files["council_aggregator"] = PROMPTS_DIR / aggregator_file
    out = {}
    for a, path in files.items():
        ns: dict = {}
        exec(path.read_text(encoding="utf-8"), ns)
        out[a] = {"system": ns[f"{PROMPT_PREFIXES[a]}_SYSTEM"], "user": ns[f"{PROMPT_PREFIXES[a]}_USER"]}
    return out


def coerce_agent_output(raw_text: str, agent: str) -> dict:
    p = extract_json_payload(raw_text)
    p.setdefault("agent", agent)
    p.setdefault("confidence", 0.0)
    p.setdefault("reasoning", "")
    if "predicted_emotion" not in p and "meld_label" in p:
        p["predicted_emotion"] = p.get("meld_label", "neutral")
    if "meld_label" not in p and "predicted_emotion" in p:
        p["meld_label"] = p.get("predicted_emotion", "neutral")
    return p


def agent_label(o: dict) -> str:
    lab = str(o.get("predicted_emotion") or o.get("meld_label") or "neutral").strip().lower()
    return lab if lab in LABELS else "neutral"


def agent_label_valid(o: dict) -> bool:
    return str(o.get("predicted_emotion") or o.get("meld_label") or "").strip().lower() in LABELS


def agent_conf(o: dict) -> float:
    try:
        return float(o.get("confidence", 0.0))
    except (TypeError, ValueError):
        return 0.0


def build_packet(outs: dict) -> str:
    packet = {}
    for a, o in outs.items():
        facts = {f: o.get(f) for f in SPECIALIST_FACT_FIELDS.get(a, []) if f in o}
        packet[a] = {"label": agent_label(o), "confidence": agent_conf(o),
                     "reasoning": str(o.get("reasoning") or o.get("council_reasoning") or "").strip(), "facts": facts}
    return json.dumps(packet, indent=2, ensure_ascii=False)


def format_prior(prior) -> str:
    if not prior:
        return "No prior council result available."
    return prior if isinstance(prior, str) else json.dumps(prior, ensure_ascii=False)


def prior_snapshot(o: dict) -> dict:
    return {k: o.get(k, d) for k, d in (("predicted_emotion", "neutral"), ("confidence", 0.0), ("council_reasoning", ""),
                                        ("agent_agreement", ""), ("majority_label", ""), ("dominant_agent", ""))}


def user_prompt(prompts, agent, *, speaker, utterance, context, bio_card, char_out="", rel_out="", prior="", packet=""):
    t = prompts[agent]["user"]
    if agent in ("character_profiler", "relational_graph_manager", "emotional_shift_detector"):
        return t.format(speaker=speaker, utterance=utterance, context=context, bio_card=bio_card)
    if agent == "social_dynamics_expert":
        return t.format(speaker=speaker, utterance=utterance, context=context,
                        character_profiler_output=char_out, relational_graph_output=rel_out)
    if agent in ("context_manager", "empathy_reasoner"):
        return t.format(speaker=speaker, utterance=utterance, context=context)
    return t.format(speaker=speaker, utterance=utterance, context=context, bio_card=bio_card,
                    prior_council_result=prior, specialist_analysis_packet=packet)


# ============================================================== runner
class Runner:
    def __init__(self, args):
        self.a = args
        self.df = load_dataset()
        if args.limit:
            keep = self.df["Dialogue_ID"].drop_duplicates().head(args.limit)
            self.df = self.df[self.df["Dialogue_ID"].isin(keep)].reset_index(drop=True)
        self.bio = load_bio_cards(BIO_CARD_PATH)
        self.budget = BudgetGuard(args.budget, reserve_usd=args.reserve)
        reasoning = {"on": True, "off": False, "none": None}[args.reasoning]
        self.llm = LLM(args.model, args.provider, args.max_tokens, reasoning=reasoning, temperature=args.temperature,
                       budget=self.budget)
        self.out = OUT_DIR / f"{args.name}.csv"
        self.out.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.failed = []

    def meta(self) -> dict:
        return {"run_name": self.a.name, "mode": self.a.mode, "model_name": self.a.model, "provider_requested": self.a.provider,
                "reasoning_mode": self.a.reasoning, "max_tokens": self.a.max_tokens, "temperature": self.a.temperature, "context_window": CONTEXT_WINDOW,
                "aggregator_prompt": self.a.aggregator_prompt if self.a.mode == "council" else "",
                "timestamp_utc": datetime.now(timezone.utc).isoformat()}

    def append(self, row: dict):
        with self.lock:
            header = not self.out.exists() or self.out.stat().st_size == 0
            pd.DataFrame([row]).to_csv(self.out, mode="a", header=header, index=False)

    def done(self) -> pd.DataFrame:
        if self.out.exists() and self.out.stat().st_size > 0:
            return pd.read_csv(self.out, low_memory=False)
        return pd.DataFrame(columns=["record_id"])

    def base_row(self, i: int) -> dict:
        r = self.df.iloc[i]
        return {"record_id": r.record_id, "Dialogue_ID": r.Dialogue_ID, "Utterance_ID": r.Utterance_ID, "Season": r.Season,
                "Episode": r.Episode, "Speaker": r.Speaker, "Utterance": r.Utterance, "gold_emotion": r.Emotion.strip().lower()}

    # ---------------- single prompt
    def run_single(self):
        system = notebook_system_prompt(SYSTEM_PROMPTS[self.a.mode])
        fs = None
        if self.a.mode in FEWSHOT_MODES:
            fs = json.loads(FEWSHOT_PATH.read_text(encoding="utf-8"))["examples"][FEWSHOT_MODES[self.a.mode][0]]
        done = set(self.done()["record_id"].astype(str))
        todo = [i for i in range(len(self.df)) if self.df.at[i, "record_id"] not in done]
        print(f"[{self.a.name}] {len(done)} done, {len(todo)} to run")

        def work(i):
            r = self.df.iloc[i]
            hist = context_for(self.df, i) if self.a.mode in ("ctx", "ctxbio") else ""
            bio = self.bio.get(r.Speaker.strip().lower(), "") if self.a.mode in ("bio", "ctxbio") else ""
            ex = fs[r.record_id] if fs is not None else None
            prompt = build_single_prompt(self.a.mode, system, r.record_id, r.Speaker, r.Utterance, hist, bio, ex)
            try:
                res = self.llm.chat([{"role": "user", "content": prompt}])
            except CallFailed as e:
                self.failed.append(r.record_id)
                print(f"  FAILED {r.record_id}: {e}")
                return
            lab, why, status = parse_single(res.text)
            row = {**self.base_row(i), "conversation_history": hist, "speaker_bio_card": bio, "predicted_emotion": lab,
                   "fewshot_examples": json.dumps([[e["train_row"], e["label"]] for e in ex]) if ex else "",
                   "reasoning": why, "is_correct": int(lab == r.Emotion.strip().lower()), "parse_status": status,
                   "raw_response": res.text, "finish_reason": res.finish_reason, "provider": res.provider,
                   "prompt_tokens": res.prompt_tokens, "completion_tokens": res.completion_tokens,
                   "reasoning_tokens": res.reasoning_tokens, "cost_usd": res.cost, **self.meta()}
            self.append(row)

        self._pool(work, todo)

    # ---------------- council
    def council_utterance(self, prompts, i: int, prior):
        r = self.df.iloc[i]
        speaker, utt = r.Speaker.strip(), r.Utterance.strip()
        ctx = context_for(self.df, i)
        bio = self.bio.get(speaker.lower(), "")
        usage = []

        def call(agent, **kw):
            res = self.llm.chat([{"role": "system", "content": prompts[agent]["system"]},
                                 {"role": "user", "content": user_prompt(prompts, agent, speaker=speaker, utterance=utt,
                                                                         context=ctx, bio_card=bio, **kw)}])
            usage.append(res)
            return coerce_agent_output(res.text, agent), res

        with ThreadPoolExecutor(max_workers=len(LAYER1)) as ex:
            futs = {ex.submit(call, a): a for a in LAYER1}
            l1 = {futs[f]: f.result() for f in as_completed(futs)}
        outs = {a: l1[a][0] for a in LAYER1}
        outs["social_dynamics_expert"], _ = call("social_dynamics_expert",
                                                 char_out=json.dumps(outs["character_profiler"], ensure_ascii=False),
                                                 rel_out=json.dumps(outs["relational_graph_manager"], ensure_ascii=False))
        ordered = {a: outs[a] for a in ["character_profiler", "relational_graph_manager", "social_dynamics_expert",
                                         "context_manager", "emotional_shift_detector", "empathy_reasoner"]}
        packet = build_packet(ordered)
        final, fres = call("council_aggregator", prior=format_prior(prior), packet=packet)
        pred = agent_label(final)
        row = {**self.base_row(i), "conversation_history": ctx, "speaker_bio_card": bio,
               "prior_council_result": format_prior(prior), "specialist_analysis_packet": packet,
               **{OUTPUT_COLS[a]: json.dumps(o, ensure_ascii=False) for a, o in ordered.items()},
               "predicted_emotion": pred, "reasoning": str(final.get("council_reasoning", "")).strip(),
               "confidence": agent_conf(final), "agent_agreement": final.get("agent_agreement", ""),
               "majority_label": final.get("majority_label", ""), "dominant_agent": final.get("dominant_agent", ""),
               "is_correct": int(pred == r.Emotion.strip().lower()),
               "parse_status": "ok" if agent_label_valid(final) else "invalid_label",
               "specialists_invalid_label": sum(not agent_label_valid(o) for o in ordered.values()),
               "raw_aggregator_response": fres.text, "finish_reason": fres.finish_reason, "provider": fres.provider,
               "prompt_tokens": sum(u.prompt_tokens for u in usage), "completion_tokens": sum(u.completion_tokens for u in usage),
               "reasoning_tokens": sum(u.reasoning_tokens for u in usage), "cost_usd": sum(u.cost for u in usage),
               "max_finish_length": int(any(u.finish_reason == "length" for u in usage)), **self.meta()}
        return row, prior_snapshot(final)

    def run_council(self):
        prompts = load_council_prompts(self.a.aggregator_prompt)
        done_df = self.done()
        done = set(done_df["record_id"].astype(str))
        prior_by_dlg = {}
        for _, r in done_df.iterrows():  # rows were appended in dialogue order
            prior_by_dlg[str(r["Dialogue_ID"])] = {"predicted_emotion": r.get("predicted_emotion", "neutral"),
                                                   "confidence": r.get("confidence", 0.0), "council_reasoning": r.get("reasoning", ""),
                                                   "agent_agreement": r.get("agent_agreement", ""),
                                                   "majority_label": r.get("majority_label", ""), "dominant_agent": r.get("dominant_agent", "")}
        dialogues = [g.index.tolist() for _, g in self.df.groupby("Dialogue_ID", sort=False)]
        todo = [[i for i in idx if self.df.at[i, "record_id"] not in done] for idx in dialogues]
        todo = [t for t in todo if t]
        print(f"[{self.a.name}] {len(done)} utterances done, {sum(map(len, todo))} to run in {len(todo)} dialogues")

        def work(idx):
            d = str(self.df.at[idx[0], "Dialogue_ID"])
            prior = prior_by_dlg.get(d)
            for i in idx:  # sequential within a dialogue: each step feeds the next
                try:
                    row, prior = self.council_utterance(prompts, i, prior)
                except CallFailed as e:
                    self.failed.append(self.df.at[i, "record_id"])
                    print(f"  FAILED {self.df.at[i, 'record_id']} ({e}); stopping dialogue {d}, re-run to resume")
                    return
                self.append(row)

        self._pool(work, todo)

    # ---------------- plumbing
    def _pool(self, fn, items):
        n = 0
        with ThreadPoolExecutor(max_workers=self.a.concurrency) as ex:
            futs = [ex.submit(fn, it) for it in items]
            try:
                for f in as_completed(futs):
                    f.result()
                    n += 1
                    if n % 25 == 0:
                        print(f"  [{self.a.name}] {n}/{len(items)} units, spent ${self.budget.spent:.3f}")
            except BudgetExceeded as e:
                print(f"BUDGET STOP: {e}")
                for f in futs:
                    f.cancel()
                raise

    def finish(self):
        df = self.done()
        if df.empty:
            return
        df = df.drop_duplicates("record_id", keep="last")
        order = {rid: k for k, rid in enumerate(self.df["record_id"])}
        df = df.sort_values("record_id", key=lambda s: s.map(order))
        df.to_csv(self.out, index=False)
        acc = (df["predicted_emotion"] == df["gold_emotion"]).mean()
        print(f"[{self.a.name}] {len(df)}/{len(self.df)} rows | acc {acc:.4f} | this session ${self.budget.spent:.3f} "
              f"over {self.budget.calls} calls | total logged ${df['cost_usd'].sum():.3f} | failed {len(self.failed)}")
        if "parse_status" in df:
            print(f"  parse_status: {df['parse_status'].value_counts().to_dict()}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=["utt", "ctx", "bio", "ctxbio", "council", *FEWSHOT_MODES])
    ap.add_argument("--model", required=True)
    ap.add_argument("--provider", required=True, help='OpenRouter provider name, e.g. "Groq", "DeepInfra"')
    ap.add_argument("--name", required=True, help="output stem -> logs/tier_b/<name>.csv")
    ap.add_argument("--reasoning", choices=["on", "off", "none"], default="none")
    ap.add_argument("--max-tokens", type=int, default=None, help="default: 200 single / 1200 council; 4096 if reasoning on")
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="0 for all paper runs; >0 for self-consistency samples (each sample is its own --name)")
    ap.add_argument("--aggregator-prompt", default="council_aggregator.txt")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="only the first N dialogues (smoke test)")
    ap.add_argument("--budget", type=float, required=True, help="max USD this invocation may spend")
    ap.add_argument("--reserve", type=float, default=0.75, help="stop if account credit falls below this")
    a = ap.parse_args()
    if a.max_tokens is None:
        a.max_tokens = 4096 if a.reasoning == "on" else (1200 if a.mode == "council" else 200)
    r = Runner(a)
    r.budget.start()
    try:
        r.run_council() if a.mode == "council" else r.run_single()
    finally:
        r.finish()


if __name__ == "__main__":
    main()
