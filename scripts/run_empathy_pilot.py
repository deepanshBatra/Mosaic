"""
run_empathy_pilot.py -- Empathy-card pilot for the knowledge council (dev sample only; no test data).

The agent is the council's empathy_reasoner, run alone with its normal inputs (speaker, utterance,
previous <=3 utterances of the same dialogue), exactly as run_pipeline.py builds them. Its meld_label
is the prediction. Four conditions; only the card block differs:
  P0  no cards (the normal prompt)
  P1  agent-chosen: call 1 shows card IDs + emotion-word-free cues (knowledge/empathy/cues_call1.json),
      in an order shuffled per line (seed 2026), never suggests / sounds_like / note, and returns <=2 IDs
      or "none". Call 2 = normal prompt + the chosen cards (cue, suggests, neutral_when). A "none" line
      reuses P0's answer (call 2 would be the P0 prompt).
  P2  random cards, as many per line as P1 chose for that line and model (seed 2026); 0 -> reuse P0.
      Needs the P1 log, so run order is P0, P1, P2, P3.
  P3  top-2 MiniLM cards, query = the line alone (same scoring as scripts/test_card_retrieval.py)

Subcommands
  prep                 compute P3 card assignments -> knowledge/empathy/pilot_assignments.json
  run  --model-key K --cond P0|P1|P2|P3 [--rids-file F] [--out-dir D] --budget USD
  eval                 metrics + paired dialogue-bootstrap CIs -> analysis/results/empathy_pilot.md
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from openrouter_client import LLM, BudgetExceeded, BudgetGuard, CallFailed  # noqa: E402
from run_pipeline import (LABELS, agent_label, agent_label_valid, clean_ascii,  # noqa: E402
                          coerce_agent_output, extract_json_payload, load_council_prompts)

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "data" / "dev_subsample_300.csv"
CARDS = ROOT / "knowledge" / "empathy" / "cards.jsonl"
CUES1 = ROOT / "knowledge" / "empathy" / "cues_call1.json"
ASSIGN = ROOT / "knowledge" / "empathy" / "pilot_assignments.json"
OUT = ROOT / "logs" / "knowledge_pilot"
TOTAL_CAP_USD = 0.50  # everything this pilot spends, smoke tests included (summed from all logs under OUT)
SEED = 2026
CONTEXT_WINDOW = 3
AGENT = "empathy_reasoner"
MODELS = {  # same hosts as the Tier B arms
    "llama31_8b": dict(model="meta-llama/llama-3.1-8b-instruct", provider="Groq", reasoning=None),
    "qwen3_14b_nothink": dict(model="qwen/qwen3-14b", provider="DeepInfra", reasoning=False),
}


# ------------------------------------------------------------------ data
def load_sample() -> pd.DataFrame:
    df = pd.read_csv(SAMPLE)
    for c in ("Speaker", "Utterance", "Emotion"):
        df[c] = df[c].map(clean_ascii)
    df["record_id"] = "dev_" + df["Dialogue_ID"].astype(str) + "_" + df["Utterance_ID"].astype(str)
    return df.sort_values(["Dialogue_ID", "Utterance_ID"]).reset_index(drop=True)


def context_for(df: pd.DataFrame, i: int) -> str:
    """Identical to run_pipeline.context_for: previous <=3 utterances of the same dialogue."""
    d = df.at[i, "Dialogue_ID"]
    prev = df.iloc[max(0, i - CONTEXT_WINDOW):i]
    prev = prev[prev["Dialogue_ID"] == d]
    return "\n".join(f"{r.record_id} | {r.Speaker.strip() or 'Unknown'}: {r.Utterance.strip()}" for r in prev.itertuples())


def load_cards() -> dict:
    return {c["id"]: c for c in (json.loads(l) for l in CARDS.read_text(encoding="utf-8").splitlines() if l.strip())}


# ------------------------------------------------------------------ prompts
SELECT_SYSTEM = "You choose background cards for an analyst who labels the emotion of one line of dialogue. Output JSON only, no prose."
SELECT_USER = """Below is one line of dialogue and a list of background cards. Each card describes a kind of situation, \
taken from research on how people appraise events. Pick the cards (at most 2) whose situation fits this line. \
If no card clearly fits, pick none.

SPEAKER: {speaker}
UTTERANCE: "{utterance}"
CONVERSATION CONTEXT (last 3 turns):
{context}

CARDS:
{cards}

Return JSON only: {{"cards": ["<card id>", "<card id>"]}} with 0, 1 or 2 IDs, or {{"cards": "none"}}."""


def card_block(ids: list[str], cards: dict) -> str:
    lines = ["BACKGROUND CARDS (from research on how people appraise events; use a card only if it fits this line):"]
    for cid in ids:
        c = cards[cid]
        lines.append(f"- [{cid}] Situation: {c['cue']} -> suggests: {c['suggests']}")
        if c.get("neutral_when"):
            lines.append(f"  Neutral instead when: {c['neutral_when']}")
    return "\n".join(lines)


def agent_messages(prompts, speaker, utterance, context, block: str | None) -> list[dict]:
    user = prompts[AGENT]["user"].format(speaker=speaker, utterance=utterance, context=context)
    if block:
        anchor = "\n\nANALYSIS STEPS:"
        assert user.count(anchor) == 1
        user = user.replace(anchor, f"\n\n{block}{anchor}")
    return [{"role": "system", "content": prompts[AGENT]["system"]}, {"role": "user", "content": user}]


def call1_order(rid: str, ids) -> list[str]:
    order = sorted(ids)
    random.Random(f"{SEED}-call1-{rid}").shuffle(order)
    return order


def p2_cards(model_key: str, rid: str, ids, k: int) -> list[str]:
    return random.Random(f"{SEED}-P2-{model_key}-{rid}").sample(sorted(ids), k) if k else []


def pilot_spend() -> float:
    total = 0.0
    for f in OUT.rglob("*.csv"):
        d = pd.read_csv(f, usecols=lambda c: c == "cost_usd")
        if "cost_usd" in d:
            total += float(d["cost_usd"].sum())
    return total


def select_messages(speaker, utterance, context, cues: dict, order: list[str]) -> list[dict]:
    listing = "\n".join(f"{cid}: {cues[cid]}" for cid in order)
    return [{"role": "system", "content": SELECT_SYSTEM},
            {"role": "user", "content": SELECT_USER.format(speaker=speaker, utterance=utterance, context=context, cards=listing)}]


def parse_selection(text: str, valid: set[str]) -> tuple[list[str], str]:
    p = extract_json_payload(text)
    v = p.get("cards") if isinstance(p, dict) else None
    if v is None:
        low = text.lower()
        found = [c for c in sorted(valid) if c in low]
        if found:
            return found[:2], "regex"
        return [], ("none_text" if "none" in low else "unparsed")
    if isinstance(v, str):
        v = [] if v.strip().lower() in ("none", "") else [v]
    ids = [str(x).strip().lower() for x in v if str(x).strip().lower() in valid]
    bad = [x for x in v if str(x).strip().lower() not in valid and str(x).strip().lower() != "none"]
    out = list(dict.fromkeys(ids))
    status = "ok" if not bad and len(out) <= 2 else ("too_many" if len(out) > 2 else "invalid_ids")
    return out[:2], status


# ------------------------------------------------------------------ prep
def prep():
    from sentence_transformers import SentenceTransformer
    df, cards = load_sample(), load_cards()
    ids = list(cards)
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    flat = [(cid, s) for cid in ids for s in cards[cid]["sounds_like"]]
    cemb = model.encode([s for _, s in flat], normalize_embeddings=True)
    qemb = model.encode([u.strip() for u in df["Utterance"]], normalize_embeddings=True)
    sims = qemb @ cemb.T
    p3, p3_scores = {}, {}
    for k, rid in enumerate(df["record_id"]):
        best = {}
        for j, (cid, _) in enumerate(flat):
            best[cid] = max(best.get(cid, -1.0), float(sims[k, j]))
        top = sorted(best.items(), key=lambda x: -x[1])[:2]
        p3[rid] = [c for c, _ in top]
        p3_scores[rid] = [round(s, 4) for _, s in top]
    ASSIGN.write_text(json.dumps({"seed": SEED, "query": "line alone", "P3": p3, "P3_scores": p3_scores}, indent=1), encoding="utf-8")
    print(f"wrote {ASSIGN} for {len(df)} lines")


# ------------------------------------------------------------------ run
def run(a):
    df, cards = load_sample(), load_cards()
    if a.rids_file:
        keep = [l.strip() for l in Path(a.rids_file).read_text().splitlines() if l.strip()]
        sub_idx = [i for i in range(len(df)) if df.at[i, "record_id"] in keep]
    else:
        sub_idx = list(range(len(df)))
    cues = json.loads(CUES1.read_text(encoding="utf-8"))
    assert set(cues) == set(cards)
    assign = json.loads(ASSIGN.read_text(encoding="utf-8"))
    prompts = load_council_prompts("council_aggregator.txt")
    m = MODELS[a.model_key]
    spent = pilot_spend()
    run_budget = min(a.budget, TOTAL_CAP_USD - spent)
    if run_budget <= 0:
        sys.exit(f"pilot total cap ${TOTAL_CAP_USD:.2f} reached (logged ${spent:.4f})")
    print(f"[pilot] logged so far ${spent:.4f}; this run may spend ${run_budget:.4f}")
    budget = BudgetGuard(run_budget)
    budget.start()
    llm = LLM(m["model"], m["provider"], a.max_tokens, reasoning=m["reasoning"], temperature=0.0, budget=budget)
    out_dir = Path(a.out_dir) if a.out_dir else OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{a.model_key}_{a.cond}.csv"
    done = set(pd.read_csv(out)["record_id"]) if out.exists() and out.stat().st_size else set()
    def load(c):
        f = out_dir / f"{a.model_key}_{c}.csv"
        return pd.read_csv(f).drop_duplicates("record_id", keep="last").set_index("record_id") if f.exists() else None
    p0 = load("P0") if a.cond in ("P1", "P2") else None
    p1 = load("P1") if a.cond == "P2" else None
    if a.cond == "P2" and (p1 is None or not set(df.loc[sub_idx, "record_id"]) <= set(p1.index)):
        sys.exit("P2 needs a complete P1 log for these lines; run P1 first")
    todo = [i for i in sub_idx if df.at[i, "record_id"] not in done]
    print(f"[{a.model_key} {a.cond}] {len(done)} done, {len(todo)} to run -> {out}")
    lock = threading.Lock()
    failed = []

    def work(i):
        r = df.iloc[i]
        rid, spk, utt = r.record_id, r.Speaker.strip(), r.Utterance.strip()
        ctx = context_for(df, i)
        row = {"record_id": rid, "Dialogue_ID": r.Dialogue_ID, "Utterance_ID": r.Utterance_ID, "Speaker": spk,
               "Utterance": utt, "gold_emotion": r.Emotion.strip().lower(), "condition": a.cond,
               "model_key": a.model_key, "model_name": m["model"], "provider_requested": m["provider"],
               "conversation_history": ctx, "call1_order": "", "select_raw": "", "select_status": "", "cards_shown": "[]",
               "reused_p0": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0}
        usage = []
        try:
            if a.cond == "P0":
                ids = []
            elif a.cond == "P1":
                order = call1_order(rid, cards)
                sel = llm.chat(select_messages(spk, utt, ctx, cues, order))
                usage.append(sel)
                ids, st = parse_selection(sel.text, set(cards))
                row.update(call1_order=json.dumps(order), select_raw=sel.text, select_status=st)
            elif a.cond == "P2":
                ids = p2_cards(a.model_key, rid, cards, len(json.loads(p1.loc[rid, "cards_shown"])))
            else:
                ids = assign[a.cond][rid]
            row["cards_shown"] = json.dumps(ids)
            if a.cond in ("P1", "P2") and not ids:
                if p0 is None or rid not in p0.index:
                    raise CallFailed("a 0-card line reuses the P0 row; run P0 first")
                q = p0.loc[rid]
                row.update(reused_p0=1, agent_prompt=q["agent_prompt"], raw_response=q["raw_response"],
                           predicted_emotion=q["predicted_emotion"], parse_status=q["parse_status"],
                           finish_reason=q["finish_reason"], provider=q["provider"])
            else:
                msgs = agent_messages(prompts, spk, utt, ctx, card_block(ids, cards) if ids else None)
                res = llm.chat(msgs)
                usage.append(res)
                o = coerce_agent_output(res.text, AGENT)
                row.update(agent_prompt=msgs[1]["content"], raw_response=res.text, predicted_emotion=agent_label(o),
                           parse_status="ok" if agent_label_valid(o) else "invalid_label",
                           finish_reason=res.finish_reason, provider=res.provider)
        except CallFailed as e:
            failed.append(rid)
            print(f"  FAILED {rid}: {e}")
            return
        row["prompt_tokens"] = sum(u.prompt_tokens for u in usage)
        row["completion_tokens"] = sum(u.completion_tokens for u in usage)
        row["cost_usd"] = sum(u.cost for u in usage)
        row["is_correct"] = int(row["predicted_emotion"] == row["gold_emotion"])
        row["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
        with lock:
            pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists() or out.stat().st_size == 0, index=False)

    n = 0
    with ThreadPoolExecutor(max_workers=a.concurrency) as ex:
        futs = [ex.submit(work, i) for i in todo]
        try:
            for f in as_completed(futs):
                f.result()
                n += 1
                if n % 50 == 0:
                    print(f"  {n}/{len(todo)} spent ${budget.spent:.4f}")
        except BudgetExceeded as e:
            print(f"BUDGET STOP: {e}")
            for f in futs:
                f.cancel()
    d = pd.read_csv(out)
    print(f"[{a.model_key} {a.cond}] {len(d)} rows | acc {d['is_correct'].mean():.3f} | session ${budget.spent:.4f} "
          f"| logged ${d['cost_usd'].sum():.4f} | failed {len(failed)} | parse {d['parse_status'].value_counts().to_dict()}")


# ------------------------------------------------------------------ eval
def evaluate(a):
    import numpy as np
    sys.path.insert(0, str(ROOT / "analysis"))
    from common import Bootstrapper, md_table, mf1, sklearn_agreement_check, wf1, write_md
    df, cards = load_sample(), load_cards()
    rids = df["record_id"].tolist()
    dlg = df["Dialogue_ID"].to_numpy()
    gold = df["Emotion"].str.strip().str.lower().to_numpy()
    out_dir = Path(a.out_dir) if a.out_dir else OUT
    boot = Bootstrapper(dlg, a.n_boot, seed=SEED)
    sections = ["# Empathy-card pilot (dev sample, 304 lines, 30 dialogues)", "",
                f"Paired dialogue bootstrap, {a.n_boot} resamples, seed {SEED}. Deltas are condition minus P0.",
                "Main scoring = council rule (an invalid label counts as neutral). 'strict' = an invalid label counts as wrong.",
                "Flips (wrong->right, right->wrong) use main scoring. 'invalid: off-list' = parsed JSON with a label outside the 7;",
                "'invalid: bad JSON' = unparseable output (mostly unescaped quotes in the reasoning field), scored neutral by the council rule.",
                "Models: Llama 3.1 8B (Groq), Qwen3 14B reasoning off (DeepInfra fp8); temperature 0, max_tokens 1200 for every call.",
                f"Total logged spend for the pilot incl. smoke tests: ${pilot_spend():.4f} (cap ${TOTAL_CAP_USD:.2f}).", ""]
    for mk in MODELS:
        logs = {}
        for c in ("P0", "P1", "P2", "P3"):
            p = out_dir / f"{mk}_{c}.csv"
            if p.exists():
                d = pd.read_csv(p).drop_duplicates("record_id", keep="last").set_index("record_id")
                if set(rids) <= set(d.index):
                    logs[c] = d.loc[rids]
        if "P0" not in logs:
            continue
        pred = {c: d["predicted_emotion"].astype(str).str.lower().to_numpy() for c, d in logs.items()}
        strict = {c: np.where(logs[c]["parse_status"].to_numpy() == "ok", pred[c], "__invalid__") for c in pred}
        for c in pred:
            sklearn_agreement_check(gold, pred[c])
        rows = []
        for c, p in pred.items():
            d = logs[c]
            r = {"cond": c, "WF1": wf1(gold, p), "WF1 CI": "[%.3f, %.3f]" % boot.ci(lambda ix: wf1(gold[ix], p[ix])),
                 "MF1": mf1(gold, p), "MF1 CI": "[%.3f, %.3f]" % boot.ci(lambda ix: mf1(gold[ix], p[ix])),
                 "WF1 strict": wf1(gold, strict[c]), "MF1 strict": mf1(gold, strict[c]),
                 "pred neutral": float(np.mean(p == "neutral")), "invalid label": int((d["parse_status"] != "ok").sum()),
                 "none picked": (float(np.mean(d["cards_shown"] == "[]")) if c == "P1" else np.nan),
                 "invalid: off-list": int(((d["parse_status"] != "ok") & d["raw_response"].map(lambda t: bool(extract_json_payload(str(t))))).sum()),
                 "invalid: bad JSON": int(((d["parse_status"] != "ok") & ~d["raw_response"].map(lambda t: bool(extract_json_payload(str(t))))).sum()),
                 "reused P0": int(d["reused_p0"].sum()),
                 "cost $": float(d["cost_usd"].sum())}
            if c != "P0":
                q = pred["P0"]
                for name, f in (("WF1", wf1), ("MF1", mf1)):
                    pt = f(gold, p) - f(gold, q)
                    lo, hi, pn, _ = boot.test(lambda ix: f(gold[ix], p[ix]) - f(gold[ix], q[ix]), pt)
                    r[f"d{name}"] = pt
                    r[f"d{name} CI"] = f"[{lo:+.3f}, {hi:+.3f}]"
                    r[f"d{name} p"] = pn
                for name, f in (("WF1 strict", wf1), ("MF1 strict", mf1)):
                    ps, qs = strict[c], strict["P0"]
                    pt = f(gold, ps) - f(gold, qs)
                    lo, hi, _, _ = boot.test(lambda ix: f(gold[ix], ps[ix]) - f(gold[ix], qs[ix]), pt)
                    r[f"d{name}"] = pt
                    r[f"d{name} CI"] = f"[{lo:+.3f}, {hi:+.3f}]"
                r["wrong->right"] = int(((q != gold) & (p == gold)).sum())
                r["right->wrong"] = int(((q == gold) & (p != gold)).sum())
                r["label changed"] = int((q != p).sum())
            rows.append(r)
        sections += [f"## {mk}", "", md_table(pd.DataFrame(rows), floatfmt=".3f"), ""]
        pick = []
        for cid in cards:
            pr = {"card": cid, "suggests": cards[cid]["suggests"]}
            for c in ("P1", "P2", "P3"):
                if c in logs:
                    pr[c] = float(logs[c]["cards_shown"].map(lambda s: cid in json.loads(s)).mean())
            pick.append(pr)
        sections += ["Share of lines on which each card was shown (P1 = agent picked it):", "",
                     md_table(pd.DataFrame(pick), floatfmt=".3f"), ""]
        if "P1" in logs:
            sections += [f"P1 call-1 parse status: {logs['P1']['select_status'].value_counts().to_dict()}", ""]
    path = write_md("empathy_pilot", sections)
    print("\n".join(sections))
    print(f"\nwrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("prep")
    r = sp.add_parser("run")
    r.add_argument("--model-key", required=True, choices=list(MODELS))
    r.add_argument("--cond", required=True, choices=["P0", "P1", "P2", "P3"])
    r.add_argument("--rids-file")
    r.add_argument("--out-dir")
    r.add_argument("--max-tokens", type=int, default=1200)
    r.add_argument("--concurrency", type=int, default=8)
    r.add_argument("--budget", type=float, required=True)
    e = sp.add_parser("eval")
    e.add_argument("--out-dir")
    e.add_argument("--n-boot", type=int, default=5000)
    a = ap.parse_args()
    {"prep": lambda: prep(), "run": lambda: run(a), "eval": lambda: evaluate(a)}[a.cmd]()


if __name__ == "__main__":
    main()
