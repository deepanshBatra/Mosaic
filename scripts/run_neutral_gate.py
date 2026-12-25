"""
run_neutral_gate.py -- neutral-gate pilot for the knowledge council (MELD dev only; test is never read).

Sets (all whole dialogues from data/dev_sent_emo.csv):
  sample   data/dev_subsample_300.csv (304 lines)            -- development / selection
  tune     ~400 of the other 805 dev lines                   -- G3 threshold only
  confirm  the remaining ~405 dev lines                       -- one final confirmation of the locked setup

Runs (one CSV per model x condition x set under logs/neutral_gate/):
  single   the Tier-B single prompt, utterance only (run_pipeline --mode utt text)
  g2       an LLM prompt that only answers "neutral" or "emotional" (utterance only, like `single`)
  g2c      the same G2 prompt plus the previous <=3 lines of the same dialogue
  s0       stage 2 "S0": the plain single prompt, limited to the 6 emotions (utterance only)
  s2n      stage 2 "S1" without cards: empathy_reasoner limited to the 6 emotions
  s2c      stage 2 "S2" with agent-chosen cards (call 1 IDs + emotion-free cues, shuffled per line; call 2 shows
           cue + suggests). Card emp-09 (suggests neutral) and every neutral_when are left out in stage 2.
           A line where call 1 picks "none" reuses the s2n answer (call 2 would be the s2n prompt).
Gates: G1 = single's own neutral decision, G2 = g2, G2c = g2c, G3 = MiniLM + logistic regression on GoEmotions,
G4 = per-model majority vote of G1, G2 and G3 (no API calls).
Two-stage system = gate says neutral -> neutral; else the stage-2 label.

Every LLM answer whose label is outside the allowed list (or unparseable) is re-asked ONCE in the same
conversation with the allowed labels; reask_* columns log it. If the re-ask also fails, the old fallback
applies (single: run_pipeline.parse_single; empathy: neutral; g2: neutral) and parse_status says so.

Subcommands: split | g3 | run | eval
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

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from openrouter_client import LLM, BudgetExceeded, BudgetGuard, CallFailed  # noqa: E402
from run_pipeline import (LABELS, build_single_prompt, clean_ascii, coerce_agent_output,  # noqa: E402
                          extract_json_payload, load_council_prompts, notebook_system_prompt, parse_single)
from run_empathy_pilot import MODELS, load_cards, parse_selection  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEV = ROOT / "data" / "dev_sent_emo.csv"
SAMPLE = ROOT / "data" / "dev_subsample_300.csv"
SAMPLE_STATS = ROOT / "data" / "dev_subsample_300_stats.json"
TUNE = ROOT / "data" / "dev_gate_tune.csv"
CONFIRM = ROOT / "data" / "dev_gate_confirm.csv"
SPLIT_STATS = ROOT / "data" / "dev_gate_split_stats.json"
GOEMO = ROOT / "data" / "goemotions"
GOEMO_URL = "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data/{}"
CUES1 = ROOT / "knowledge" / "empathy" / "cues_call1.json"
OUT = ROOT / "logs" / "neutral_gate"
G3_SCORES = OUT / "g3_scores.csv"
G3_META = OUT / "g3_meta.json"
SEED = 2026
TOTAL_CAP_USD = 0.50  # this whole pilot, smoke tests included
EMOTIONS6 = [l for l in LABELS if l != "neutral"]
STAGE2_EXCLUDE = {"emp-09"}  # suggests neutral; stage 2 may not answer neutral
AGENT = "empathy_reasoner"
MAX_TOKENS = {"single": 200, "g2": 200, "g2c": 200, "s0": 200, "s2n": 1200, "s2c": 1200}
STAGE2 = {"s0": "S0", "s2n": "S1", "s2c": "S2"}
GATES = ["G1", "G2", "G2c", "G3", "G4"]  # Tier-B defaults; same for both models
SETS = {"sample": SAMPLE, "tune": TUNE, "confirm": CONFIRM}
ROW_COLS = ["record_id", "Dialogue_ID", "Utterance_ID", "Speaker", "Utterance", "gold_emotion", "set", "condition", "gate",
            "model_key", "model_name", "provider_requested", "max_tokens", "temperature", "call1_order", "select_raw",
            "select_status", "cards_shown", "reused_s2n", "agent_prompt", "raw_response", "first_response", "first_label",
            "reasked", "reask_fixed", "predicted_emotion", "parse_status", "finish_reason", "provider", "n_calls",
            "prompt_tokens", "completion_tokens", "cost_usd", "timestamp_utc"]  # fixed order: rows are appended one by one


# ============================================================ data
def rid_of(df) -> pd.Series:
    return "dev_" + df["Dialogue_ID"].astype(str) + "_" + df["Utterance_ID"].astype(str)


def load_set(name: str) -> pd.DataFrame:
    df = pd.read_csv(SETS[name])
    for c in ("Speaker", "Utterance", "Emotion"):
        df[c] = df[c].map(clean_ascii)
    df["Emotion"] = df["Emotion"].str.strip().str.lower()
    df["record_id"] = rid_of(df)
    return df.sort_values(["Dialogue_ID", "Utterance_ID"]).reset_index(drop=True)


def context_for(df: pd.DataFrame, i: int) -> str:
    """Same as run_pipeline.context_for: previous <=3 lines of the same dialogue (sets are whole dialogues)."""
    d = df.at[i, "Dialogue_ID"]
    prev = df.iloc[max(0, i - 3):i]
    prev = prev[prev["Dialogue_ID"] == d]
    return "\n".join(f"{r.record_id} | {r.Speaker.strip() or 'Unknown'}: {r.Utterance.strip()}" for r in prev.itertuples())


def split():
    dev = pd.read_csv(DEV)
    sample_d = set(json.loads(SAMPLE_STATS.read_text())["dialogue_ids"])
    pool = dev[~dev["Dialogue_ID"].isin(sample_d)]
    target_n = 400
    mix = pool["Emotion"].value_counts(normalize=True)
    by_d = {d: g["Emotion"].value_counts() for d, g in pool.groupby("Dialogue_ID")}
    dids = sorted(by_d)
    rng = random.Random(SEED)

    def cost(sel):
        tot = sum((by_d[d] for d in sel), pd.Series(dtype=float)).reindex(mix.index, fill_value=0)
        n = tot.sum()
        return float((tot / n - mix).abs().sum()) + 0.01 * abs(n - target_n), int(n)

    best = None
    for _ in range(3000):  # random restarts: shuffle, fill to ~400, keep the best emotion-mix match
        order = dids[:]
        rng.shuffle(order)
        sel, n = [], 0
        for d in order:
            k = int(by_d[d].sum())
            if n + k <= target_n + 2:
                sel.append(d)
                n += k
        if not (target_n - 2 <= n <= target_n + 2):
            continue
        c, n = cost(sel)
        if best is None or c < best[0]:
            best = (c, n, sorted(sel))
    _, n, tune_d = best
    tune = pool[pool["Dialogue_ID"].isin(tune_d)]
    conf = pool[~pool["Dialogue_ID"].isin(tune_d)]
    tune.to_csv(TUNE, index=False)
    conf.to_csv(CONFIRM, index=False)
    pct = lambda s: {k: round(float(v), 4) for k, v in s["Emotion"].value_counts(normalize=True).sort_index().items()}
    stats = {"source": "data/dev_sent_emo.csv minus the 30 sample dialogues", "seed": SEED, "restarts": 3000,
             "pool_lines": len(pool), "tune_lines": len(tune), "tune_dialogues": len(tune_d),
             "confirm_lines": len(conf), "confirm_dialogues": int(conf["Dialogue_ID"].nunique()),
             "pool_mix": pct(pool), "tune_mix": pct(tune), "confirm_mix": pct(conf),
             "tune_dialogue_ids": [int(d) for d in tune_d],
             "confirm_dialogue_ids": sorted(int(d) for d in conf["Dialogue_ID"].unique())}
    SPLIT_STATS.write_text(json.dumps(stats, indent=1))
    print(json.dumps({k: v for k, v in stats.items() if "ids" not in k}, indent=1))


# ============================================================ G3: MiniLM + logistic regression on GoEmotions
def balanced_acc(gold_neutral: np.ndarray, pred_neutral: np.ndarray) -> float:
    r_neu = np.mean(pred_neutral[gold_neutral]) if gold_neutral.any() else 0.0
    r_emo = np.mean(~pred_neutral[~gold_neutral]) if (~gold_neutral).any() else 0.0
    return float((r_neu + r_emo) / 2)


def g3():
    import requests
    from sentence_transformers import SentenceTransformer
    from sklearn.linear_model import LogisticRegression
    GOEMO.mkdir(parents=True, exist_ok=True)
    for f in ("train.tsv", "dev.tsv", "emotions.txt"):
        if not (GOEMO / f).exists():
            (GOEMO / f).write_bytes(requests.get(GOEMO_URL.format(f), timeout=120).content)
    emos = (GOEMO / "emotions.txt").read_text().split()
    neu = emos.index("neutral")

    def load(f):
        d = pd.read_csv(GOEMO / f, sep="\t", header=None, names=["text", "labels", "id"], quoting=3)
        labs = d["labels"].astype(str).str.split(",").map(lambda xs: {int(x) for x in xs})
        d = d[labs.map(lambda s: s == {neu} or neu not in s)].copy()  # drop the few neutral+emotion mixes
        d["emotional"] = labs.loc[d.index].map(lambda s: int(s != {neu}))
        return d

    tr, gdev = load("train.tsv"), load("dev.tsv")
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    cache = GOEMO / "train_minilm.npy"
    if cache.exists() and len(np.load(cache)) == len(tr):
        Xtr = np.load(cache)
    else:
        Xtr = model.encode(tr["text"].tolist(), batch_size=256, normalize_embeddings=True, show_progress_bar=True)
        np.save(cache, Xtr)
    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000, random_state=SEED).fit(Xtr, tr["emotional"])
    Xgd = model.encode(gdev["text"].tolist(), batch_size=256, normalize_embeddings=True)
    pgd = clf.predict_proba(Xgd)[:, 1]
    ge_ba = balanced_acc(gdev["emotional"].to_numpy() == 0, pgd < 0.5)
    rows = []
    for name in SETS:
        df = load_set(name)
        p = clf.predict_proba(model.encode([u.strip() for u in df["Utterance"]], normalize_embeddings=True))[:, 1]
        rows.append(pd.DataFrame({"record_id": df["record_id"], "set": name, "p_emotional": p,
                                  "gold": df["Emotion"]}))
    sc = pd.concat(rows, ignore_index=True)
    tune = sc[sc["set"] == "tune"]
    gn = (tune["gold"] == "neutral").to_numpy()
    cands = np.unique(np.round(tune["p_emotional"].to_numpy(), 4))
    bas = [balanced_acc(gn, tune["p_emotional"].to_numpy() < t) for t in cands]
    thr = float(cands[int(np.argmax(bas))])
    sc["g3_neutral"] = (sc["p_emotional"] < thr).astype(int)
    OUT.mkdir(parents=True, exist_ok=True)
    sc.drop(columns=["gold"]).to_csv(G3_SCORES, index=False)
    s = sc[sc["set"] == "sample"]
    meta = {"model": "sentence-transformers/all-MiniLM-L6-v2", "classifier": "LogisticRegression(C=1, class_weight=balanced)",
            "train": "GoEmotions train, neutral-only vs any non-neutral label (mixed rows dropped)",
            "train_rows": len(tr), "train_emotional_share": round(float(tr["emotional"].mean()), 4),
            "goemotions_dev_balanced_acc_at_0.5": round(ge_ba, 4),
            "threshold": thr, "threshold_rule": "max balanced accuracy on the tune set",
            "tune_balanced_acc": round(max(bas), 4),
            "sample_balanced_acc": round(balanced_acc((s["gold"] == "neutral").to_numpy(), s["g3_neutral"].to_numpy() == 1), 4)}
    G3_META.write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


# ============================================================ prompts
G2_SYSTEM = "You annotate emotion in TV-show dialogue. Output JSON only, no prose."
G2_USER = """Decide whether this line of dialogue expresses an emotion.

Answer "emotional" if the speaker shows anger, disgust, fear, joy, sadness or surprise in this line.
Answer "neutral" if the speaker shows none of these, for example when just stating, asking or replying.

{context_block}Utterance: "{utterance}"

Return JSON only: {{"label": "neutral"}} or {{"label": "emotional"}}"""


def g2_context_block(ctx: str) -> str:
    return f"Previous lines of the same dialogue (for context only; judge the utterance):\n{ctx or '(none, this is the first line)'}\n\n"


def s0_system(single_sys: str) -> str:
    """The single prompt's system text, limited to the 6 emotions."""
    old_list = "anger, disgust, fear, joy, neutral, sadness, surprise"
    old_rules = ('- If the utterance does not clearly express a specific emotion, or if you are uncertain between multiple '
                 'emotions, classify it as "neutral"\n- Only assign a non-neutral label when there is clear evidence in the utterance')
    assert single_sys.count(old_list) == 1 and single_sys.count(old_rules) == 1
    return single_sys.replace(old_list, ", ".join(EMOTIONS6)).replace(
        old_rules, "- An earlier step has already judged this utterance to be emotional. Do not answer neutral; "
                   "choose the emotion from the list that fits best")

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

STAGE2_CONSTRAINT = """LABEL CONSTRAINT:
An earlier step has already judged this line to be emotional. meld_label must be one of: \
anger, disgust, fear, joy, sadness, surprise. Do not answer neutral.

"""


def stage2_template(prompts) -> str:
    t = prompts[AGENT]["user"]
    a, b = t.index("NEUTRAL GATE (apply last"), t.index("Return JSON only:")
    t = t[:a] + STAGE2_CONSTRAINT + t[b:]
    old = "<anger|disgust|fear|joy|neutral|sadness|surprise>"
    assert t.count(old) == 1
    return t.replace(old, "<anger|disgust|fear|joy|sadness|surprise>")


def stage2_card_block(ids, cards) -> str:
    lines = ["BACKGROUND CARDS (from research on how people appraise events; use a card only if it fits this line):"]
    lines += [f"- [{c}] Situation: {cards[c]['cue']} -> suggests: {cards[c]['suggests']}" for c in ids]
    return "\n".join(lines)


def reask_text(allowed: list[str], fmt: str) -> str:
    return (f"Your answer did not contain a valid label. The label must be exactly one of: {', '.join(allowed)}. "
            f"Answer again in the same format. {fmt}")


# ============================================================ run
def run(a):
    df = load_set(a.set)
    if a.rids_file:
        keep = {l.strip() for l in Path(a.rids_file).read_text().splitlines() if l.strip()}
        df_idx = [i for i in range(len(df)) if df.at[i, "record_id"] in keep]
    else:
        df_idx = list(range(len(df)))
    out_dir = Path(a.out_dir) if a.out_dir else OUT
    if a.gate:  # stage 2 only on lines the gate calls emotional (deployment mode)
        g = gate_decisions(a.gate, a.model_key, a.set, out_dir)
        df_idx = [i for i in df_idx if g.get(df.at[i, "record_id"]) == 0]
    m = MODELS[a.model_key]
    spent = pilot_spend()
    cap = min(a.budget, TOTAL_CAP_USD - spent)
    if cap <= 0:
        sys.exit(f"pilot cap ${TOTAL_CAP_USD:.2f} reached (logged ${spent:.4f})")
    print(f"[pilot] logged so far ${spent:.4f}; this run may spend ${cap:.4f}")
    budget = BudgetGuard(cap)
    budget.start()
    llm = LLM(m["model"], m["provider"], MAX_TOKENS[a.cond], reasoning=m["reasoning"], temperature=0.0, budget=budget)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"_{a.gate}" if a.gate else ""
    out = out_dir / f"{a.model_key}_{a.cond}{tag}_{a.set}.csv"
    done = set(pd.read_csv(out)["record_id"]) if out.exists() and out.stat().st_size else set()
    todo = [i for i in df_idx if df.at[i, "record_id"] not in done]
    print(f"[{a.model_key} {a.cond}{tag} {a.set}] {len(done)} done, {len(todo)} to run -> {out}")

    cards = {k: v for k, v in load_cards().items() if k not in STAGE2_EXCLUDE}
    cues = {k: v for k, v in json.loads(CUES1.read_text(encoding="utf-8")).items() if k in cards}
    prompts = load_council_prompts("council_aggregator.txt")
    s2_tmpl = stage2_template(prompts)
    single_sys = notebook_system_prompt("llama3.1_8b_baseline")
    s0_sys = s0_system(single_sys)
    s2n = None
    if a.cond == "s2c":
        f = out_dir / f"{a.model_key}_s2n{tag}_{a.set}.csv"
        s2n = pd.read_csv(f).drop_duplicates("record_id", keep="last").set_index("record_id") if f.exists() else None
    lock, failed = threading.Lock(), []

    def ask(messages, validate, allowed, fmt, usage):
        """One call, plus one re-ask in the same conversation if the label is not allowed."""
        res = llm.chat(messages)
        usage.append(res)
        ok, lab = validate(res.text)
        info = {"first_response": res.text, "first_label": lab, "reasked": 0, "reask_fixed": 0}
        if ok:
            return res, lab, "ok", info
        res2 = llm.chat(messages + [{"role": "assistant", "content": res.text},
                                    {"role": "user", "content": reask_text(allowed, fmt)}])
        usage.append(res2)
        ok2, lab2 = validate(res2.text)
        info.update(reasked=1, reask_fixed=int(ok2))
        return res2, lab2, ("reask_ok" if ok2 else "reask_failed"), info

    def v_single(t):
        lab, _, st = parse_single(t)
        return st in ("ok", "ok_flat"), lab

    def v_s0(t):
        lab, _, st = parse_single(t)
        return st in ("ok", "ok_flat") and lab in EMOTIONS6, lab

    def v_g2(t):
        lab = str(extract_json_payload(t).get("label", "")).strip().lower()
        return lab in ("neutral", "emotional"), lab

    def v_emp6(t):
        o = coerce_agent_output(t, AGENT)
        lab = str(o.get("predicted_emotion") or o.get("meld_label") or "").strip().lower()
        return lab in EMOTIONS6, lab

    def work(i):
        r = df.iloc[i]
        rid, spk, utt = r.record_id, r.Speaker.strip(), r.Utterance.strip()
        row = {"record_id": rid, "Dialogue_ID": r.Dialogue_ID, "Utterance_ID": r.Utterance_ID, "Speaker": spk,
               "Utterance": utt, "gold_emotion": r.Emotion, "set": a.set, "condition": a.cond, "gate": a.gate or "",
               "model_key": a.model_key, "model_name": m["model"], "provider_requested": m["provider"],
               "max_tokens": MAX_TOKENS[a.cond], "temperature": 0.0, "call1_order": "", "select_raw": "",
               "select_status": "", "cards_shown": "", "reused_s2n": 0}
        usage = []
        try:
            if a.cond == "single":
                msgs = [{"role": "user", "content": build_single_prompt("utt", single_sys, rid, spk, utt, "", "")}]
                res, lab, st, info = ask(msgs, v_single, LABELS, "Return JSON only.", usage)
                if st == "reask_failed":
                    lab = parse_single(res.text)[0]  # old fallback: regex label or the unknown token
                pred = lab
            elif a.cond == "s0":
                msgs = [{"role": "user", "content": build_single_prompt("utt", s0_sys, rid, spk, utt, "", "")}]
                res, lab, st, info = ask(msgs, v_s0, EMOTIONS6, "Return JSON only.", usage)
                pred = lab if st != "reask_failed" else "neutral"
            elif a.cond in ("g2", "g2c"):
                cb = g2_context_block(context_for(df, i)) if a.cond == "g2c" else ""
                msgs = [{"role": "system", "content": G2_SYSTEM},
                        {"role": "user", "content": G2_USER.format(context_block=cb, utterance=utt)}]
                res, lab, st, info = ask(msgs, v_g2, ["neutral", "emotional"], 'Return JSON only: {"label": "..."}', usage)
                pred = lab if st != "reask_failed" else "neutral"
            else:
                ctx = context_for(df, i)
                ids = []
                if a.cond == "s2c":
                    order = sorted(cues)
                    random.Random(f"{SEED}-call1-{rid}").shuffle(order)
                    sel = llm.chat([{"role": "system", "content": SELECT_SYSTEM},
                                    {"role": "user", "content": SELECT_USER.format(
                                        speaker=spk, utterance=utt, context=ctx,
                                        cards="\n".join(f"{c}: {cues[c]}" for c in order))}])
                    usage.append(sel)
                    ids, sst = parse_selection(sel.text, set(cards))
                    row.update(call1_order=json.dumps(order), select_raw=sel.text, select_status=sst)
                row["cards_shown"] = json.dumps(ids)
                if a.cond == "s2c" and not ids:
                    if s2n is None or rid not in s2n.index:
                        raise CallFailed("a 'none' line reuses the s2n row; run s2n first")
                    q = s2n.loc[rid]
                    for k in ("agent_prompt", "raw_response", "first_response", "first_label", "reasked", "reask_fixed",
                              "predicted_emotion", "parse_status", "finish_reason", "provider"):
                        row[k] = q[k]
                    row["reused_s2n"] = 1
                    raise StopIteration
                user = s2_tmpl.format(speaker=spk, utterance=utt, context=ctx)
                if ids:
                    anchor = "\n\nANALYSIS STEPS:"
                    user = user.replace(anchor, f"\n\n{stage2_card_block(ids, cards)}{anchor}")
                msgs = [{"role": "system", "content": prompts[AGENT]["system"]}, {"role": "user", "content": user}]
                res, lab, st, info = ask(msgs, v_emp6, EMOTIONS6, "Return JSON only.", usage)
                pred = lab if st != "reask_failed" else "neutral"
                row["agent_prompt"] = user
            row.update(raw_response=res.text, predicted_emotion=pred, parse_status=st,
                       finish_reason=res.finish_reason, provider=res.provider, **info)
            if a.cond != "s2c" and a.cond not in ("s2n",):
                row["agent_prompt"] = msgs[-1]["content"]
        except StopIteration:
            pass
        except CallFailed as e:
            failed.append(rid)
            print(f"  FAILED {rid}: {e}")
            return
        row["n_calls"] = len(usage)
        row["prompt_tokens"] = sum(u.prompt_tokens for u in usage)
        row["completion_tokens"] = sum(u.completion_tokens for u in usage)
        row["cost_usd"] = sum(u.cost for u in usage)
        row["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
        with lock:
            pd.DataFrame([row]).reindex(columns=ROW_COLS).to_csv(out, mode="a", header=not out.exists() or out.stat().st_size == 0,
                                                                 index=False)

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
    if out.exists():
        d = pd.read_csv(out)
        print(f"[{out.stem}] {len(d)} rows | session ${budget.spent:.4f} | logged ${d['cost_usd'].sum():.4f} | failed {len(failed)} "
              f"| reasked {int(d['reasked'].sum())} (fixed {int(d['reask_fixed'].sum())}) | parse {d['parse_status'].value_counts().to_dict()}")


def pilot_spend() -> float:
    tot = 0.0
    for f in OUT.rglob("*.csv"):
        d = pd.read_csv(f, usecols=lambda c: c == "cost_usd")
        if "cost_usd" in d:
            tot += float(d["cost_usd"].sum())
    return tot


def gate_decisions(gate: str, model_key: str, set_name: str, out_dir: Path) -> dict:
    """record_id -> 1 if the gate says neutral, 0 if emotional."""
    if gate == "G3":
        s = pd.read_csv(G3_SCORES)
        s = s[s["set"] == set_name]
        return dict(zip(s["record_id"], s["g3_neutral"]))
    if gate == "G4":
        votes = [gate_decisions(g, model_key, set_name, out_dir) for g in ("G1", "G2", "G3")]
        return {r: int(sum(v[r] for v in votes) >= 2) for r in votes[0]}
    f = out_dir / f"{model_key}_{ {'G1': 'single', 'G2': 'g2', 'G2c': 'g2c'}[gate] }_{set_name}.csv"
    d = pd.read_csv(f).drop_duplicates("record_id", keep="last")
    return dict(zip(d["record_id"], (d["predicted_emotion"].astype(str).str.lower() == "neutral").astype(int)))


# ============================================================ eval
def evaluate(a):
    sys.path.insert(0, str(ROOT / "analysis"))
    from common import Bootstrapper, md_table, mf1, wf1, write_md
    out_dir = Path(a.out_dir) if a.out_dir else OUT
    df = load_set(a.set)
    rids, gold = df["record_id"].tolist(), df["Emotion"].to_numpy()
    gn = gold == "neutral"
    boot = Bootstrapper(df["Dialogue_ID"].to_numpy(), a.n_boot, seed=SEED)
    sec = [f"# Neutral-gate pilot -- dev `{a.set}` set ({len(df)} lines, {df['Dialogue_ID'].nunique()} dialogues)", "",
           f"Paired dialogue bootstrap, {a.n_boot} resamples, seed {SEED}. Test data never read.",
           "Main scoring: a label still invalid after the one re-ask gets the old fallback (single: regex/unknown; "
           "empathy and g2: neutral). 'strict' counts it wrong.", ""]
    if G3_META.exists():
        sec += ["G3: " + json.dumps(json.loads(G3_META.read_text())), ""]

    def load(stem):
        f = out_dir / f"{stem}_{a.set}.csv"
        if not f.exists():
            return None
        d = pd.read_csv(f).drop_duplicates("record_id", keep="last").set_index("record_id")
        return d if set(rids) <= set(d.index) else None

    locked = {}
    for mk in MODELS:
        single = load(f"{mk}_single")
        if single is None:
            continue
        sec += [f"## {mk}", ""]
        have = {"G1": True, "G2": load(f"{mk}_g2") is not None, "G2c": load(f"{mk}_g2c") is not None,
                "G3": G3_SCORES.exists()}
        have["G4"] = have["G1"] and have["G2"] and have["G3"]
        gates = {g: gate_decisions(g, mk, a.set, out_dir) for g in GATES if have[g]}
        grow = []
        for g, dec in gates.items():
            pn = np.array([dec[r] == 1 for r in rids])
            lo, hi = boot.ci(lambda ix: balanced_acc(gn[ix], pn[ix]))
            grow.append({"gate": g, "balanced acc": balanced_acc(gn, pn), "BA CI": f"[{lo:.3f}, {hi:.3f}]",
                         "neutral recall": float(pn[gn].mean()), "emotional recall": float((~pn[~gn]).mean()),
                         "pred neutral": float(pn.mean())})
        sec += ["Gates (neutral vs emotional; gold neutral share %.3f):" % gn.mean(), "", md_table(pd.DataFrame(grow), ".3f"), ""]

        systems = {"single": single}
        sp = single["predicted_emotion"].astype(str).str.lower()
        preds = {"single": sp.loc[rids].to_numpy()}
        strict = {"single": np.where(single.loc[rids, "parse_status"] != "reask_failed", preds["single"], "__invalid__")}
        for cond in STAGE2:
            for g in gates:
                stage = load(f"{mk}_{cond}_{g}") if a.set == "confirm" else load(f"{mk}_{cond}")
                if stage is None and a.set == "confirm":
                    continue
                if stage is None:
                    continue
                dec = gates[g]
                p, s = [], []
                for r in rids:
                    if dec[r] == 1:
                        p.append("neutral"); s.append("neutral")
                    else:
                        lab = str(stage.loc[r, "predicted_emotion"]).lower()
                        p.append(lab); s.append(lab if stage.loc[r, "parse_status"] != "reask_failed" else "__invalid__")
                name = f"{g} -> {STAGE2[cond]}"
                preds[name], strict[name], systems[name] = np.array(p), np.array(s), stage
        rows = []
        q = preds["single"]
        for name, p in preds.items():
            r = {"system": name, "WF1": wf1(gold, p), "MF1": mf1(gold, p),
                 "WF1 strict": wf1(gold, strict[name]), "MF1 strict": mf1(gold, strict[name]),
                 "pred neutral": float(np.mean(p == "neutral"))}
            if name != "single":
                for mn, f in (("WF1", wf1), ("MF1", mf1)):
                    pt = f(gold, p) - f(gold, q)
                    lo, hi, pv, _ = boot.test(lambda ix: f(gold[ix], p[ix]) - f(gold[ix], q[ix]), pt)
                    r[f"d{mn} vs single"], r[f"d{mn} CI"], r[f"d{mn} p"] = pt, f"[{lo:+.3f}, {hi:+.3f}]", pv
                r["wrong->right"] = int(((q != gold) & (p == gold)).sum())
                r["right->wrong"] = int(((q == gold) & (p != gold)).sum())
            rows.append(r)
        sec += ["Systems (two-stage = gate neutral -> neutral, else the stage-2 label; S0 = single prompt limited to 6 "
                "emotions, S1 = Empathy no cards, S2 = Empathy + agent-chosen cards):", "", md_table(pd.DataFrame(rows), ".3f"), ""]
        cand = [r for r in rows if r["system"] != "single"]
        if cand:
            best = max(cand, key=lambda r: r["WF1"])
            g, st = best["system"].split(" -> ")
            locked[mk] = {"gate": g, "stage2": st, "stage2_cond": {v: k for k, v in STAGE2.items()}[st],
                          "sample_WF1": round(best["WF1"], 4), "sample_MF1": round(best["MF1"], 4),
                          "single_WF1": round(rows[0]["WF1"], 4), "single_MF1": round(rows[0]["MF1"], 4),
                          "dWF1_CI": best["dWF1 CI"], "dMF1_CI": best["dMF1 CI"]}
            sec += [f"**Locked for {mk}: {g} -> {st}** (highest WF1 of {len(cand)} gate x stage-2 pairs on this set: "
                    f"{best['WF1']:.3f} vs single {rows[0]['WF1']:.3f}; dWF1 {best['dWF1 CI']}). Chosen on the same 304 "
                    "lines it is scored on, so this number is optimistic; the confirmation set is the real test.", ""]
        rk = []
        for stem in ("single", "g2", "g2c", *STAGE2, *(f"{c}_{g}" for c in STAGE2 for g in GATES)):
            d = load(f"{mk}_{stem}")
            if d is None:
                continue
            calls = d[d.get("reused_s2n", 0) != 1] if "reused_s2n" in d else d
            rk.append({"run": stem, "lines": len(d), "answered (not reused)": len(calls), "re-asked": int(calls["reasked"].sum()),
                       "re-ask fixed": int(calls["reask_fixed"].sum()), "still invalid": int((calls["parse_status"] == "reask_failed").sum()),
                       "none picked": (float((d["cards_shown"] == "[]").mean()) if "s2c" in stem else np.nan),
                       "cost $": float(d["cost_usd"].sum())})
        sec += ["Re-asks (label outside the allowed list or unparseable, re-asked once):", "", md_table(pd.DataFrame(rk), ".3f"), ""]
        s2c = load(f"{mk}_s2c")
        if s2c is not None:
            cards = {k: v for k, v in load_cards().items() if k not in STAGE2_EXCLUDE}
            pick = [{"card": c, "suggests": cards[c]["suggests"],
                     "picked share": float(s2c["cards_shown"].map(lambda x: c in json.loads(x)).mean())} for c in cards]
            sec += ["Stage-2 card picks (share of lines):", "", md_table(pd.DataFrame(pick), ".3f"), ""]
    sec += [f"Total logged spend for this pilot incl. smoke tests: ${pilot_spend():.4f} (cap ${TOTAL_CAP_USD:.2f})."]
    path = write_md("gate_pilot" if a.set == "sample" else f"gate_pilot_{a.set}", sec)
    if a.set == "sample" and locked:
        (ROOT / "analysis" / "results" / "gate_pilot_locked.json").write_text(json.dumps(locked, indent=1))
    print("\n".join(sec))
    print(f"\nwrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("split")
    sp.add_parser("g3")
    r = sp.add_parser("run")
    r.add_argument("--model-key", required=True, choices=list(MODELS))
    r.add_argument("--cond", required=True, choices=list(MAX_TOKENS))
    r.add_argument("--set", default="sample", choices=["sample", "confirm"])
    r.add_argument("--gate", choices=GATES, help="stage 2 only on the lines this gate calls emotional")
    r.add_argument("--rids-file")
    r.add_argument("--out-dir")
    r.add_argument("--concurrency", type=int, default=8)
    r.add_argument("--budget", type=float, required=True)
    e = sp.add_parser("eval")
    e.add_argument("--set", default="sample", choices=["sample", "confirm"])
    e.add_argument("--out-dir")
    e.add_argument("--n-boot", type=int, default=5000)
    a = ap.parse_args()
    {"split": split, "g3": g3, "run": lambda: run(a), "eval": lambda: evaluate(a)}[a.cmd]() if a.cmd in ("split", "g3") \
        else {"run": run, "eval": evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
