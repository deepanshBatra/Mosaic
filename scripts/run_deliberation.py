"""
run_deliberation.py -- agent-level deliberation pilot (MELD dev sample 304 + tune 402 = 706 lines;
confirmation set and test never read). No cards. Temperature 0, one re-ask for invalid labels.

Step 1  single_ctx: the 7-label single prompt + previous <=3 lines of the same dialogue (both models, all lines).
Step 2  Gate = Qwen G2 for everything; gate-neutral lines are neutral. On gate-emotional lines three S0 agents
        (6 emotions), each with a different view:
          Text     line only            (= slim N1, reused)
          Context  line + previous 3    (= slim N2, reused)
          Speaker  line + speaker bio   (cond `speaker`; bios from logs/speaker_bio_cards.txt, built from TRAIN only)
        Team Q: Text/Context/Speaker all Qwen.  Team M: Text + Speaker Llama, Context Qwen.
Step 3  On gate-emotional lines where a team disagrees:
          VOTE       majority of first answers (3-way tie -> Context)
          TALK       one round: each agent, in its own conversation (own view), sees the other two labels +
                     one-sentence reasons in shuffled order and returns a final label + reason; then a Qwen
                     aggregator sees the line and ONLY the revised labels + reasons and picks one of 6.
          TALK-VOTE  majority of revised answers
          TURNS      agents revise in order Text, Speaker, Context, each seeing first answers + earlier revisions;
                     aggregator sees the final labels + reasons
          JUDGE      no revisions; aggregator sees the first labels + reasons (shuffled)
        An agent whose first label stayed invalid after the re-ask is left out of the discussion and votes
        (every condition). Vote ties -> Context, then Text, then Speaker.

Subcommands
  run --model-key K --cond single_ctx|speaker --set sample|tune --budget USD
  deliberate --cond talk|turns|judge --team Q|M --set sample|tune [--limit N] [--out-dir D] --budget USD
  report12        steps 1-2 (no API calls)        report   full report -> analysis/results/deliberation_pilot.md
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from openrouter_client import LLM, BudgetExceeded, BudgetGuard, CallFailed  # noqa: E402
from run_pipeline import (BIO_CARD_PATH, LABELS, USER_PROMPT_E1, load_bio_cards, notebook_system_prompt,  # noqa: E402
                          parse_single)
from run_empathy_pilot import MODELS  # noqa: E402
import run_neutral_gate as NG  # noqa: E402
import run_slim_agents as SL  # noqa: E402

ROOT = NG.ROOT
OUT = ROOT / "logs" / "deliberation"
TOTAL_CAP_USD = 1.00  # whole pilot, smoke tests included
SEED = NG.SEED
E6 = NG.EMOTIONS6
SETS = ["sample", "tune"]
QWEN, LLAMA = "qwen3_14b_nothink", "llama31_8b"
TEAMS = {"Q": {"text": QWEN, "context": QWEN, "speaker": QWEN},
         "M": {"text": LLAMA, "context": QWEN, "speaker": LLAMA}}
AGENTS = ["text", "context", "speaker"]
AGENT_COND = {"text": "n1", "context": "n2", "speaker": "speaker"}
MAX_TOKENS = 200

# ============================================================ shared
def spend() -> float:
    tot = 0.0
    for f in OUT.rglob("*.csv"):
        d = pd.read_csv(f, usecols=lambda c: c == "cost_usd")
        tot += float(d["cost_usd"].sum()) if "cost_usd" in d else 0.0
    return tot


def guard(budget: float) -> BudgetGuard:
    cap = min(budget, TOTAL_CAP_USD - spend())
    if cap <= 0:
        sys.exit(f"pilot cap ${TOTAL_CAP_USD:.2f} reached (logged ${spend():.4f})")
    print(f"[pilot] logged so far ${spend():.4f}; this run may spend ${cap:.4f}")
    g = BudgetGuard(cap)
    g.start()
    return g


def llm_for(mk: str, budget: BudgetGuard) -> LLM:
    m = MODELS[mk]
    return LLM(m["model"], m["provider"], MAX_TOKENS, reasoning=m["reasoning"], temperature=0.0, budget=budget)


def ask(llm, msgs, validate, allowed, usage):
    """One call + one re-ask in the same conversation if the label is not allowed."""
    res = llm.chat(msgs)
    usage.append(res)
    ok, lab = validate(res.text)
    info = {"first_response": res.text, "first_label": lab, "reasked": 0, "reask_fixed": 0}
    if ok:
        return res, lab, "ok", info
    res2 = llm.chat(msgs + [{"role": "assistant", "content": res.text},
                            {"role": "user", "content": NG.reask_text(allowed, "Return JSON only.")}])
    usage.append(res2)
    ok2, lab2 = validate(res2.text)
    info.update(reasked=1, reask_fixed=int(ok2))
    return res2, lab2, ("reask_ok" if ok2 else "reask_failed"), info


def v_labels(allowed):
    def v(t):
        lab, _, st = parse_single(t)
        return st in ("ok", "ok_flat") and lab in allowed, lab
    return v


def reason_of(text: str) -> str:
    return " ".join(str(parse_single(text)[1] or "").split()) or "(no reason given)"


def read(p: Path):
    return SL.read_log(p)


def gate_log(set_name: str):
    return read(SL.log_path(QWEN, "g2", set_name))


def agent_log(mk: str, agent: str, set_name: str):
    c = AGENT_COND[agent]
    return read(OUT / f"{mk}_speaker_{set_name}.csv") if c == "speaker" else read(SL.log_path(mk, c, set_name))


def gate_emotional(set_name: str) -> list[str]:
    g = gate_log(set_name)
    df = NG.load_set(set_name)
    return [r for r in df["record_id"] if str(g.loc[r, "predicted_emotion"]).lower() == "emotional"]


def speaker_block(name: str, bios: dict) -> str:
    bio = bios.get(name.strip().lower(), "") or "no information about this speaker"
    return f"About the speaker ({name.strip() or 'Unknown'}): {bio}\n\n"


# ============================================================ step 1 + speaker agent
def run(a):
    df = NG.load_set(a.set)
    idx = list(range(len(df)))
    if a.cond == "speaker":
        keep = set(gate_emotional(a.set))
        idx = [i for i in idx if df.at[i, "record_id"] in keep]
    if a.limit:
        idx = idx[:a.limit]
    out_dir = Path(a.out_dir) if a.out_dir else OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{a.model_key}_{a.cond}_{a.set}.csv"
    budget = guard(a.budget)
    llm = llm_for(a.model_key, budget)
    single_sys = notebook_system_prompt("llama3.1_8b_baseline")
    s0_sys = NG.s0_system(single_sys)
    bios = load_bio_cards(BIO_CARD_PATH)
    done = set(read(out).index) if out.exists() else set()
    todo = [i for i in idx if df.at[i, "record_id"] not in done]
    print(f"[{a.model_key} {a.cond} {a.set}] {len(done)} done, {len(todo)} to run -> {out}")
    lock, failed = threading.Lock(), []

    def work(i):
        r = df.iloc[i]
        rid, spk, utt = r.record_id, r.Speaker.strip(), r.Utterance.strip()
        if a.cond == "single_ctx":
            prompt = f"{single_sys}\nUser: {SL.ctx_block(NG.context_for(df, i))}{USER_PROMPT_E1.format(utterances=utt)}\nAssistant: "
            allowed = LABELS
        else:
            prompt = f"{s0_sys}\nUser: {speaker_block(spk, bios)}{USER_PROMPT_E1.format(utterances=utt)}\nAssistant: "
            allowed = E6
        usage = []
        try:
            res, lab, st, info = ask(llm, [{"role": "user", "content": prompt}], v_labels(allowed), allowed, usage)
        except CallFailed as e:
            failed.append(rid)
            print(f"  FAILED {rid}: {e}")
            return
        if st == "reask_failed":
            lab = parse_single(res.text)[0] if a.cond == "single_ctx" else "neutral"
        row = {"record_id": rid, "Dialogue_ID": r.Dialogue_ID, "Utterance_ID": r.Utterance_ID, "Speaker": spk,
               "Utterance": utt, "gold_emotion": r.Emotion, "set": a.set, "condition": a.cond, "model_key": a.model_key,
               "model_name": MODELS[a.model_key]["model"], "provider_requested": MODELS[a.model_key]["provider"],
               "max_tokens": MAX_TOKENS, "temperature": 0.0,
               "has_bio": int(spk.lower() in bios) if a.cond == "speaker" else "",
               "agent_prompt": prompt, "raw_response": res.text, "predicted_emotion": lab, "parse_status": st,
               "finish_reason": res.finish_reason, "provider": res.provider, **info, "n_calls": len(usage),
               "prompt_tokens": sum(u.prompt_tokens for u in usage), "completion_tokens": sum(u.completion_tokens for u in usage),
               "cost_usd": sum(u.cost for u in usage), "timestamp_utc": datetime.now(timezone.utc).isoformat()}
        with lock:
            pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists() or out.stat().st_size == 0, index=False)

    pool(work, todo, budget)
    d = pd.read_csv(out)
    print(f"[{out.stem}] {len(d)} rows | session ${budget.spent:.4f} | failed {len(failed)} | reasked {int(d['reasked'].sum())} "
          f"(fixed {int(d['reask_fixed'].sum())}) | status {d['parse_status'].value_counts().to_dict()}")


def pool(fn, items, budget, workers=8):
    n = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(fn, it) for it in items]
        try:
            for f in as_completed(futs):
                f.result()
                n += 1
                if n % 100 == 0:
                    print(f"  {n}/{len(items)} spent ${budget.spent:.4f}")
        except BudgetExceeded as e:
            print(f"BUDGET STOP: {e}")
            for f in futs:
                f.cancel()


# ============================================================ team tables (no API calls)
TIE_ORDER = ["context", "text", "speaker"]  # tie-break: Context, then Text, then Speaker (only valid agents count)


def team_table(team: str, set_name: str) -> pd.DataFrame:
    """One row per gate-emotional line: each agent's first label, reason, prompt, raw answer and validity.
    An agent whose first label was still invalid after the re-ask is left out of the discussion and the votes."""
    df = NG.load_set(set_name).set_index("record_id")
    rows = []
    logs = {ag: agent_log(TEAMS[team][ag], ag, set_name) for ag in AGENTS}
    for rid in gate_emotional(set_name):
        r = {"record_id": rid, "set": set_name, "Dialogue_ID": df.at[rid, "Dialogue_ID"], "gold": df.at[rid, "Emotion"],
             "Speaker": df.at[rid, "Speaker"], "Utterance": df.at[rid, "Utterance"]}
        for ag in AGENTS:
            q = logs[ag].loc[rid]
            r[f"{ag}_label"] = str(q["predicted_emotion"]).lower()
            r[f"{ag}_reason"] = reason_of(q["raw_response"])
            r[f"{ag}_prompt"] = q["agent_prompt"]
            r[f"{ag}_raw"] = q["raw_response"]
            r[f"{ag}_valid"] = int(q["parse_status"] != "reask_failed" and r[f"{ag}_label"] in E6)
        valid = [ag for ag in AGENTS if r[f"{ag}_valid"]]
        r["valid_agents"] = ",".join(valid)
        r["n_valid"] = len(valid)
        r["disagree"] = int(len({r[f"{ag}_label"] for ag in valid}) > 1)
        r["vote"] = majority({ag: r[f"{ag}_label"] for ag in valid})
        rows.append(r)
    return pd.DataFrame(rows)


def majority(labels: dict) -> str:
    """Majority of the given agents' labels; a tie goes to Context, then Text, then Speaker. No agents -> neutral."""
    if not labels:
        return "neutral"
    top = Counter(labels.values()).most_common()
    best = [lab for lab, c in top if c == top[0][1]]
    if len(best) == 1:
        return best[0]
    return next(labels[ag] for ag in TIE_ORDER if ag in labels and labels[ag] in best)


def swapped(first: dict, final: dict) -> int:
    """1 if two agents exchanged labels (A: x->y and B: y->x, x != y)."""
    ags = list(first)
    return int(any(first[a] != first[b] and final[a] == first[b] and final[b] == first[a]
                   for i, a in enumerate(ags) for b in ags[i + 1:]))


# ============================================================ step 3: TALK / TURNS / JUDGE
TURNS_ORDER = ["text", "speaker", "context"]
TALK_INTRO = {1: "One other analyst labelled the same utterance. They saw different information about it than you did. Their answer:",
              2: "Two other analysts labelled the same utterance. Each of them saw different information about it than you did. "
                 "Their answers, in random order:"}
TURNS_INTRO = {1: "One other analyst labelled the same utterance. They saw different information about it than you did. "
                  "Their answer (and their revised answer, if they have already reconsidered):",
               2: "Two other analysts labelled the same utterance. Each of them saw different information about it than you did. "
                  "Their answers (and revised answers, for those who have already reconsidered):"}
RECONSIDER = ("Reconsider your answer. Keep your label unless another analyst's reason is better supported by the evidence than yours. "
              "The label must be one of: anger, disgust, fear, joy, sadness, surprise.\n"
              'Return JSON only: {"predicted_emotion": "<label>", "reasoning": "<one sentence>"}')
N_WORD = {2: "Two", 3: "Three"}


def agg_prompt(utterance: str, answers: list[tuple[str, str]], after_discussion: bool) -> str:
    head = (f"{N_WORD[len(answers)]} analysts each labelled the emotion of the same line of TV dialogue"
            + (", after one round of discussion." if after_discussion else ", independently."))
    tail = "Their final answers" if after_discussion else "Their answers"
    return (f"{head}\n\nUtterance: \"{utterance}\"\n\n{tail}, in random order:\n"
            + "\n".join(f"- Label: {l} | Reason: {r}" for l, r in answers)
            + "\n\nPick the one emotion that is best supported. The label must be one of: anger, disgust, fear, joy, sadness, surprise.\n"
              'Return JSON only: {"predicted_emotion": "<label>", "reasoning": "<one sentence>"}')


def deliberate(a):
    out_dir = Path(a.out_dir) if a.out_dir else OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{a.cond}_{a.team}_{a.set}.csv"
    tt = team_table(a.team, a.set)
    tt = tt[tt["disagree"] == 1]
    if a.limit:
        tt = tt.sample(n=min(a.limit, len(tt)), random_state=SEED)
    budget = guard(a.budget)
    llms = {mk: llm_for(mk, budget) for mk in set(TEAMS[a.team].values()) | {QWEN}}
    done = set(read(out).index) if out.exists() else set()
    todo = [r for _, r in tt.iterrows() if r["record_id"] not in done]
    print(f"[{a.cond} {a.team} {a.set}] {len(tt)} disagreement lines, {len(done)} done, {len(todo)} to run -> {out}")
    lock, failed = threading.Lock(), []

    def revise(r, ag, msg, usage):
        msgs = [{"role": "user", "content": r[f"{ag}_prompt"]}, {"role": "assistant", "content": r[f"{ag}_raw"]},
                {"role": "user", "content": msg}]
        res, lab, st, info = ask(llms[TEAMS[a.team][ag]], msgs, v_labels(E6), E6, usage)
        if st == "reask_failed":
            lab = r[f"{ag}_label"]  # no valid revision -> keeps its first answer
        return lab, reason_of(res.text), res.text, st, info["reasked"]

    def work(r):
        rid, usage = r["record_id"], []
        valid = [ag for ag in AGENTS if r[f"{ag}_valid"]]
        row = {k: r[k] for k in ("record_id", "set", "Dialogue_ID", "gold", "Speaker", "Utterance", "vote", "valid_agents")}
        row.update(team=a.team, condition=a.cond)
        for ag in AGENTS:
            row.update({f"{ag}_model": TEAMS[a.team][ag], f"{ag}_in": int(ag in valid), f"{ag}_first": r[f"{ag}_label"],
                        f"{ag}_first_reason": r[f"{ag}_reason"], f"{ag}_final": "", f"{ag}_changed": 0})
        try:
            if a.cond == "judge":
                order = valid[:]
                random.Random(f"{SEED}-judge-{a.team}-{rid}").shuffle(order)
                amsg = agg_prompt(r["Utterance"].strip(), [(r[f"{o}_label"], r[f"{o}_reason"]) for o in order], False)
                res, lab, st, info = ask(llms[QWEN], [{"role": "user", "content": amsg}], v_labels(E6), E6, usage)
                row.update(agg_prompt=amsg, agg_raw=res.text, final=lab if st != "reask_failed" else r["vote"],
                           agg_reason=reason_of(res.text), agg_status=st, agg_reasked=info["reasked"])
            else:
                final = {}
                seq = valid if a.cond == "talk" else [ag for ag in TURNS_ORDER if ag in valid]
                for ag in seq:
                    others = [o for o in valid if o != ag]
                    if a.cond == "talk":
                        random.Random(f"{SEED}-talk-{a.team}-{ag}-{rid}").shuffle(others)
                        listing = "\n".join(f"- Label: {r[f'{o}_label']} | Reason: {r[f'{o}_reason']}" for o in others)
                        msg = f"{TALK_INTRO[len(others)]}\n{listing}\n\n{RECONSIDER}"
                    else:  # turns: fixed speaking order; revised answers given before this turn are shown
                        others = [o for o in TURNS_ORDER if o in others]
                        lines = []
                        for o in others:
                            s = f"- First answer: {r[f'{o}_label']} | Reason: {r[f'{o}_reason']}"
                            if o in final:
                                s += f"\n  Revised answer: {final[o][0]} | Reason: {final[o][1]}"
                            lines.append(s)
                        msg = f"{TURNS_INTRO[len(others)]}\n" + "\n".join(lines) + f"\n\n{RECONSIDER}"
                    lab, why, raw, st, rk = revise(r, ag, msg, usage)
                    final[ag] = (lab, why)
                    row.update({f"{ag}_talk_msg": msg, f"{ag}_final": lab, f"{ag}_final_reason": why, f"{ag}_final_raw": raw,
                                f"{ag}_status": st, f"{ag}_reasked": rk, f"{ag}_changed": int(lab != r[f"{ag}_label"])})
                row["revote"] = majority({ag: final[ag][0] for ag in valid})
                row["swap"] = swapped({ag: r[f"{ag}_label"] for ag in valid}, {ag: final[ag][0] for ag in valid})
                order = valid[:]
                random.Random(f"{SEED}-agg-{a.cond}-{a.team}-{rid}").shuffle(order)
                amsg = agg_prompt(r["Utterance"].strip(), [final[o] for o in order], True)
                res, lab, st, info = ask(llms[QWEN], [{"role": "user", "content": amsg}], v_labels(E6), E6, usage)
                row.update(agg_prompt=amsg, agg_raw=res.text, final=lab if st != "reask_failed" else row["revote"],
                           agg_reason=reason_of(res.text), agg_status=st, agg_reasked=info["reasked"])
        except CallFailed as e:
            failed.append(rid)
            print(f"  FAILED {rid}: {e}")
            return
        row.update(n_calls=len(usage), prompt_tokens=sum(u.prompt_tokens for u in usage),
                   completion_tokens=sum(u.completion_tokens for u in usage), cost_usd=sum(u.cost for u in usage),
                   timestamp_utc=datetime.now(timezone.utc).isoformat())
        with lock:
            pd.DataFrame([row]).reindex(columns=DELIB_COLS).to_csv(out, mode="a", header=not out.exists() or out.stat().st_size == 0,
                                                                   index=False)

    pool(work, todo, budget, workers=6)
    if out.exists():
        d = pd.read_csv(out)
        print(f"[{out.stem}] {len(d)} rows | session ${budget.spent:.4f} | logged ${d['cost_usd'].sum():.4f} | failed {len(failed)}")


DELIB_COLS = (["record_id", "set", "Dialogue_ID", "gold", "Speaker", "Utterance", "team", "condition", "valid_agents", "vote"]
              + [f"{ag}_{k}" for ag in AGENTS for k in ("model", "in", "first", "first_reason", "talk_msg", "final", "final_reason",
                                                        "final_raw", "status", "reasked", "changed")]
              + ["revote", "swap", "agg_prompt", "agg_raw", "final", "agg_reason", "agg_status", "agg_reasked", "n_calls",
                 "prompt_tokens", "completion_tokens", "cost_usd", "timestamp_utc"])


# ============================================================ reports
def predictions(kind: str, mk: str, set_name: str) -> pd.Series:
    if kind == "single":
        d = read(SL.log_path(mk, "single", set_name))
    elif kind == "single_ctx":
        d = read(OUT / f"{mk}_single_ctx_{set_name}.csv")
    return d["predicted_emotion"].astype(str).str.lower()


def gated(set_name: str, labels: dict) -> pd.Series:
    """Qwen G2 gate: neutral unless the gate says emotional, then labels[rid]."""
    g = gate_log(set_name)["predicted_emotion"].astype(str).str.lower()
    rids = NG.load_set(set_name)["record_id"]
    return pd.Series([labels[r] if g[r] == "emotional" else "neutral" for r in rids], index=rids)


def collect(with_talk: bool):
    """Per set: gold, dialogue ids, and every system's predictions on all lines."""
    per = {}
    for s in SETS:
        df = NG.load_set(s)
        rids = df["record_id"].tolist()
        P = {"gold": df["Emotion"].to_numpy(), "dlg": (s + "_" + df["Dialogue_ID"].astype(str)).to_numpy(), "rid": np.array(rids)}
        for mk, short in ((LLAMA, "L"), (QWEN, "Q")):
            P[f"{short} single"] = predictions("single", mk, s).loc[rids].to_numpy()
            f = OUT / f"{mk}_single_ctx_{s}.csv"
            if f.exists() and set(rids) <= set(read(f).index):
                P[f"{short} single+ctx"] = predictions("single_ctx", mk, s).loc[rids].to_numpy()
        n2 = read(SL.log_path(QWEN, "n2", s))["predicted_emotion"].astype(str).str.lower()
        P["G2 -> Qwen N2 (Context alone)"] = gated(s, n2.to_dict()).loc[rids].to_numpy()
        P["dis_Q"] = np.zeros(len(rids), bool)
        P["dis_M"] = np.zeros(len(rids), bool)
        for team in TEAMS:
            if not all(agent_log(TEAMS[team][ag], ag, s) is not None for ag in AGENTS):
                continue
            tt = team_table(team, s).set_index("record_id")
            P[f"dis_{team}"] = np.array([r in tt.index and tt.at[r, "disagree"] == 1 for r in rids])
            for ag in AGENTS:
                P[f"{team} {ag}"] = gated(s, tt[f"{ag}_label"].to_dict()).loc[rids].to_numpy()
            P[f"{team} VOTE"] = gated(s, tt["vote"].to_dict()).loc[rids].to_numpy()
            if with_talk:
                dis = tt[tt["disagree"] == 1].index
                for cond, col, name in DELIB_SYSTEMS:
                    tk = read(OUT / f"{cond}_{team}_{s}.csv")
                    if tk is not None and set(dis) <= set(tk.index):
                        lab = tt["vote"].to_dict()  # agreement lines: the shared label of the valid agents (= vote)
                        lab.update({r: str(tk.at[r, col]).lower() for r in dis})
                        P[f"{team} {name}"] = gated(s, lab).loc[rids].to_numpy()
        per[s] = P
    keys = set(per["sample"]) & set(per["tune"])
    per["combined"] = {k: np.concatenate([per["sample"][k], per["tune"][k]]) for k in keys}
    return per


DELIB_SYSTEMS = [("talk", "final", "TALK"), ("talk", "revote", "TALK-VOTE"), ("turns", "final", "TURNS"),
                 ("turns", "revote", "TURNS-VOTE"), ("judge", "final", "JUDGE")]


def sys_table(P, systems, ref, boot, wf1, mf1, mask_name=None):
    gold = P["gold"]
    q = P[ref]
    rows = []
    for name in systems:
        if name not in P:
            continue
        p = P[name]
        r = {"system": name, "WF1": wf1(gold, p), "MF1": mf1(gold, p)}
        for mn in ("dis_Q", "dis_M"):
            m = P[mn]
            r[f"acc on {mn[-1]}-disagreement lines"] = float(np.mean(p[m] == gold[m])) if m.any() else np.nan
        if name != ref:
            for mn, f in (("WF1", wf1), ("MF1", mf1)):
                pt = f(gold, p) - f(gold, q)
                lo, hi, pv, _ = boot.test(lambda ix: f(gold[ix], p[ix]) - f(gold[ix], q[ix]), pt)
                r[f"d{mn} vs {ref}"], r[f"d{mn} CI"], r[f"d{mn} p"] = pt, f"[{lo:+.3f}, {hi:+.3f}]", pv
            if mask_name:
                m = P[mask_name]
                pt = float(np.mean(p[m] == gold[m]) - np.mean(q[m] == gold[m]))
                lo, hi, _, _ = boot.test(lambda ix: (np.mean(p[ix][m[ix]] == gold[ix][m[ix]]) - np.mean(q[ix][m[ix]] == gold[ix][m[ix]]))
                                         if m[ix].any() else 0.0, pt)
                r[f"d acc on {mask_name[-1]}-disagreement"], r["d acc CI"] = pt, f"[{lo:+.3f}, {hi:+.3f}]"
            r["wrong->right"] = int(((q != gold) & (p == gold)).sum())
            r["right->wrong"] = int(((q == gold) & (p != gold)).sum())
        rows.append(r)
    return pd.DataFrame(rows)


def agent_stats(team: str, s_tabs: dict) -> list[dict]:
    rows = []
    for s, tt in s_tabs.items():
        dis = tt[tt["disagree"] == 1]
        r = {"team": team, "set": s, "gate-emotional lines": len(tt), "gold neutral among them": float((tt["gold"] == "neutral").mean()),
             "disagree": float(tt["disagree"].mean()), "disagree lines": len(dis),
             "lines with an agent left out": int((tt["n_valid"] < 3).sum()),
             "3-way split": float((dis.apply(lambda x: len({x[f'{a}_label'] for a in x['valid_agents'].split(',')}) == 3, axis=1)).mean()) if len(dis) else np.nan,
             ">=1 right when disagree": float(dis.apply(lambda x: x["gold"] in {x[f'{a}_label'] for a in x['valid_agents'].split(',')}, axis=1).mean()) if len(dis) else np.nan,
             "VOTE right when disagree": float((dis["vote"] == dis["gold"]).mean()) if len(dis) else np.nan}
        for ag in AGENTS:
            r[f"{ag} acc"] = float((tt[f"{ag}_label"] == tt["gold"]).mean())
            r[f"{ag} acc (gold emotional)"] = float((tt.loc[tt["gold"] != "neutral", f"{ag}_label"] == tt.loc[tt["gold"] != "neutral", "gold"]).mean())
            r[f"{ag} acc when disagree"] = float((dis[f"{ag}_label"] == dis["gold"]).mean()) if len(dis) else np.nan
        rows.append(r)
    return rows


def report(a, with_talk: bool):
    sys.path.insert(0, str(ROOT / "analysis"))
    from common import Bootstrapper, md_table, mf1, wf1, write_md
    per = collect(with_talk)
    sec = ["# Agent-level deliberation pilot (MELD dev: 304-line sample + 402 tuning lines)", "",
           "Confirmation set and test untouched. No cards. Temperature 0, max_tokens 200, one re-ask for invalid labels. "
           f"Paired dialogue bootstrap, {a.n_boot} resamples, seed {SEED}. Gate = Qwen G2 for every agent system: gate-neutral "
           "lines are neutral. Agents (6 emotions, S0 prompt): Text = line only (slim N1), Context = + previous 3 lines (slim N2), "
           "Speaker = + speaker bio from train-built cards ('no information about this speaker' if none). "
           "Team Q = all Qwen; Team M = Text + Speaker on Llama, Context on Qwen. An agent whose first label was still invalid after "
           "the re-ask is left out of the discussion and the votes for that line (every condition); disagreement is judged among "
           "the agents left. Vote ties -> Context, then Text, then Speaker. On agreement lines every team system = the shared label. "
           "TALK: each agent sees the others' first answers (shuffled), revises; Qwen aggregator sees ONLY the revised labels + reasons. "
           "TALK-VOTE: majority of the revised answers. TURNS: agents revise in the order Text, Speaker, Context, each seeing the first "
           "answers plus revisions made before its turn; aggregator sees the final labels + reasons. TURNS-VOTE (extra, no calls): "
           "majority of the TURNS revisions. JUDGE: no revisions; aggregator sees the first labels + reasons (shuffled).", ""]
    # step 1
    sec += ["## Step 1: fairness check", ""]
    step1 = ["L single", "L single+ctx", "Q single", "Q single+ctx", "G2 -> Qwen N2 (Context alone)"]
    for s in ("sample", "tune", "combined"):
        P = per[s]
        boot = Bootstrapper(P["dlg"], a.n_boot, seed=SEED)
        for ref in ("L single", "Q single", "Q single+ctx"):
            sys_ = [x for x in step1 if x.startswith(ref[0]) or x.startswith("G2")]
            sec += [f"### {s} ({len(P['gold'])} lines) -- vs {ref}", "", md_table(sys_table(P, sys_, ref, boot, wf1, mf1), ".3f"), ""]
    comb = per["combined"]
    singles = [k for k in ("L single", "L single+ctx", "Q single", "Q single+ctx") if k in comb]
    best = max(singles, key=lambda k: wf1(comb["gold"], comb[k]))
    sec += [f"**Best single prompt (combined WF1): {best}** = {wf1(comb['gold'], comb[best]):.3f}.", ""]
    # step 2
    sec += ["## Step 2: agents on gate-emotional lines (no extra calls beyond the Speaker agent)", ""]
    rows = []
    for team in TEAMS:
        tabs = {s: team_table(team, s) for s in SETS}
        tabs["combined"] = pd.concat(tabs.values(), ignore_index=True)
        rows += agent_stats(team, tabs)
    sec += [md_table(pd.DataFrame(rows), ".3f"), ""]
    sp = pd.concat([read(OUT / f"{mk}_speaker_{s}.csv").assign(model=mk) for mk in (LLAMA, QWEN) for s in SETS])
    sec += [f"Speaker agent: {int(sp['has_bio'].mean() * 1000) / 10}% of its lines have a bio; re-asked "
            f"{int(sp['reasked'].sum())}, still invalid {int((sp['parse_status'] == 'reask_failed').sum())} (both models).", ""]
    # systems
    sec += ["## Systems on all lines", ""]
    dnames = [n for _, _, n in DELIB_SYSTEMS]
    systems = [best, "G2 -> Qwen N2 (Context alone)"] + [f"{t} {x}" for t in TEAMS for x in ("text", "speaker", "VOTE", *dnames)]
    for s in ("sample", "tune", "combined"):
        P = per[s]
        boot = Bootstrapper(P["dlg"], a.n_boot, seed=SEED)
        for ref in (best, "G2 -> Qwen N2 (Context alone)"):
            sec += [f"### {s} -- vs {ref}", "", md_table(sys_table(P, systems, ref, boot, wf1, mf1), ".3f"), ""]
        if with_talk:
            for t in TEAMS:
                if f"{t} TALK" in P:
                    sec += [f"### {s} -- Team {t}: deliberation vs VOTE (accuracy delta on Team {t} disagreement lines)", "",
                            md_table(sys_table(P, [f"{t} VOTE", *[f"{t} {n}" for n in dnames]], f"{t} VOTE", boot, wf1, mf1,
                                               mask_name=f"dis_{t}"), ".3f"), ""]
    if with_talk:
        sec += ["## Answer changes (TALK and TURNS), swaps, and the aggregator", "",
                "Per agent, over the disagreement lines where it took part. 'swap' = two agents exchanged labels (A: x->y, B: y->x).", ""]
        ch, sw = [], []
        for cond in ("talk", "turns"):
            for t in TEAMS:
                for scope in (*SETS, "combined"):
                    tk = pd.concat([read(OUT / f"{cond}_{t}_{x}.csv") for x in SETS]) if scope == "combined" else read(OUT / f"{cond}_{t}_{scope}.csv")
                    sw.append({"condition": cond.upper(), "team": t, "set": scope, "lines": len(tk), "lines with a swap": int(tk["swap"].sum()),
                               "swap share": float(tk["swap"].mean()),
                               "TURNS order": "text, speaker, context" if cond == "turns" else ""})
                    if scope != "combined":
                        continue
                    for ag in AGENTS:
                        d = tk[tk[f"{ag}_in"] == 1]
                        c = d[d[f"{ag}_changed"] == 1]
                        ch.append({"condition": cond.upper(), "team": t, "agent": ag, "model": d[f"{ag}_model"].iloc[0], "lines": len(d),
                                   "changed": float(d[f"{ag}_changed"].mean()), "changed n": len(c),
                                   "wrong->right": int(((c[f"{ag}_first"] != c["gold"]) & (c[f"{ag}_final"] == c["gold"])).sum()),
                                   "right->wrong": int(((c[f"{ag}_first"] == c["gold"]) & (c[f"{ag}_final"] != c["gold"])).sum()),
                                   "wrong->wrong": int(((c[f"{ag}_first"] != c["gold"]) & (c[f"{ag}_final"] != c["gold"])).sum()),
                                   "revision invalid": int((d[f"{ag}_status"] == "reask_failed").sum())})
                    ch.append({"condition": cond.upper(), "team": t, "agent": "aggregator vs revised vote", "model": QWEN, "lines": len(tk),
                               "changed": float((tk["final"] != tk["revote"]).mean()), "changed n": int((tk["final"] != tk["revote"]).sum()),
                               "wrong->right": int(((tk["revote"] != tk["gold"]) & (tk["final"] == tk["gold"])).sum()),
                               "right->wrong": int(((tk["revote"] == tk["gold"]) & (tk["final"] != tk["gold"])).sum()),
                               "wrong->wrong": int(((tk["revote"] != tk["gold"]) & (tk["final"] != tk["gold"]) & (tk["final"] != tk["revote"])).sum()),
                               "revision invalid": int((tk["agg_status"] == "reask_failed").sum())})
        for t in TEAMS:
            jd = pd.concat([read(OUT / f"judge_{t}_{x}.csv") for x in SETS])
            ch.append({"condition": "JUDGE", "team": t, "agent": "aggregator vs first-answer VOTE", "model": QWEN, "lines": len(jd),
                       "changed": float((jd["final"] != jd["vote"]).mean()), "changed n": int((jd["final"] != jd["vote"]).sum()),
                       "wrong->right": int(((jd["vote"] != jd["gold"]) & (jd["final"] == jd["gold"])).sum()),
                       "right->wrong": int(((jd["vote"] == jd["gold"]) & (jd["final"] != jd["gold"])).sum()),
                       "wrong->wrong": int(((jd["vote"] != jd["gold"]) & (jd["final"] != jd["gold"]) & (jd["final"] != jd["vote"])).sum()),
                       "revision invalid": int((jd["agg_status"] == "reask_failed").sum())})
        sec += [md_table(pd.DataFrame(sw), ".3f"), "", md_table(pd.DataFrame(ch), ".3f"), ""]
    sec += [f"Logged spend for this pilot (new calls only, smoke tests included): ${spend():.4f} (cap ${TOTAL_CAP_USD:.2f})."]
    name = "deliberation_pilot" if with_talk else "deliberation_pilot_step12"
    path = write_md(name, sec)
    print("\n".join(sec))
    print(f"\nwrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--model-key", required=True, choices=list(MODELS))
    r.add_argument("--cond", required=True, choices=["single_ctx", "speaker"])
    r.add_argument("--set", required=True, choices=SETS)
    r.add_argument("--limit", type=int)
    r.add_argument("--out-dir")
    r.add_argument("--budget", type=float, required=True)
    t = sp.add_parser("deliberate")
    t.add_argument("--cond", required=True, choices=["talk", "turns", "judge"])
    t.add_argument("--team", required=True, choices=list(TEAMS))
    t.add_argument("--set", required=True, choices=SETS)
    t.add_argument("--limit", type=int)
    t.add_argument("--out-dir")
    t.add_argument("--budget", type=float, required=True)
    for n in ("report12", "report"):
        e = sp.add_parser(n)
        e.add_argument("--n-boot", type=int, default=5000)
    a = ap.parse_args()
    {"run": run, "deliberate": deliberate, "report12": lambda x: report(x, False), "report": lambda x: report(x, True)}[a.cmd](a)


if __name__ == "__main__":
    main()
