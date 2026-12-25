"""
run_slim_agents.py -- slim-agent pilot (MELD dev `sample` 304 lines + `tune` 402 lines; confirm and test never read).

Base = S0 from run_neutral_gate.py: the single prompt (utterance only) limited to the 6 emotions. Each variant adds
short blocks in front of the unchanged S0 user text; nothing else changes.
  n1  S0
  n2  S0 + previous <=3 lines of the same dialogue
  n3  S0 + agent-chosen Empathy cards (cue + suggests)
  n4  S0 + previous 3 lines + the same chosen cards
  n5  S0 + random cards, as many per line as n3 has (seed 2026)
Card picks: the existing stage-2 call-1 prompt (10 cards, emp-09 excluded, shuffled per line, seed 2026).
  sample -> reused from logs/neutral_gate/<model>_s2c_sample.csv; tune -> cond `pick`.
A line with 0 cards reuses the n1 answer (n3, n5) or the n2 answer (n4): the prompt would be identical.
Also on tune: `single` (gate G1 for Llama) and `g2` (gate G2 for Qwen). On sample those, and n1 (= s0),
are reused from logs/neutral_gate/. Re-ask once on an invalid label, as in run_neutral_gate.py.

Subcommands: run --model-key K --cond C --set sample|tune [--rids-file F] [--out-dir D] --budget USD | eval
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
from run_pipeline import LABELS, USER_PROMPT_E1, build_single_prompt, extract_json_payload, notebook_system_prompt, parse_single  # noqa: E402
from run_empathy_pilot import MODELS, load_cards, parse_selection  # noqa: E402
import run_neutral_gate as NG  # noqa: E402

ROOT = NG.ROOT
OUT = ROOT / "logs" / "slim_agents"
TOTAL_CAP_USD = 0.50  # this pilot only, smoke tests included
SEED = NG.SEED
EMOTIONS6 = NG.EMOTIONS6
LOCKED_GATE = {"llama31_8b": "G1", "qwen3_14b_nothink": "G2"}  # analysis/results/gate_pilot_locked.json
NCONDS = ["n1", "n2", "n3", "n4", "n5"]
NAMES = {"n1": "N1 S0", "n2": "N2 +ctx", "n3": "N3 +cards", "n4": "N4 +ctx+cards", "n5": "N5 +random cards"}
COLS = NG.ROW_COLS + ["reused_from"]


def ctx_block(ctx: str) -> str:
    return f"Previous lines of the same dialogue (for context only; classify the utterance below):\n{ctx or '(none, this is the first line)'}\n\n"


def slim_prompt(s0_sys: str, utt: str, ctx: str | None, ids: list[str], cards: dict) -> str:
    prefix = (ctx_block(ctx) if ctx is not None else "") + (NG.stage2_card_block(ids, cards) + "\n\n" if ids else "")
    return f"{s0_sys}\nUser: {prefix}{USER_PROMPT_E1.format(utterances=utt.strip())}\nAssistant: "


def log_path(mk, cond, set_name, out_dir=OUT) -> Path:
    if set_name == "sample":  # reused from the gate pilot
        if cond in ("single", "g2"):
            return NG.OUT / f"{mk}_{cond}_sample.csv"
        if cond == "n1":
            return NG.OUT / f"{mk}_s0_sample.csv"
        if cond == "pick":
            return NG.OUT / f"{mk}_s2c_sample.csv"
    return out_dir / f"{mk}_{cond}_{set_name}.csv"


def read_log(p: Path) -> pd.DataFrame | None:
    return pd.read_csv(p).drop_duplicates("record_id", keep="last").set_index("record_id") if p.exists() else None


def spend() -> float:
    tot = 0.0
    for f in OUT.rglob("*.csv"):
        d = pd.read_csv(f, usecols=lambda c: c == "cost_usd")
        tot += float(d["cost_usd"].sum()) if "cost_usd" in d else 0.0
    return tot


# ============================================================ run
def run(a):
    df = NG.load_set(a.set)
    idx = list(range(len(df)))
    if a.rids_file:
        keep = {l.strip() for l in Path(a.rids_file).read_text().splitlines() if l.strip()}
        idx = [i for i in idx if df.at[i, "record_id"] in keep]
    out_dir = Path(a.out_dir) if a.out_dir else OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    out = log_path(a.model_key, a.cond, a.set, out_dir)
    if not str(out).startswith(str(out_dir)):
        sys.exit(f"{a.cond} on {a.set} is reused from {out}; nothing to run")
    cap = min(a.budget, TOTAL_CAP_USD - spend())
    if cap <= 0:
        sys.exit("pilot cap reached")
    print(f"[pilot] logged so far ${spend():.4f}; this run may spend ${cap:.4f}")
    budget = BudgetGuard(cap)
    budget.start()
    m = MODELS[a.model_key]
    llm = LLM(m["model"], m["provider"], 200, reasoning=m["reasoning"], temperature=0.0, budget=budget)
    cards = {k: v for k, v in load_cards().items() if k not in NG.STAGE2_EXCLUDE}
    cues = {k: v for k, v in json.loads(NG.CUES1.read_text(encoding="utf-8")).items() if k in cards}
    single_sys = notebook_system_prompt("llama3.1_8b_baseline")
    s0_sys = NG.s0_system(single_sys)
    assert slim_prompt(s0_sys, "x", None, [], cards) == build_single_prompt("utt", s0_sys, "r", "s", "x", "", "")  # n1 == S0
    picks = reuse = None
    if a.cond in ("n3", "n4", "n5"):
        pk = read_log(log_path(a.model_key, "pick", a.set, out_dir))
        if pk is None:
            sys.exit("run `pick` first")
        picks = {r: json.loads(v) for r, v in pk["cards_shown"].items()}
        reuse = read_log(log_path(a.model_key, "n2" if a.cond == "n4" else "n1", a.set, out_dir))
    done = set(read_log(out).index) if out.exists() else set()
    todo = [i for i in idx if df.at[i, "record_id"] not in done]
    print(f"[{a.model_key} {a.cond} {a.set}] {len(done)} done, {len(todo)} to run -> {out}")
    lock, failed = threading.Lock(), []

    def ask(msgs, validate, allowed, usage):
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

    def v_single(t):
        lab, _, st = parse_single(t)
        return st in ("ok", "ok_flat"), lab

    def v_s0(t):
        lab, _, st = parse_single(t)
        return st in ("ok", "ok_flat") and lab in EMOTIONS6, lab

    def v_g2(t):
        lab = str(extract_json_payload(t).get("label", "")).strip().lower()
        return lab in ("neutral", "emotional"), lab

    def work(i):
        r = df.iloc[i]
        rid, spk, utt = r.record_id, r.Speaker.strip(), r.Utterance.strip()
        row = {"record_id": rid, "Dialogue_ID": r.Dialogue_ID, "Utterance_ID": r.Utterance_ID, "Speaker": spk,
               "Utterance": utt, "gold_emotion": r.Emotion, "set": a.set, "condition": a.cond, "gate": "",
               "model_key": a.model_key, "model_name": m["model"], "provider_requested": m["provider"],
               "max_tokens": 200, "temperature": 0.0, "cards_shown": "", "reused_from": ""}
        usage = []
        try:
            if a.cond == "pick":
                order = sorted(cues)
                random.Random(f"{SEED}-call1-{rid}").shuffle(order)  # same shuffle as the gate pilot's s2c
                sel = llm.chat([{"role": "system", "content": NG.SELECT_SYSTEM},
                                {"role": "user", "content": NG.SELECT_USER.format(
                                    speaker=spk, utterance=utt, context=NG.context_for(df, i),
                                    cards="\n".join(f"{c}: {cues[c]}" for c in order))}])
                usage.append(sel)
                ids, sst = parse_selection(sel.text, set(cards))
                row.update(call1_order=json.dumps(order), select_raw=sel.text, select_status=sst, cards_shown=json.dumps(ids),
                           raw_response=sel.text, provider=sel.provider, finish_reason=sel.finish_reason)
            elif a.cond == "single":
                msgs = [{"role": "user", "content": build_single_prompt("utt", single_sys, rid, spk, utt, "", "")}]
                res, lab, st, info = ask(msgs, v_single, LABELS, usage)
                if st == "reask_failed":
                    lab = parse_single(res.text)[0]
                row.update(agent_prompt=msgs[0]["content"], raw_response=res.text, predicted_emotion=lab, parse_status=st,
                           finish_reason=res.finish_reason, provider=res.provider, **info)
            elif a.cond == "g2":
                msgs = [{"role": "system", "content": NG.G2_SYSTEM},
                        {"role": "user", "content": NG.G2_USER.format(context_block="", utterance=utt)}]
                res, lab, st, info = ask(msgs, v_g2, ["neutral", "emotional"], usage)
                row.update(agent_prompt=msgs[1]["content"], raw_response=res.text,
                           predicted_emotion=lab if st != "reask_failed" else "neutral", parse_status=st,
                           finish_reason=res.finish_reason, provider=res.provider, **info)
            else:
                if a.cond == "n5":
                    k = len(picks[rid])
                    ids = random.Random(f"{SEED}-N5-{a.model_key}-{rid}").sample(sorted(cards), k) if k else []
                elif a.cond in ("n3", "n4"):
                    ids = picks[rid]
                else:
                    ids = []
                row["cards_shown"] = json.dumps(ids)
                if a.cond in ("n3", "n4", "n5") and not ids:
                    src = "n2" if a.cond == "n4" else "n1"
                    if reuse is None or rid not in reuse.index:
                        raise CallFailed(f"0-card line reuses {src}; run {src} first")
                    q = reuse.loc[rid]
                    for c in ("agent_prompt", "raw_response", "first_response", "first_label", "reasked", "reask_fixed",
                              "predicted_emotion", "parse_status", "finish_reason", "provider"):
                        row[c] = q[c]
                    row["reused_from"] = src
                else:
                    ctx = NG.context_for(df, i) if a.cond in ("n2", "n4") else None
                    msgs = [{"role": "user", "content": slim_prompt(s0_sys, utt, ctx, ids, cards)}]
                    res, lab, st, info = ask(msgs, v_s0, EMOTIONS6, usage)
                    row.update(agent_prompt=msgs[0]["content"], raw_response=res.text,
                               predicted_emotion=lab if st != "reask_failed" else "neutral", parse_status=st,
                               finish_reason=res.finish_reason, provider=res.provider, **info)
        except CallFailed as e:
            failed.append(rid)
            print(f"  FAILED {rid}: {e}")
            return
        row.update(n_calls=len(usage), prompt_tokens=sum(u.prompt_tokens for u in usage),
                   completion_tokens=sum(u.completion_tokens for u in usage), cost_usd=sum(u.cost for u in usage),
                   timestamp_utc=datetime.now(timezone.utc).isoformat())
        with lock:
            pd.DataFrame([row]).reindex(columns=COLS).to_csv(out, mode="a", header=not out.exists() or out.stat().st_size == 0,
                                                             index=False)

    n = 0
    with ThreadPoolExecutor(max_workers=a.concurrency) as ex:
        futs = [ex.submit(work, i) for i in todo]
        try:
            for f in as_completed(futs):
                f.result()
                n += 1
                if n % 100 == 0:
                    print(f"  {n}/{len(todo)} spent ${budget.spent:.4f}")
        except BudgetExceeded as e:
            print(f"BUDGET STOP: {e}")
            for f in futs:
                f.cancel()
    d = pd.read_csv(out)
    st = d["parse_status"].value_counts().to_dict() if a.cond != "pick" else d["select_status"].value_counts().to_dict()
    print(f"[{out.stem}] {len(d)} rows | session ${budget.spent:.4f} | failed {len(failed)} | reasked {int(d['reasked'].fillna(0).sum())} "
          f"(fixed {int(d['reask_fixed'].fillna(0).sum())}) | status {st}")


# ============================================================ eval
def evaluate(a):
    sys.path.insert(0, str(ROOT / "analysis"))
    from common import Bootstrapper, md_table, mf1, wf1, write_md
    sets = {s: NG.load_set(s) for s in ("sample", "tune")}
    sec = ["# Slim-agent pilot (MELD dev: 304-line sample + 402 tuning lines; confirmation set and test untouched)", "",
           "Base S0 = the single prompt limited to the 6 emotions. N2 adds the previous <=3 lines, N3 agent-chosen Empathy "
           "cards (cue + suggests), N4 both, N5 random cards (same count per line as N3). Gate: Llama G1 (single prompt's "
           "own neutral call), Qwen G2 (neutral/emotional prompt), locked in gate_pilot. After the gate: gate neutral -> "
           "neutral, else the N label. Paired dialogue bootstrap vs the single prompt, %d resamples, seed %d. Temperature 0, "
           "max_tokens 200 for every call. A label still invalid after one re-ask -> neutral (single: old regex fallback)." % (a.n_boot, SEED), ""]
    for mk in MODELS:
        sec += [f"## {mk} (gate {LOCKED_GATE[mk]})", ""]
        per = {}
        for s, df in sets.items():
            logs = {c: read_log(log_path(mk, c, s)) for c in ["single", "g2", *NCONDS]}
            rids = df["record_id"].tolist()
            if any(logs[c] is None or not set(rids) <= set(logs[c].index) for c in ["single", *NCONDS]):
                print(f"  {mk} {s}: missing logs, skipped")
                continue
            if LOCKED_GATE[mk] == "G2" and (logs["g2"] is None or not set(rids) <= set(logs["g2"].index)):
                continue
            g = (logs["single"] if LOCKED_GATE[mk] == "G1" else logs["g2"]).loc[rids, "predicted_emotion"].astype(str).str.lower()
            per[s] = {"gold": df["Emotion"].to_numpy(), "dlg": (s + "_" + df["Dialogue_ID"].astype(str)).to_numpy(),
                      "gate_neutral": (g == "neutral").to_numpy(),
                      "single": logs["single"].loc[rids, "predicted_emotion"].astype(str).str.lower().to_numpy(),
                      **{c: logs[c].loc[rids, "predicted_emotion"].astype(str).str.lower().to_numpy() for c in NCONDS},
                      **{f"{c}_status": logs[c].loc[rids, "parse_status"].to_numpy() for c in ["single", *NCONDS]},
                      **{f"{c}_reused": logs[c].loc[rids, "reused_from"].fillna("").to_numpy() if "reused_from" in logs[c] else np.array([""] * len(rids))
                         for c in NCONDS},
                      "cards": logs["n3"].loc[rids, "cards_shown"].to_numpy()}
        if len(per) == 2:
            per["combined"] = {k: np.concatenate([per["sample"][k], per["tune"][k]]) for k in per["sample"]}
        for s, P in per.items():
            gold, emo = P["gold"], P["gold"] != "neutral"
            boot = Bootstrapper(P["dlg"], a.n_boot, seed=SEED)
            sec += [f"### {mk} -- {s} ({len(gold)} lines, {len(np.unique(P['dlg']))} dialogues, {int(emo.sum())} emotional)", ""]
            q = P["single"]
            rows = [{"system": "single prompt (7 labels)", "acc on emotional lines": float(np.mean(q[emo] == gold[emo])),
                     "WF1": wf1(gold, q), "MF1": mf1(gold, q)}]
            for c in NCONDS:
                p = np.where(P["gate_neutral"], "neutral", P[c])
                r = {"system": f"{LOCKED_GATE[mk]} -> {NAMES[c]}", "acc on emotional lines": float(np.mean(P[c][emo] == gold[emo])),
                     "WF1": wf1(gold, p), "MF1": mf1(gold, p)}
                for name, f in (("WF1", wf1), ("MF1", mf1)):
                    pt = f(gold, p) - f(gold, q)
                    lo, hi, pv, _ = boot.test(lambda ix: f(gold[ix], p[ix]) - f(gold[ix], q[ix]), pt)
                    r[f"d{name}"], r[f"d{name} CI"], r[f"d{name} p"] = pt, f"[{lo:+.3f}, {hi:+.3f}]", pv
                lo, hi = boot.ci(lambda ix: np.mean(P[c][ix][emo[ix]] == gold[ix][emo[ix]]))
                r["acc emo CI"] = f"[{lo:.3f}, {hi:.3f}]"
                r["wrong->right"] = int(((q != gold) & (p == gold)).sum())
                r["right->wrong"] = int(((q == gold) & (p != gold)).sum())
                r["invalid after re-ask"] = int((P[f"{c}_status"] == "reask_failed").sum())
                r["re-asked"] = int(np.isin(P[f"{c}_status"], ["reask_ok", "reask_failed"]).sum())
                r["reused"] = int((P[f"{c}_reused"] != "").sum())
                rows.append(r)
            sec += ["'acc on emotional lines' = the N prompt's own label on gold non-neutral lines (all lines, gate ignored); "
                    "the single prompt may answer neutral there. WF1/MF1 = after the gate.", "",
                    md_table(pd.DataFrame(rows), ".3f"), ""]
            share = [{"emotion": "neutral (fallback)", "true share": 0.0, "single": float(np.mean(q[emo] == "neutral")),
                      **{NAMES[c]: float(np.mean(P[c][emo] == "neutral")) for c in NCONDS}}]
            for e in EMOTIONS6:
                share.append({"emotion": e, "true share": float(np.mean(gold[emo] == e)), "single": float(np.mean(q[emo] == e)),
                              **{NAMES[c]: float(np.mean(P[c][emo] == e)) for c in NCONDS}})
            sec += ["Predicted share vs true share, on gold emotional lines (gate ignored):", "", md_table(pd.DataFrame(share), ".3f"), ""]
            cards = {k: v for k, v in load_cards().items() if k not in NG.STAGE2_EXCLUDE}
            lens = np.array([len(json.loads(x)) for x in P["cards"]])
            sec += [f"Chosen cards per line: none {np.mean(lens == 0):.3f}, one {np.mean(lens == 1):.3f}, two {np.mean(lens == 2):.3f}. "
                    "Pick share: " + ", ".join(f"{c} {np.mean([c in json.loads(x) for x in P['cards']]):.3f}" for c in cards), ""]
    sec += [f"Logged spend for this pilot (new calls only, smoke tests included): ${spend():.4f} (cap ${TOTAL_CAP_USD:.2f}). "
            "Sample-set single / g2 / n1 / card picks are reused from logs/neutral_gate/."]
    path = write_md("slim_agents", sec)
    print("\n".join(sec))
    print(f"\nwrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--model-key", required=True, choices=list(MODELS))
    r.add_argument("--cond", required=True, choices=["single", "g2", "pick", *NCONDS])
    r.add_argument("--set", required=True, choices=["sample", "tune"])
    r.add_argument("--rids-file")
    r.add_argument("--out-dir")
    r.add_argument("--concurrency", type=int, default=8)
    r.add_argument("--budget", type=float, required=True)
    e = sp.add_parser("eval")
    e.add_argument("--n-boot", type=int, default=5000)
    a = ap.parse_args()
    (run if a.cmd == "run" else evaluate)(a)


if __name__ == "__main__":
    main()
