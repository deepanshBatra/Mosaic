"""
run_why_split.py -- EXPLORATORY: why does splitting the neutral decision (G2 gate -> N2) beat single + context?
Dev sample (304) + tuning (402) lines only. The confirmation lines and test are never read.

Systems, for Qwen3 14B (no think) and Llama 3.3 70B:
  ref A  single + context                                   (existing logs)
  ref B  G2 -> N2                                           (existing logs)
  1      single + context's own neutral decision -> N2      (free, from existing logs)
  2      G2c (G2 + previous <=3 lines) -> N2                (new: g2c; Qwen sample g2c reused from logs/neutral_gate)
  3      single + context with the two neutral rules replaced by one G2-worded rule   (new: single_ctx_g2rule)
Main comparison: 3 vs B, per model. Temperature 0, max_tokens 200, one re-ask for an invalid label.

Subcommands: run --model-key K --cond g2c|single_ctx_g2rule --set sample|tune --budget USD [--rids-file F --out-dir D]
             report
"""
from __future__ import annotations

import argparse
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from openrouter_client import LLM, BudgetExceeded, BudgetGuard, CallFailed  # noqa: E402
from run_pipeline import LABELS, USER_PROMPT_E1, extract_json_payload, notebook_system_prompt, parse_single  # noqa: E402
import run_neutral_gate as NG  # noqa: E402
import run_slim_agents as SL  # noqa: E402
import run_deliberation as DL  # noqa: E402
import run_confirmation as RC  # noqa: E402

ROOT = NG.ROOT
OUT = ROOT / "logs" / "why_split"
TOTAL_CAP_USD = 0.25
SEED = NG.SEED
MODELS, QWEN, L70 = RC.MODELS, RC.QWEN, RC.L70
SETS = ("sample", "tune")

OLD_RULES = ('- If the utterance does not clearly express a specific emotion, or if you are uncertain between multiple '
             'emotions, classify it as "neutral"\n- Only assign a non-neutral label when there is clear evidence in the utterance')
NEW_RULE = ('- Choose an emotion if the speaker shows anger, disgust, fear, joy, sadness or surprise in this utterance. '
            'Choose "neutral" only if the speaker shows none of these, for example when just stating, asking or replying.')


def g2rule_system() -> str:
    s = notebook_system_prompt("llama3.1_8b_baseline")
    assert s.count(OLD_RULES) == 1
    return s.replace(OLD_RULES, NEW_RULE)


def spend() -> float:
    tot = 0.0
    for f in OUT.rglob("*.csv"):
        d = pd.read_csv(f, usecols=lambda c: c == "cost_usd")
        tot += float(d["cost_usd"].sum()) if "cost_usd" in d else 0.0
    return tot


def log_path(mk: str, cond: str, set_name: str, out_dir: Path = OUT) -> Path:
    assert set_name in SETS, "dev sample / tuning lines only"
    if cond == "g2c" and mk == QWEN and set_name == "sample":
        return NG.ROOT / "logs" / "neutral_gate" / f"{mk}_g2c_sample.csv"
    if cond in ("g2", "n2", "single_ctx"):
        return RC.log_path(mk, cond, set_name)
    return out_dir / f"{mk}_{cond}_{set_name}.csv"


def run(a):
    df = NG.load_set(a.set)
    idx = list(range(len(df)))
    out_dir = Path(a.out_dir) if a.out_dir else OUT
    if a.rids_file:
        keep = {l.strip() for l in Path(a.rids_file).read_text().splitlines() if l.strip()}
        idx = [i for i in idx if df.at[i, "record_id"] in keep]
    out = log_path(a.model_key, a.cond, a.set, out_dir)
    if not str(out).startswith(str(out_dir)):
        sys.exit(f"{a.model_key} {a.cond} {a.set} already exists as {out}")
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = min(a.budget, TOTAL_CAP_USD - spend())
    if cap <= 0:
        sys.exit("cap reached")
    print(f"[why_split] logged so far ${spend():.4f}; this run may spend ${cap:.4f}")
    budget = BudgetGuard(cap)
    budget.start()
    m = MODELS[a.model_key]
    llm = LLM(m["model"], m["provider"], 200, reasoning=m["reasoning"], temperature=0.0, budget=budget)
    new_sys = g2rule_system()
    done = set(SL.read_log(out).index) if out.exists() else set()
    todo = [i for i in idx if df.at[i, "record_id"] not in done]
    print(f"[{a.model_key} {a.cond} {a.set}] {len(done)} done, {len(todo)} to run -> {out}")
    lock, failed = threading.Lock(), []

    def work(i):
        r = df.iloc[i]
        rid, spk, utt = r.record_id, r.Speaker.strip(), r.Utterance.strip()
        ctx = NG.context_for(df, i)
        if a.cond == "g2c":  # identical to run_neutral_gate g2c
            msgs = [{"role": "system", "content": NG.G2_SYSTEM},
                    {"role": "user", "content": NG.G2_USER.format(context_block=NG.g2_context_block(ctx), utterance=utt)}]

            def v(t):
                lab = str(extract_json_payload(t).get("label", "")).strip().lower()
                return lab in ("neutral", "emotional"), lab
            allowed, fallback = ["neutral", "emotional"], lambda t: "neutral"
        else:  # single_ctx_g2rule: run_deliberation single_ctx with the new rule in place of the two neutral rules
            msgs = [{"role": "user", "content": f"{new_sys}\nUser: {SL.ctx_block(ctx)}{USER_PROMPT_E1.format(utterances=utt)}\nAssistant: "}]
            v, allowed, fallback = DL.v_labels(LABELS), LABELS, lambda t: parse_single(t)[0]
        usage = []
        try:
            res, lab, st, info = DL.ask(llm, msgs, v, allowed, usage)
        except CallFailed as e:
            failed.append(rid)
            print(f"  FAILED {rid}: {e}")
            return
        if st == "reask_failed":
            lab = fallback(res.text)
        row = {"record_id": rid, "Dialogue_ID": r.Dialogue_ID, "Utterance_ID": r.Utterance_ID, "Speaker": spk, "Utterance": utt,
               "gold_emotion": r.Emotion, "set": a.set, "condition": a.cond, "model_key": a.model_key, "model_name": m["model"],
               "provider_requested": m["provider"], "max_tokens": 200, "temperature": 0.0,
               "agent_prompt": msgs[-1]["content"], "raw_response": res.text, "predicted_emotion": lab, "parse_status": st,
               "finish_reason": res.finish_reason, "provider": res.provider, **info, "n_calls": len(usage),
               "prompt_tokens": sum(u.prompt_tokens for u in usage), "completion_tokens": sum(u.completion_tokens for u in usage),
               "cost_usd": sum(u.cost for u in usage), "timestamp_utc": datetime.now(timezone.utc).isoformat()}
        with lock:
            pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists() or out.stat().st_size == 0, index=False)

    with ThreadPoolExecutor(max_workers=a.concurrency) as ex:
        futs = [ex.submit(work, i) for i in todo]
        try:
            for f in as_completed(futs):
                f.result()
        except BudgetExceeded as e:
            print(f"BUDGET STOP: {e}")
            for f in futs:
                f.cancel()
    d = pd.read_csv(out)
    print(f"[{out.stem}] {len(d)} rows | session ${budget.spent:.4f} | failed {len(failed)} | reasked {int(d['reasked'].sum())} "
          f"(fixed {int(d['reask_fixed'].sum())}) | status {d['parse_status'].value_counts().to_dict()}")


# ============================================================ report
def preds(mk, cond, s, rids):
    d = SL.read_log(log_path(mk, cond, s))
    p = d["predicted_emotion"].astype(str).str.lower().reindex(rids)
    assert p.notna().all(), f"missing rows: {mk} {cond} {s}"
    return p.to_numpy()


def report(a):
    sys.path.insert(0, str(ROOT / "analysis"))
    from common import Bootstrapper, md_table, mf1, prf, wf1, write_md

    def gated(gate_is_neutral, n2):
        return np.where(gate_is_neutral, "neutral", n2)

    def table(P, names, ref, boot):
        gold, q = P["gold"], P[ref]
        rows = []
        for n in names:
            p = P[n]
            r = {"system": n, "WF1": wf1(gold, p), "MF1": mf1(gold, p), "pred neutral": float(np.mean(p == "neutral"))}
            if n != ref:
                for mn, f in (("WF1", wf1), ("MF1", mf1), ("neutral share", lambda g, x: float(np.mean(x == "neutral")))):
                    pt = f(gold, p) - f(gold, q)
                    lo, hi, pv, _ = boot.test(lambda ix: f(gold[ix], p[ix]) - f(gold[ix], q[ix]), pt)
                    r[f"d{mn}"], r[f"d{mn} CI"] = pt, f"[{lo:+.3f}, {hi:+.3f}]"
                    if mn != "neutral share":
                        r[f"d{mn} p"] = pv
            rows.append(r)
        return md_table(pd.DataFrame(rows), ".3f")

    def neutral_decision(P, names):
        """How well each system's neutral / not-neutral decision separates gold neutral from gold emotional."""
        gn = P["gold"] == "neutral"
        rows = []
        for n in names:
            pn = P[n] == "neutral"
            rows.append({"system (its neutral decision)": n, "says neutral": float(np.mean(pn)),
                         "recall gold neutral": float(np.mean(pn[gn])), "recall gold emotional": float(np.mean(~pn[~gn])),
                         "balanced acc": float((np.mean(pn[gn]) + np.mean(~pn[~gn])) / 2),
                         "emotion acc on gold-emotional lines it calls emotional": float(np.mean((P[n] == P["gold"])[~gn & ~pn]))})
        return md_table(pd.DataFrame(rows), ".3f")

    def per_emotion(P, names):
        gold = P["gold"]
        rows = []
        for n in names:
            _, _, f1, _, _ = prf(gold, P[n])
            rows.append({"system": n, **{l: f1[i] for i, l in enumerate(LABELS)}})
        rows.append({"system": "support (gold count)", **{l: float(np.sum(gold == l)) for l in LABELS}})
        return md_table(pd.DataFrame(rows), ".3f")

    names = {}
    per = {}
    for s in SETS:
        d = NG.load_set(s)
        r = d["record_id"].tolist()
        P = {"gold": d["Emotion"].to_numpy(), "dlg": (s + "_" + d["Dialogue_ID"].astype(str)).to_numpy()}
        for mk, tag in ((QWEN, "Qwen"), (L70, "70B")):
            sc, n2 = preds(mk, "single_ctx", s, r), preds(mk, "n2", s, r)
            g2, g2c = preds(mk, "g2", s, r), preds(mk, "g2c", s, r)
            P[f"{tag} A single+ctx"] = sc
            P[f"{tag} B G2 -> N2"] = gated(g2 != "emotional", n2)
            P[f"{tag} 1 single+ctx gate -> N2"] = gated(sc == "neutral", n2)
            P[f"{tag} 2 G2c -> N2"] = gated(g2c != "emotional", n2)
            P[f"{tag} 3 single+ctx, G2 rule"] = preds(mk, "single_ctx_g2rule", s, r)
            names[tag] = [k for k in P if k.startswith(tag + " ")]
        per[s] = P
    per["combined"] = {k: np.concatenate([per["sample"][k], per["tune"][k]]) for k in per["sample"]}

    sec = ["# Why does the split (G2 gate -> N2) help? EXPLORATORY", "",
           "**Exploratory.** These 706 dev lines (304 sample + 402 tuning, whole dialogues) were used to choose the locked system, "
           "and the systems below were built after seeing the confirmation result. Nothing here is a confirmed result. "
           "The 403 confirmation lines and test were not read.", "",
           "Systems (each model uses its own gate and its own N2):", "",
           "- **A single+ctx**: single prompt + previous <=3 lines (existing logs).",
           "- **B G2 -> N2**: G2 gate (line only) -> N2 on gate-emotional lines, else neutral (existing logs).",
           "- **1 single+ctx gate -> N2**: if A says neutral keep neutral, else use N2's label (free, existing logs).",
           "- **2 G2c -> N2**: the G2 gate prompt plus the previous <=3 lines -> N2.",
           "- **3 single+ctx, G2 rule**: A's prompt with its two neutral rules replaced by one rule worded like G2:", "",
           "  > " + NEW_RULE, "",
           "Main comparison (set before running): 3 vs B, per model. Temperature 0, max_tokens 200, one re-ask for an invalid label. "
           f"Paired dialogue bootstrap, {a.n_boot} resamples, seed {SEED}; d = system minus reference. "
           "dneutral share is the change in the share of lines predicted neutral.", "",
           "## Reading (combined 706 lines; exploratory)", "",
           "1. **Main, 3 vs B.** Qwen: dWF1 +.027 [-.008, +.062], dMF1 +.018 [-.025, +.062]. 70B: dWF1 +.012 [-.015, +.039], "
           "dMF1 +.029 [-.002, +.058]. Neither CI excludes 0; the point estimates favour the one-call prompt. Predicted-neutral "
           "share is almost the same as B's (Qwen .548 vs .551; 70B .424 vs .416).",
           "2. **For Qwen, the split's gain is explained by the neutral rule.** Replacing the two neutral rules lowered Qwen "
           "single+ctx's neutral share from .712 to .548 (gold .429) and raised WF1 by +.051 [+.023, +.082] and MF1 by +.076 "
           "[+.017, +.133]. Its neutral decision went from balanced accuracy .706 to .757 (recall of gold-emotional lines .464 -> .672).",
           "3. **Item 1: N2 adds nothing as an emotion picker.** Using single+ctx's own neutral decision as the gate, then N2, "
           "equals single+ctx (Qwen dWF1 -.001, 70B +.001). So B's gain over A comes from the gate's neutral decision, not from N2's labels.",
           "4. **Item 2: context does not help the gate.** G2c -> N2 is level with G2 -> N2 (Qwen dWF1 -.005 [-.027, +.015], "
           "70B -.003 [-.030, +.025]); Qwen's G2c says neutral slightly more often (+.030).",
           "5. **70B.** Its single+ctx did not over-predict neutral (.473 vs gold .429) and stays best. The new rule moves it to .424 "
           "neutral with no gain (dWF1 -.009 [-.029, +.010]).",
           "6. Results agree in direction on the sample and tuning sets separately (below), but each set alone is small. A claim would "
           "need fresh held-out lines: the confirmation lines are already used.", ""]
    order = ["combined", "sample", "tune"]
    for s in order:
        P = per[s]
        boot = Bootstrapper(P["dlg"], a.n_boot, seed=SEED)
        sec += [f"## {s} ({len(P['gold'])} lines, gold neutral share {np.mean(P['gold'] == 'neutral'):.3f})", ""]
        for tag in ("Qwen", "70B"):
            n = names[tag]
            sec += [f"### {tag}", "",
                    f"Main: 3 vs B", "", table(P, [n[1], n[4]], n[1], boot), "",
                    "All vs A (single+ctx):", "", table(P, n, n[0], boot), "",
                    "All vs B (G2 -> N2):", "", table(P, [n[1], n[0], n[2], n[3], n[4]], n[1], boot), ""]
            if s == "combined":
                sec += ["Neutral / not-neutral decision of each system:", "", neutral_decision(P, n), "",
                        "Per-emotion F1:", "", per_emotion(P, n), ""]
    sec += ["## Runs", ""]
    for mk in (QWEN, L70):
        for c in ("g2c", "single_ctx_g2rule"):
            d = pd.concat([pd.read_csv(log_path(mk, c, s)) for s in SETS])
            new = sum(pd.read_csv(log_path(mk, c, s))["cost_usd"].sum() for s in SETS if str(log_path(mk, c, s)).startswith(str(OUT)))
            sec.append(f"- {mk} {c}: {len(d)} rows, re-asked {int(d['reasked'].sum())}, still invalid "
                       f"{int((d['parse_status'] == 'reask_failed').sum())}, new cost ${new:.4f}")
    sec += ["- Qwen g2c on the sample is the earlier gate-pilot log (logs/neutral_gate), not a new run. "
            "Lines still invalid after the re-ask take the first label word in the reply (as in single+ctx).",
            "", f"New spend logged under logs/why_split (smoke included): ${spend():.4f} (cap ${TOTAL_CAP_USD:.2f})."]
    path = write_md("why_split_helps", sec)
    print("\n".join(sec))
    print(f"\nwrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--model-key", required=True, choices=[QWEN, L70])
    r.add_argument("--cond", required=True, choices=["g2c", "single_ctx_g2rule"])
    r.add_argument("--set", required=True, choices=list(SETS))
    r.add_argument("--rids-file")
    r.add_argument("--out-dir")
    r.add_argument("--concurrency", type=int, default=8)
    r.add_argument("--budget", type=float, required=True)
    e = sp.add_parser("report")
    e.add_argument("--n-boot", type=int, default=5000)
    a = ap.parse_args()
    (run if a.cmd == "run" else report)(a)


if __name__ == "__main__":
    main()
