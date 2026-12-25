"""
run_confirmation.py -- locked system: G2 gate -> N2 (S0 prompt, 6 emotions, + previous 3 lines). No prompt or setting
changes: every prompt is built by the same functions as in run_neutral_gate.py / run_slim_agents.py / run_deliberation.py.
Temperature 0, max_tokens 200, one re-ask for an invalid label. Test is never read.

PART 1  confirmation, once, on the 403 held-back dev lines (data/dev_gate_confirm.csv):
        Qwen G2 -> Qwen N2 (N2 only on gate-emotional lines), Qwen single, Qwen single + context, Llama 3.1 8B single.
        Main comparison (fixed in advance): Qwen G2 -> N2 vs Qwen single + context, WF1 and macro F1.
PART 2  Llama 3.3 70B (DeepInfra, as in Tier B) on the 706 dev lines (sample + tune): G2, N2 (all lines),
        single, single + context. Main 70B system: 70B G2 -> 70B N2; secondary: Qwen G2 -> 70B N2.

Subcommands: run --model-key K --cond g2|n2|single|single_ctx --set sample|tune|confirm [--gate-model K] --budget USD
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
from run_pipeline import LABELS, USER_PROMPT_E1, build_single_prompt, extract_json_payload, notebook_system_prompt, parse_single  # noqa: E402
from run_empathy_pilot import MODELS as BASE_MODELS  # noqa: E402
import run_neutral_gate as NG  # noqa: E402
import run_slim_agents as SL  # noqa: E402
import run_deliberation as DL  # noqa: E402

ROOT = NG.ROOT
OUT = ROOT / "logs" / "confirmation"
TOTAL_CAP_USD = 0.40
SEED = NG.SEED
E6 = NG.EMOTIONS6
MODELS = {**BASE_MODELS, "llama33_70b": dict(model="meta-llama/llama-3.3-70b-instruct", provider="DeepInfra", reasoning=None)}
QWEN, L8, L70 = "qwen3_14b_nothink", "llama31_8b", "llama33_70b"


def spend() -> float:
    tot = 0.0
    for f in OUT.rglob("*.csv"):
        d = pd.read_csv(f, usecols=lambda c: c == "cost_usd")
        tot += float(d["cost_usd"].sum()) if "cost_usd" in d else 0.0
    return tot


def log_path(mk: str, cond: str, set_name: str, out_dir: Path = OUT) -> Path:
    """New runs live in logs/confirmation; dev-set Qwen / Llama-8B logs are reused from the earlier pilots."""
    if set_name in ("sample", "tune") and mk in (QWEN, L8):
        if cond == "single_ctx":
            return DL.OUT / f"{mk}_single_ctx_{set_name}.csv"
        return SL.log_path(mk, cond, set_name)
    return out_dir / f"{mk}_{cond}_{set_name}.csv"


def run(a):
    df = NG.load_set(a.set)
    idx = list(range(len(df)))
    out_dir = Path(a.out_dir) if a.out_dir else OUT
    if a.rids_file:
        keep = {l.strip() for l in Path(a.rids_file).read_text().splitlines() if l.strip()}
        idx = [i for i in idx if df.at[i, "record_id"] in keep]
    if a.gate_model:  # N2 only on the lines this model's G2 calls emotional
        g = SL.read_log(log_path(a.gate_model, "g2", a.set, out_dir))
        idx = [i for i in idx if str(g.loc[df.at[i, "record_id"], "predicted_emotion"]).lower() == "emotional"]
    out = log_path(a.model_key, a.cond, a.set, out_dir)
    if not str(out).startswith(str(out_dir)):
        sys.exit(f"{a.model_key} {a.cond} {a.set} already exists as {out}")
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = min(a.budget, TOTAL_CAP_USD - spend())
    if cap <= 0:
        sys.exit("cap reached")
    print(f"[pilot] logged so far ${spend():.4f}; this run may spend ${cap:.4f}")
    budget = BudgetGuard(cap)
    budget.start()
    m = MODELS[a.model_key]
    llm = LLM(m["model"], m["provider"], 200, reasoning=m["reasoning"], temperature=0.0, budget=budget)
    single_sys = notebook_system_prompt("llama3.1_8b_baseline")
    s0_sys = NG.s0_system(single_sys)
    done = set(SL.read_log(out).index) if out.exists() else set()
    todo = [i for i in idx if df.at[i, "record_id"] not in done]
    print(f"[{a.model_key} {a.cond} {a.set}] {len(done)} done, {len(todo)} to run -> {out}")
    lock, failed = threading.Lock(), []

    def work(i):
        r = df.iloc[i]
        rid, spk, utt = r.record_id, r.Speaker.strip(), r.Utterance.strip()
        ctx = NG.context_for(df, i)
        if a.cond == "g2":  # identical to run_slim_agents / run_neutral_gate G2
            msgs = [{"role": "system", "content": NG.G2_SYSTEM}, {"role": "user", "content": NG.G2_USER.format(context_block="", utterance=utt)}]

            def v(t):
                lab = str(extract_json_payload(t).get("label", "")).strip().lower()
                return lab in ("neutral", "emotional"), lab
            allowed, fallback = ["neutral", "emotional"], lambda t: "neutral"
        elif a.cond == "n2":  # identical to run_slim_agents n2
            msgs = [{"role": "user", "content": SL.slim_prompt(s0_sys, utt, ctx, [], {})}]
            v, allowed, fallback = DL.v_labels(E6), E6, lambda t: "neutral"
        elif a.cond == "single":  # identical to the Tier-B / gate-pilot single prompt
            msgs = [{"role": "user", "content": build_single_prompt("utt", single_sys, rid, spk, utt, "", "")}]
            v, allowed, fallback = DL.v_labels(LABELS), LABELS, lambda t: parse_single(t)[0]
        else:  # single_ctx, identical to run_deliberation
            msgs = [{"role": "user", "content": f"{single_sys}\nUser: {SL.ctx_block(ctx)}{USER_PROMPT_E1.format(utterances=utt)}\nAssistant: "}]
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
               "provider_requested": m["provider"], "max_tokens": 200, "temperature": 0.0, "gate_model": a.gate_model or "",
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
    return d["predicted_emotion"].astype(str).str.lower().reindex(rids)


def system(gate_mk, n2_mk, s, rids):
    g = preds(gate_mk, "g2", s, rids)
    n = preds(n2_mk, "n2", s, rids)
    assert n[g == "emotional"].notna().all(), f"missing N2 rows for {n2_mk} on {s}"
    return np.where(g.to_numpy() == "emotional", n.to_numpy(), "neutral")


def report(a):
    sys.path.insert(0, str(ROOT / "analysis"))
    from common import Bootstrapper, md_table, mf1, prf, wf1, write_md

    def table(P, names, ref, boot):
        gold, q = P["gold"], P[ref]
        rows = []
        for n in names:
            p = P[n]
            r = {"system": n, "WF1": wf1(gold, p), "MF1": mf1(gold, p), "acc": float(np.mean(p == gold)),
                 "pred neutral": float(np.mean(p == "neutral"))}
            lo, hi = boot.ci(lambda ix: wf1(gold[ix], p[ix]))
            r["WF1 CI"] = f"[{lo:.3f}, {hi:.3f}]"
            if n != ref:
                for mn, f in (("WF1", wf1), ("MF1", mf1)):
                    pt = f(gold, p) - f(gold, q)
                    lo, hi, pv, _ = boot.test(lambda ix: f(gold[ix], p[ix]) - f(gold[ix], q[ix]), pt)
                    r[f"d{mn} vs ref"], r[f"d{mn} CI"], r[f"d{mn} p"] = pt, f"[{lo:+.3f}, {hi:+.3f}]", pv
                r["wrong->right"] = int(((q != gold) & (p == gold)).sum())
                r["right->wrong"] = int(((q == gold) & (p != gold)).sum())
            rows.append(r)
        return md_table(pd.DataFrame(rows), ".3f")

    def per_emotion(P, names):
        gold = P["gold"]
        rows = []
        for n in names:
            _, rec, f1, sup, _ = prf(gold, P[n])
            rows.append({"system": n, **{l: f1[i] for i, l in enumerate(LABELS)}})
        rows.append({"system": "support (gold count)", **{l: float(np.sum(gold == l)) for l in LABELS}})
        return md_table(pd.DataFrame(rows), ".3f")

    def gate_ba(P, gate_col):
        gn = P["gold"] == "neutral"
        pn = P[gate_col] == "neutral"
        return float((np.mean(pn[gn]) + np.mean(~pn[~gn])) / 2)

    sec = ["# Confirmation and bigger-model check (locked system: G2 gate -> N2)", "",
           "Locked before this run: G2 gate (neutral/emotional prompt, line only) -> N2 (single prompt limited to the 6 emotions + "
           "previous <=3 lines of the same dialogue). No prompt or setting changes. Temperature 0, max_tokens 200, one re-ask for "
           f"an invalid label. Paired dialogue bootstrap, {a.n_boot} resamples, seed {SEED}. Test never read.", ""]
    # ---------------- part 1
    df = NG.load_set("confirm")
    rids = df["record_id"].tolist()
    P = {"gold": df["Emotion"].to_numpy(),
         "Qwen G2 -> Qwen N2 (locked)": system(QWEN, QWEN, "confirm", rids),
         "Qwen single + context": preds(QWEN, "single_ctx", "confirm", rids).to_numpy(),
         "Qwen single": preds(QWEN, "single", "confirm", rids).to_numpy(),
         "Llama 3.1 8B single": preds(L8, "single", "confirm", rids).to_numpy()}
    P["gate"] = np.where(preds(QWEN, "g2", "confirm", rids).to_numpy() == "emotional", "emotional", "neutral")
    boot = Bootstrapper(df["Dialogue_ID"].astype(str).to_numpy(), a.n_boot, seed=SEED)
    names = list(P)[1:5]
    sec += ["## Part 1: confirmation on the 403 held-back dev lines (run once)", "",
            f"{len(df)} lines, {df['Dialogue_ID'].nunique()} dialogues, gold neutral share {np.mean(P['gold'] == 'neutral'):.3f}. "
            f"Qwen G2 gate balanced accuracy {gate_ba(P, 'gate'):.3f}; gate calls {np.mean(P['gate'] == 'emotional'):.3f} of lines emotional.", "",
            "### Main comparison (fixed in advance): Qwen G2 -> N2 vs Qwen single + context", "",
            table(P, ["Qwen single + context", "Qwen G2 -> Qwen N2 (locked)"], "Qwen single + context", boot), "",
            "### Secondary: vs Qwen single", "", table(P, ["Qwen single", "Qwen G2 -> Qwen N2 (locked)", "Qwen single + context"], "Qwen single", boot), "",
            "### Secondary: vs Llama 3.1 8B single", "", table(P, ["Llama 3.1 8B single", "Qwen G2 -> Qwen N2 (locked)"], "Llama 3.1 8B single", boot), "",
            "### Per-emotion F1 (confirmation set)", "", per_emotion(P, names), ""]
    for mk, c in ((QWEN, "g2"), (QWEN, "n2"), (QWEN, "single"), (QWEN, "single_ctx"), (L8, "single")):
        d = pd.read_csv(log_path(mk, c, "confirm"))
        sec.append(f"- {mk} {c}: {len(d)} rows, re-asked {int(d['reasked'].sum())}, still invalid {int((d['parse_status'] == 'reask_failed').sum())}, ${d['cost_usd'].sum():.4f}")
    sec.append("")
    # ---------------- part 2
    sec += ["## Part 2: Llama 3.3 70B (DeepInfra) on the 706 dev lines", "",
            "Main 70B system: 70B G2 -> 70B N2. Secondary: Qwen G2 -> 70B N2. Earlier Qwen / Llama-8B dev runs are reused as references. "
            "These 706 lines were used to choose the locked system, so the Qwen reference rows here are not independent of that choice; "
            "the 70B rows are new.", ""]
    per = {}
    for s in ("sample", "tune"):
        d = NG.load_set(s)
        r = d["record_id"].tolist()
        per[s] = {"gold": d["Emotion"].to_numpy(), "dlg": (s + "_" + d["Dialogue_ID"].astype(str)).to_numpy(),
                  "70B G2 -> 70B N2": system(L70, L70, s, r), "Qwen G2 -> 70B N2": system(QWEN, L70, s, r),
                  "70B single + context": preds(L70, "single_ctx", s, r).to_numpy(), "70B single": preds(L70, "single", s, r).to_numpy(),
                  "Qwen G2 -> Qwen N2 (locked)": system(QWEN, QWEN, s, r), "Qwen single + context": preds(QWEN, "single_ctx", s, r).to_numpy(),
                  "Llama 3.1 8B single": preds(L8, "single", s, r).to_numpy(),
                  "70B gate": np.where(preds(L70, "g2", s, r).to_numpy() == "emotional", "emotional", "neutral"),
                  "Qwen gate": np.where(preds(QWEN, "g2", s, r).to_numpy() == "emotional", "emotional", "neutral")}
    per["combined"] = {k: np.concatenate([per["sample"][k], per["tune"][k]]) for k in per["sample"]}
    names2 = ["70B G2 -> 70B N2", "Qwen G2 -> 70B N2", "70B single + context", "70B single", "Qwen G2 -> Qwen N2 (locked)",
              "Qwen single + context", "Llama 3.1 8B single"]
    for s, P in per.items():
        boot = Bootstrapper(P["dlg"], a.n_boot, seed=SEED)
        sec += [f"### {s} ({len(P['gold'])} lines)", "",
                f"Gate balanced accuracy: 70B G2 {gate_ba(P, '70B gate'):.3f} (calls {np.mean(P['70B gate'] == 'emotional'):.3f} emotional), "
                f"Qwen G2 {gate_ba(P, 'Qwen gate'):.3f} (calls {np.mean(P['Qwen gate'] == 'emotional'):.3f} emotional).", "",
                "vs 70B single + context (the analogue of the main comparison):", "", table(P, ["70B single + context", "70B G2 -> 70B N2", "Qwen G2 -> 70B N2"], "70B single + context", boot), "",
                "vs 70B single:", "", table(P, ["70B single", "70B G2 -> 70B N2", "70B single + context"], "70B single", boot), "",
                "vs Qwen G2 -> Qwen N2 (locked):", "", table(P, ["Qwen G2 -> Qwen N2 (locked)", "70B G2 -> 70B N2", "Qwen G2 -> 70B N2", "70B single + context"], "Qwen G2 -> Qwen N2 (locked)", boot), "",
                "Per-emotion F1:", "", per_emotion(P, names2), ""]
    for c in ("g2", "n2", "single", "single_ctx"):
        d = pd.concat([pd.read_csv(log_path(L70, c, s)) for s in ("sample", "tune")])
        sec.append(f"- 70B {c}: {len(d)} rows, re-asked {int(d['reasked'].sum())}, still invalid {int((d['parse_status'] == 'reask_failed').sum())}, ${d['cost_usd'].sum():.4f}")
    sec += ["", f"Logged spend (new calls only, smoke included): ${spend():.4f} (cap ${TOTAL_CAP_USD:.2f})."]
    path = write_md("confirmation", sec)
    print("\n".join(sec))
    print(f"\nwrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--model-key", required=True, choices=list(MODELS))
    r.add_argument("--cond", required=True, choices=["g2", "n2", "single", "single_ctx"])
    r.add_argument("--set", required=True, choices=["sample", "tune", "confirm"])
    r.add_argument("--gate-model", choices=list(MODELS))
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
