"""
B -- Tier B/C results: fixed baselines, noise floor, controlled ablations, thinking on/off.

Questions:
  Q1  Does context contamination survive once the context bug is fixed?            (LG/QT/QN utt -> ctx, bio, ctx+bio)
  Q2  Does thinking (same weights) remove contamination?                            (QN-x vs QT-x)
  Q3  Does the council beat a single prompt with the same information?              (x-ctx+bio -> x-council)
  Q4  How big is pure re-run noise?                                                 (control repeats; original vs re-run)
  Q5  Which aggregator rules / inputs matter, against a same-host control?          (LG-*/QT-* vs ctrl)
  Q6  Do the A2/A3 findings (council ~ vote + bias) replicate on the new councils?

Outputs: results/b_tier_results.md (+ csv)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (COND, LOGS, RESULTS, Bootstrapper, load_log, load_subsample, md_table, metrics, mf1,  # noqa: E402
                    predictions, specialist_table, wf1, write_md)
import a2_aggregator_faithfulness as a2  # noqa: E402
import a3_operating_curve as a3  # noqa: E402


def available(cid) -> bool:
    return cid in COND and (LOGS / COND[cid].log).exists()


def main():
    sub = load_subsample()
    rids, gold, dlg = sub["rid"].values, sub["gold"].values, sub["Dialogue_ID"].values
    boot = Bootstrapper(dlg, 2000, seed=11)
    P, F = {}, {}

    def get(cid):
        if cid not in P:
            df = load_log(LOGS / COND[cid].log, usecols=["cost_usd"]).reindex(rids)
            P[cid] = df["pred"].fillna("unknown").values
            F[cid] = df["pred"].isna().values | df["api_fail"].fillna(False).astype(bool).values
        return P[cid]

    # ------------------------------------------------------------ condition table
    rows = []
    for c in [c for c in COND.values() if c.cid.split("-")[0] in ("LG", "QT", "QN", "L70") and available(c.cid)]:
        p = get(c.cid)
        m = metrics(gold, p)
        lo, hi = boot.ci(lambda ix: wf1(gold[ix], p[ix]))
        log = pd.read_csv(LOGS / c.log, usecols=lambda x: x in ("cost_usd", "parse_status"))
        rows.append({"cid": c.cid, "desc": c.desc, "n": int((~F[c.cid]).sum()), "wf1": m["wf1"], "wf1_lo": lo, "wf1_hi": hi,
                     "mf1": m["mf1"], "acc": m["acc"], "R_neutral": m["R_neutral"], "minority_recall": m["minority_recall"],
                     "pred_neutral": float(np.mean(p == "neutral")),
                     "parse_not_ok": int((~log["parse_status"].astype(str).str.startswith("ok")).sum()) if "parse_status" in log else 0,
                     "cost_usd": float(log["cost_usd"].sum()) if "cost_usd" in log else np.nan})
    T = pd.DataFrame(rows)

    # ------------------------------------------------------------ paired comparisons
    def delta(a, b, q):
        if not (available(a) and available(b)):
            return None
        pa, pb = get(a), get(b)
        ma, mb = metrics(gold, pa), metrics(gold, pb)
        lo, hi, p, p_perc = boot.test(lambda ix: wf1(gold[ix], pb[ix]) - wf1(gold[ix], pa[ix]), mb["wf1"] - ma["wf1"])
        return {"question": q, "a": a, "b": b, "d_wf1": mb["wf1"] - ma["wf1"], "lo": lo, "hi": hi, "sig": bool(lo > 0 or hi < 0), "p": p, "p_perc": p_perc,
                "d_mf1": mb["mf1"] - ma["mf1"], "d_R_neutral": mb["R_neutral"] - ma["R_neutral"],
                "d_minority_recall": mb["minority_recall"] - ma["minority_recall"], "agreement": float(np.mean(pa == pb))}

    comps = []
    for pre in ("LG", "QN", "QT", "L70"):
        for m in ("ctx", "bio", "ctx+bio"):
            comps.append((f"{pre}-utt", f"{pre}-{m}", f"Q1 contamination: +{m} ({pre})"))
    comps += [("L-ctx", "LG-ctx", "Q1 old leaky context baseline -> fixed context baseline (Llama)"),
              ("L-ctx+bio", "LG-ctx+bio", "Q1 old 5-turn ctx+bio -> 3-turn ctx+bio (Llama)")]
    for m in ("utt", "ctx", "bio", "ctx+bio", "council"):
        comps.append((f"QN-{m}", f"QT-{m}", f"Q2 thinking on vs off: {m}"))
    for pre in ("LG", "QN", "QT", "L70"):
        comps.append((f"{pre}-ctx+bio", f"{pre}-council", f"Q3 council vs same-information single prompt ({pre})"))
        comps.append((f"{pre}-utt", f"{pre}-council", f"Q3 council vs utterance-only ({pre})"))
    comps += [("LG-ctrl1", "LG-ctrl2", "Q4 noise: control repeat 1 vs 2 (Llama)"),
              ("LG-ctrl1", "LG-ctrl3", "Q4 noise: control repeat 1 vs 3 (Llama)"),
              ("QT-ctrl1", "QT-ctrl2", "Q4 noise: control repeat 1 vs 2 (Qwen think)"),
              ("L-council", "LG-ctrl1", "Q4 original Groq council vs same-host aggregator re-run"),
              ("L-council", "LG-council", "Q4 original Groq council vs full end-to-end re-run"),
              ("QT-council", "QT-ctrl1", "Q4 Qwen think council vs aggregator re-run"),
              ("L70-ctrl1", "L70-ctrl2", "Q4 noise: control repeat 1 vs 2 (Llama 70B)"),
              ("L70-council", "L70-ctrl1", "Q4 Llama 70B council vs aggregator re-run"),
              ("QN-council", "QN-ctrl1", "Q4 Qwen no-think council vs aggregator re-run"),
              ("LG-utt", "L70-utt", "Scale: 8B -> 70B, utterance only"),
              ("LG-council", "L70-council", "Scale: 8B -> 70B, full council")]
    for pre in ("LG", "QT", "QN", "L70"):
        for x in ("norule-inv", "rm-neutral", "rm-challenge", "rm-exceptions", "rm-all", "no-prior", "packet-only",
                  "loo-ctx", "loo-emp", "loo-shf", "loo-soc"):
            comps.append((f"{pre}-ctrl1", f"{pre}-{x}", f"Q5 {x} vs same-host control ({pre})"))
    comps += [(f"L-{o}", f"LG-{n}", f"Q5 old OpenRouter ablation vs same-host Groq re-run: {n}")
              for o, n in (("norule", "norule-inv"), ("loo-ctx", "loo-ctx"), ("loo-emp", "loo-emp"),
                           ("loo-shf", "loo-shf"), ("loo-soc", "loo-soc"))]
    D = pd.DataFrame([d for d in (delta(*c) for c in comps) if d])

    # noise floor summary from control repeats
    noise = []
    for grp in (("LG-ctrl1", "LG-ctrl2", "LG-ctrl3"), ("QT-ctrl1", "QT-ctrl2"), ("L70-ctrl1", "L70-ctrl2")):
        got = [g for g in grp if available(g)]
        if len(got) >= 2:
            w = [wf1(gold, get(g)) for g in got]
            agree = np.mean([np.mean(get(a) == get(b)) for i, a in enumerate(got) for b in got[i + 1:]])
            noise.append({"controls": ", ".join(got), "wf1_mean": np.mean(w), "wf1_range": max(w) - min(w), "label_agreement": agree})
    N = pd.DataFrame(noise)

    # ------------------------------------------------------------ Q6: council ~ vote + bias on the new councils
    q6 = []
    rng = np.random.default_rng(5)
    for cid in ("LG-council", "QN-council", "QT-council", "L70-council"):
        if not available(cid):
            continue
        log = COND[cid].log
        summ, _ = a2.analyse(cid, log, sub)
        spec = specialist_table(log, rids)
        S = a3.class_scores(spec, weighted=True)
        cur = a3.curve(S, gold)
        m = metrics(gold, get(cid))
        cv_w, cv_sd = a3.cv_tuned(S, gold, dlg, "wf1", rng)
        q6.append({"council": cid, "council_wf1": m["wf1"], "plain_vote_wf1": cur.loc[cur["bias"].abs().idxmin(), "wf1"],
                   "cv_tuned_vote_wf1": cv_w, "cv_sd": cv_sd,
                   "gap_to_vote_frontier": a3.frontier_gap(cur, m["R_neutral"], m["minority_recall"]),
                   "follow_plurality": summ["follow_rate"], "overrides_helpful": summ["overrides_helpful"],
                   "overrides_harmful": summ["overrides_harmful"], "override_from_neutral": summ["override_from_neutral"],
                   "errors_with_a_right_specialist": summ["wrong_rows_with_some_specialist_right"]})
    Q6 = pd.DataFrame(q6)
    spec_rows = []
    for cid in ("LG-council", "QN-council", "QT-council", "L70-council"):
        if available(cid):
            spec = specialist_table(COND[cid].log, rids)
            for a in a2.SPECIALISTS:
                lab = spec[f"{a}_label"].values
                spec_rows.append({"council": cid, "specialist": a, "acc": np.mean(lab == gold),
                                  "pred_neutral": np.mean(lab == "neutral"), "wf1": wf1(gold, lab)})
    SP = pd.DataFrame(spec_rows)

    for name, df in (("conditions", T), ("deltas", D), ("noise", N), ("vote", Q6), ("specialists", SP)):
        df.to_csv(RESULTS / f"b_tier_{name}.csv", index=False)
    cost = T["cost_usd"].sum()
    write_md("b_tier_results", [
        "# Tier B/C results\n",
        f"Runs found: {len(T)}. Logged API spend for these runs: ${cost:.2f}. CIs: dialogue bootstrap (2000).\n",
        "## Conditions\n", md_table(T.drop(columns=["desc"]), floatfmt=".4f"),
        "\n## Noise floor (identical re-runs)\n", md_table(N, floatfmt=".4f") if len(N) else "(not available yet)",
        "\n## Paired comparisons (b - a)\n", md_table(D, floatfmt=".4f"),
        "\n## Q6 -- council vs specialist vote on the new councils\n", md_table(Q6, floatfmt=".4f") if len(Q6) else "(not available yet)",
        "\n## Specialists in the new councils\n", md_table(SP, floatfmt=".3f") if len(SP) else "",
    ])
    print((RESULTS / "b_tier_results.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
