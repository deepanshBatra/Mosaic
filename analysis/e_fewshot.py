"""
E -- Few-shot diagnosis: do in-context examples add information, or do they just move the neutral threshold?

Runs: logs/tier_b/fs/<stem>_<mode>.csv (scripts/tier_b/run_fewshot.sh), temperature 0, utterance-only prompt + 7 examples
from the TRAINING split (data/fewshot_examples.json):
  fs_retr        7 most similar training utterances with labels (TF-IDF)
  fs_rand        7 random training utterances with labels (natural mix, ~46% neutral)
  fs_bal         one random training utterance per label (14% neutral)
  fs_retr_nolab  the same retrieved 7, labels hidden

Questions
  E1  Does each kind of example beat the zero-shot utt prompt (paired dialogue bootstrap)?
  E2  Similarity or just examples?          fs_retr vs fs_rand
  E3  Label prior?                           fs_bal vs fs_rand (neutral rate should drop)
  E4  Labels or wording?                     fs_retr vs fs_retr_nolab
  E5  Copying?  kNN baselines with no LLM (top-1 label, majority of the 7) and how often fs_retr agrees with them
  E6  More than a threshold shift?  Distance of each point above the utt operating curve, i.e. the 5-sample
      self-consistency vote of the utt prompt with a neutral bias swept (Tier D). > 0 = better minority recall than
      ANY neutral setting of the zero-shot prompt at the same neutral recall.

Outputs: results/e_fewshot.md, e_fs_results.csv, e_fs_deltas.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import COND, LABELS, LOGS, RESULTS, ROOT, Bootstrapper, load_log, load_subsample, md_table, metrics, wf1, write_md  # noqa: E402
import a3_operating_curve as a3  # noqa: E402
import d_self_consistency as d  # noqa: E402

FS_DIR = LOGS / "tier_b" / "fs"
MODES = ["fs_retr", "fs_rand", "fs_bal", "fs_retr_nolab"]
BACKBONES = d.BACKBONES


def knn_baselines(rids) -> dict[str, np.ndarray]:
    ex = json.loads((ROOT / "data" / "fewshot_examples.json").read_text(encoding="utf-8"))["examples"]["retr"]
    top1, maj = [], []
    for r in rids:
        e = ex[r]                                  # least -> most similar
        top1.append(e[-1]["label"])
        S = np.zeros(len(LABELS))
        for rank, x in enumerate(e):               # tie-break towards the more similar example
            S[LABELS.index(x["label"])] += 1 + 1e-3 * rank
        maj.append(LABELS[int(S.argmax())])
    return {"kNN top-1 (no LLM)": np.array(top1, dtype=object), "kNN majority of 7 (no LLM)": np.array(maj, dtype=object)}


def main():
    sub = load_subsample()
    rids, gold, dlg = sub["rid"].values, sub["gold"].values, sub["Dialogue_ID"].values
    boot = Bootstrapper(dlg, 2000, seed=11)
    knn = knn_baselines(rids)

    def base(cid):
        if cid not in COND:
            return None
        path = LOGS / COND[cid].log
        return load_log(path, usecols=[]).reindex(rids)["pred"].fillna("unknown").values if path.exists() else None

    def paired(pa, pb):
        dd = wf1(gold, pb) - wf1(gold, pa)
        lo, hi, p, _ = boot.test(lambda ix: wf1(gold[ix], pb[ix]) - wf1(gold[ix], pa[ix]), dd)
        return dd, lo, hi, bool(lo > 0 or hi < 0), p

    rows, deltas = [], []

    def add_row(nice, name, p, extra=None, curve=None):
        m = metrics(gold, p)
        lo, hi = boot.ci(lambda ix: wf1(gold[ix], p[ix]))
        gap = a3.frontier_gap(curve, m["R_neutral"], m["minority_recall"]) if curve is not None else np.nan
        rows.append({"backbone": nice, "system": name, "wf1": m["wf1"], "wf1_lo": lo, "wf1_hi": hi, "mf1": m["mf1"],
                     "R_neutral": m["R_neutral"], "minority_recall": m["minority_recall"],
                     "pred_neutral": float(np.mean(p == "neutral")), "gap_above_utt_curve": gap,
                     **{f"R_{l}": m[f"R_{l}"] for l in LABELS if l != "neutral"}, **(extra or {})})

    for nice, p in knn.items():
        add_row("(none)", nice, p)

    for pre, (stem, nice) in BACKBONES.items():
        utt = base(f"{pre}-utt")
        council = base(f"{pre}-council")
        samples, _ = d.load_samples(stem, "utt", rids)
        curve = a3.curve(d.vote_counts(samples), gold) if len(samples) >= 3 else None
        if utt is not None:
            add_row(nice, "zero-shot utt (temp 0)", utt, curve=curve)
        if council is not None:
            add_row(nice, "council", council, curve=curve)
        fs = {}
        for mode in MODES:
            path = FS_DIR / f"{stem}_{mode}.csv"
            if not path.exists():
                continue
            log = load_log(path, usecols=["prompt_tokens", "completion_tokens", "cost_usd"]).reindex(rids)
            p = log["pred"].fillna("missing").values
            fs[mode] = p
            add_row(nice, mode, p, curve=curve, extra={
                "rows": int(log["pred"].notna().sum()), "in_tok": log["prompt_tokens"].mean(),
                "out_tok": log["completion_tokens"].mean(), "usd_per_1k": log["cost_usd"].mean() * 1000,
                "agree_knn_top1": float(np.mean(p == knn["kNN top-1 (no LLM)"])),
                "agree_knn_maj": float(np.mean(p == knn["kNN majority of 7 (no LLM)"])),
                "agree_zero_shot": float(np.mean(p == utt)) if utt is not None else np.nan})
        comps = [("E1 vs zero-shot utt", utt, m) for m in MODES] + [("E1 vs council", council, m) for m in MODES]
        comps += [("E2 retrieved vs random", fs.get("fs_rand"), "fs_retr"),
                  ("E3 balanced vs random", fs.get("fs_rand"), "fs_bal"),
                  ("E4 labels vs no labels", fs.get("fs_retr_nolab"), "fs_retr"),
                  ("E5 vs kNN majority (no LLM)", knn["kNN majority of 7 (no LLM)"], "fs_retr")]
        for q, ref, mode in comps:
            if ref is None or mode not in fs:
                continue
            dd, lo, hi, sig, pv = paired(ref, fs[mode])
            deltas.append({"backbone": nice, "question": q, "system": mode, "d_wf1": dd, "lo": lo, "hi": hi, "sig": sig, "p": pv,
                           "d_pred_neutral": float(np.mean(fs[mode] == "neutral") - np.mean(ref == "neutral"))})

    R, D = pd.DataFrame(rows), pd.DataFrame(deltas)
    R.to_csv(RESULTS / "e_fs_results.csv", index=False)
    D.to_csv(RESULTS / "e_fs_deltas.csv", index=False)
    write_md("e_fewshot", [
        "# Tier E -- few-shot diagnosis (utt prompt + 7 training examples, temperature 0)\n",
        "CIs: dialogue bootstrap (2000). `gap_above_utt_curve`: minority recall minus that of the zero-shot utt "
        "prompt's neutral-bias curve (5-sample vote, bias swept) at the same neutral recall; > 0 means more than a "
        "threshold shift. Noise floor ~0.01 WF1.\n",
        "## Systems\n", md_table(R, floatfmt=".3f"),
        "\n## Paired WF1 differences (system minus reference)\n", md_table(D, floatfmt=".3f") if len(D) else "(no runs yet)",
    ])
    print((RESULTS / "e_fewshot.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
