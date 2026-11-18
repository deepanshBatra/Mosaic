"""
G -- Why does retrieval help Qwen3-14B and hurt the Llamas (and Gemma)? Hypothesis: some models COPY the example
     labels, others treat them as soft evidence. kNN labels are often wrong (kNN majority WF1 = .52), so copying hurts.

Per backbone, from the Tier E logs (no new API calls):
  copy rates      P(pred = top-1 neighbour label), P(pred = majority of the 7), overall and when that label is WRONG,
                  for fs_retr vs the same 7 examples with labels hidden (fs_retr_nolab) and vs zero-shot utt.
                  copy effect = fs_retr minus fs_retr_nolab: what showing the labels adds beyond the similar wording.
  labels hidden   WF1(fs_retr_nolab) - WF1(fs_retr): does hiding labels remove the retrieval penalty?
  per line        gain = correct(fs_retr) - correct(fs_rand) in {-1, 0, 1}, regressed (OLS, dialogue-bootstrap CI) on
                  label disagreement among the 7 (1 - majority share) and on top-1-label-is-wrong.

Outputs: results/g_copy_mechanism.md, g_copy.csv, g_regression.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import COND, LABELS, LOGS, RESULTS, ROOT, Bootstrapper, load_log, load_subsample, md_table, wf1, write_md  # noqa: E402
import d_self_consistency as d  # noqa: E402

FS_DIR = LOGS / "tier_b" / "fs"


def neighbour_labels(rids):
    ex = json.loads((ROOT / "data" / "fewshot_examples.json").read_text(encoding="utf-8"))["examples"]["retr"]
    top1, maj, dis = [], [], []
    for r in rids:
        labs = [e["label"] for e in ex[r]]                  # least -> most similar
        top1.append(labs[-1])
        S = np.zeros(len(LABELS))
        for rank, l in enumerate(labs):
            S[LABELS.index(l)] += 1 + 1e-3 * rank
        maj.append(LABELS[int(S.argmax())])
        dis.append(1 - np.floor(S.max()) / len(labs))       # 0 = all 7 agree
    return np.array(top1, dtype=object), np.array(maj, dtype=object), np.array(dis)


def main():
    sub = load_subsample()
    rids, gold, dlg = sub["rid"].values, sub["gold"].values, sub["Dialogue_ID"].values
    boot = Bootstrapper(dlg, 2000, seed=11)
    top1, maj, dis = neighbour_labels(rids)
    top1_wrong, maj_wrong = top1 != gold, maj != gold

    def fs(stem, mode):
        p = FS_DIR / f"{stem}_{mode}.csv"
        return load_log(p, usecols=[]).reindex(rids)["pred"].fillna("unknown").values if p.exists() else None

    def zs(pre):
        c = COND.get(f"{pre}-utt")
        return load_log(LOGS / c.log, usecols=[]).reindex(rids)["pred"].fillna("unknown").values if c else None

    rows, regs = [], []
    for pre, (stem, nice) in d.BACKBONES.items():
        retr, nolab, rand, utt = fs(stem, "fs_retr"), fs(stem, "fs_retr_nolab"), fs(stem, "fs_rand"), zs(pre)
        if retr is None:
            continue
        row = {"backbone": nice}
        for name, p in (("fs_retr", retr), ("fs_retr_nolab", nolab), ("fs_rand", rand), ("zero-shot utt", utt)):
            if p is None:
                continue
            row[f"top1_{name}"] = float(np.mean(p == top1))
            row[f"top1_when_wrong_{name}"] = float(np.mean(p[top1_wrong] == top1[top1_wrong]))
            row[f"maj_{name}"] = float(np.mean(p == maj))
            row[f"maj_when_wrong_{name}"] = float(np.mean(p[maj_wrong] == maj[maj_wrong]))
        ctrl = nolab if nolab is not None else utt
        cname = "fs_retr_nolab" if nolab is not None else "zero-shot utt"
        row["control"] = cname
        for k, lab in (("top1", top1), ("maj", maj)):
            wrong = lab != gold
            row[f"copy_effect_{k}"] = float(np.mean(retr == lab) - np.mean(ctrl == lab))
            lo, hi = boot.ci(lambda ix: np.mean(retr[ix] == lab[ix]) - np.mean(ctrl[ix] == lab[ix]))
            row[f"copy_effect_{k}_lo"], row[f"copy_effect_{k}_hi"] = lo, hi
            row[f"copy_wrong_effect_{k}"] = float(np.mean(retr[wrong] == lab[wrong]) - np.mean(ctrl[wrong] == lab[wrong]))

            def cw(ix, lab=lab):
                w = lab[ix] != gold[ix]
                return np.mean(retr[ix][w] == lab[ix][w]) - np.mean(ctrl[ix][w] == lab[ix][w])
            row[f"copy_wrong_effect_{k}_lo"], row[f"copy_wrong_effect_{k}_hi"] = boot.ci(cw)
        if nolab is not None:
            row["wf1_nolab_minus_retr"] = wf1(gold, nolab) - wf1(gold, retr)
            row["nolab_lo"], row["nolab_hi"] = boot.ci(lambda ix: wf1(gold[ix], nolab[ix]) - wf1(gold[ix], retr[ix]))
        if rand is not None:
            row["wf1_retr_minus_rand"] = wf1(gold, retr) - wf1(gold, rand)
        rows.append(row)

        # per-line regression of the retrieval gain
        if rand is not None:
            gain = (retr == gold).astype(float) - (rand == gold).astype(float)
            X = np.column_stack([np.ones(len(gain)), dis, top1_wrong.astype(float)])

            def ols(ix):
                beta, *_ = np.linalg.lstsq(X[ix], gain[ix], rcond=None)
                return beta
            beta = ols(np.arange(len(gain)))
            B = np.array([ols(ix) for ix in boot.samples])
            for j, term in enumerate(("intercept", "label disagreement (0-1)", "top-1 label wrong")):
                lo, hi = np.percentile(B[:, j], [2.5, 97.5])
                regs.append({"backbone": nice, "term": term, "coef": beta[j], "lo": lo, "hi": hi, "sig": bool(lo > 0 or hi < 0)})
            for cond, m in (("top-1 right", ~top1_wrong), ("top-1 wrong", top1_wrong),
                            ("7 agree (dis<=2/7)", dis <= 2 / 7), ("7 split (dis>=4/7)", dis >= 4 / 7)):
                regs.append({"backbone": nice, "term": f"mean gain | {cond}", "coef": float(gain[m].mean()),
                             "lo": np.nan, "hi": np.nan, "sig": None, "n": int(m.sum())})

    C, G = pd.DataFrame(rows), pd.DataFrame(regs)
    C.to_csv(RESULTS / "g_copy.csv", index=False)
    G.to_csv(RESULTS / "g_regression.csv", index=False)
    write_md("g_copy_mechanism", [
        "# G -- copy mechanism behind the retrieval split\n",
        f"top-1 neighbour label is wrong for {top1_wrong.mean():.1%} of lines, the majority-of-7 label for "
        f"{maj_wrong.mean():.1%}. Copy effect = agreement with the neighbour label in fs_retr minus in the control "
        "(fs_retr_nolab: same examples, labels hidden). CIs: dialogue bootstrap (2000).\n",
        "## Copy rates and effects\n", md_table(C, floatfmt=".3f"),
        "\n## Per-line retrieval gain (fs_retr - fs_rand correctness)\n", md_table(G, floatfmt=".3f"),
    ])
    print((RESULTS / "g_copy_mechanism.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
