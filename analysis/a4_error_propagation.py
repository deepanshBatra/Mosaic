"""
A4 -- Error propagation through the council's prior-prediction feedback loop.

The council aggregator receives its OWN previous prediction for the dialogue
(`prior_council_result`). Single-prompt baselines get no such feedback, so they give
the natural level of error correlation that comes from dialogue difficulty alone.

Per condition, on the 700-utterance subsample (dialogues ordered by Utterance_ID):
  * accuracy by position in the dialogue
  * P(error_t | error_{t-1}) - P(error_t | correct_{t-1})       ("error lift")
  * prediction persistence P(pred_t = pred_{t-1}) vs gold persistence
  * sticky errors: P(pred_t = pred_{t-1} | gold_t != gold_{t-1})
and dialogue-bootstrap CIs for council-minus-baseline differences.

Outputs: results/a4_error_propagation.{md,csv}, figures/a4_accuracy_by_position.{pdf,png}
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (SERIES, Bootstrapper, load_subsample, md_table, predictions, save_fig,  # noqa: E402
                    setup_matplotlib, write_md)

CONDS = ["L-utt", "L-ctx", "L-ctx+bio", "L-council", "L-agg70B", "Q-utt", "Q-ctx", "Q-council"]
PAIRS = [("L-ctx+bio", "L-council"), ("L-ctx", "L-council"), ("L-utt", "L-council"),
         ("Q-ctx", "Q-council"), ("Q-utt", "Q-council")]
BUCKETS = [(0, 0, "1st"), (1, 1, "2nd"), (2, 2, "3rd"), (3, 5, "4th-6th"), (6, 99, "7th+")]


def sequence_stats(gold, pred, prev_ok, has_prev, ix=None):
    """Statistics over utterances that have a predecessor in the same dialogue."""
    m = has_prev if ix is None else has_prev[ix]
    g = gold if ix is None else gold[ix]
    p = pred if ix is None else pred[ix]
    pp = prev_ok["pred_prev"] if ix is None else prev_ok["pred_prev"][ix]
    gp = prev_ok["gold_prev"] if ix is None else prev_ok["gold_prev"][ix]
    err, err_prev = (p != g)[m], (pp != gp)[m]
    out = {
        "P_err_given_prev_err": err[err_prev].mean() if err_prev.any() else np.nan,
        "P_err_given_prev_ok": err[~err_prev].mean() if (~err_prev).any() else np.nan,
        "pred_persistence": (p == pp)[m].mean(),
        "gold_persistence": (g == gp)[m].mean(),
    }
    changed = (g != gp)[m]
    out["sticky_error_rate"] = (p == pp)[m][changed].mean()
    out["error_lift"] = out["P_err_given_prev_err"] - out["P_err_given_prev_ok"]
    out["excess_persistence"] = out["pred_persistence"] - out["gold_persistence"]
    return out


def main():
    sub = load_subsample().sort_values(["Dialogue_ID", "Utterance_ID"]).reset_index(drop=True)
    gold = sub["gold"].values
    pos = sub.groupby("Dialogue_ID").cumcount().values
    has_prev = pos > 0
    prev_index = np.where(has_prev, np.arange(len(sub)) - 1, 0)
    boot = Bootstrapper(sub["Dialogue_ID"].values, 2000, seed=3)

    preds = {c: predictions(c, sub["rid"]) for c in CONDS}
    preds = {c: p for c, p in preds.items() if p is not None}
    ctx = {c: {"pred_prev": p[prev_index], "gold_prev": gold[prev_index]} for c, p in preds.items()}

    rows, pos_rows = [], []
    for c, p in preds.items():
        s = sequence_stats(gold, p, ctx[c], has_prev)
        rows.append({"cid": c, "acc": (p == gold).mean(), **s})
        for lo, hi, name in BUCKETS:
            m = (pos >= lo) & (pos <= hi)
            pos_rows.append({"cid": c, "position": name, "n": int(m.sum()), "acc": (p[m] == gold[m]).mean()})

    diff_rows = []
    for a, b in PAIRS:
        if a not in preds or b not in preds:
            continue
        for stat in ("error_lift", "excess_persistence", "sticky_error_rate"):
            f = lambda ix, s=stat: (sequence_stats(gold, preds[b], ctx[b], has_prev, ix)[s]
                                    - sequence_stats(gold, preds[a], ctx[a], has_prev, ix)[s])
            d = f(np.arange(len(sub)))
            lo, hi = boot.ci(f)
            diff_rows.append({"baseline": a, "council": b, "statistic": stat, "council_minus_baseline": d,
                              "ci_lo": lo, "ci_hi": hi, "sig": bool(lo > 0 or hi < 0)})

    R, Pp, D = pd.DataFrame(rows), pd.DataFrame(pos_rows), pd.DataFrame(diff_rows)
    R.to_csv(Path(__file__).resolve().parent / "results" / "a4_error_propagation.csv", index=False)
    Pw = Pp.pivot(index="cid", columns="position", values="acc")[[b[2] for b in BUCKETS]].reindex(list(preds)).reset_index()
    counts = Pp.drop_duplicates("position").set_index("position")["n"].reindex([b[2] for b in BUCKETS])

    # ------------------------------------------------------------------ figure
    plt = setup_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.7), sharey=True)
    groups = [("Llama-3.1-8B", ["L-utt", "L-ctx+bio", "L-council"]), ("Qwen3-VL-8B-Thinking", ["Q-utt", "Q-ctx", "Q-council"])]
    x = np.arange(len(BUCKETS))
    for ax, (title, cids) in zip(axes, groups):
        for s, c in zip(SERIES, cids):
            if c not in preds:
                continue
            y = Pp[Pp["cid"] == c].set_index("position")["acc"].reindex([b[2] for b in BUCKETS]).values
            ax.plot(x, y, color=s["color"], marker=s["marker"], ls=s["ls"], label=c)
        ax.set_xticks(x, [f"{b[2]}\n(n={counts[b[2]]})" for b in BUCKETS])
        ax.set_title(title, loc="left")
        ax.set_xlim(-0.2, len(BUCKETS) - 0.8)
        ax.legend(loc="lower left")
    axes[0].set_ylabel("accuracy")
    axes[0].set_xlabel("utterance position in dialogue")
    axes[1].set_xlabel("utterance position in dialogue")
    fig.tight_layout()
    save_fig(fig, "a4_accuracy_by_position")

    write_md("a4_error_propagation", [
        "# A4 -- Error propagation through the prior-prediction feedback loop\n",
        "Only councils (L-council, L-agg70B, Q-council) feed their previous prediction forward. Single-prompt "
        "rows show how correlated errors are from dialogue difficulty alone.\n",
        "`error_lift` = P(err | prev err) - P(err | prev ok). `excess_persistence` = P(pred_t = pred_{t-1}) - "
        "P(gold_t = gold_{t-1}). `sticky_error_rate` = P(pred_t = pred_{t-1} | gold changed).\n",
        md_table(R, floatfmt=".3f"),
        "\n## Council minus baseline (dialogue bootstrap, 2000 resamples)\n", md_table(D, floatfmt=".3f"),
        "\n## Accuracy by position in dialogue\n", md_table(Pw, floatfmt=".3f"),
        "\nFigure: `figures/a4_accuracy_by_position.pdf`",
    ])
    print(md_table(R, floatfmt=".3f"))
    print(md_table(D, floatfmt=".3f"))
    print(md_table(Pw, floatfmt=".3f"))


if __name__ == "__main__":
    main()
