"""
C -- figures and LaTeX tables for the rewritten paper (paper/main.tex). No API calls.

Outputs
  figures/fig_headline.{pdf,png}        WF1 (95% CI) per model: four single prompts, council, CV-tuned vote
  figures/fig_operating_curves.{pdf,png} specialist-vote operating curve per council + council / ablation points
  results/paper_per_class.csv           per-class recall for the main conditions
  results/paper_cost.csv                tokens / calls / USD per utterance
  results/paper_vote.csv                CV-tuned vote numbers (re-computed with the same seed as b_tier_results)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (COND, INK_2, LABELS, LOGS, RESULTS, SERIES, Bootstrapper, load_log, load_subsample,  # noqa: E402
                    metrics, save_fig, setup_matplotlib, specialist_table, wf1)
import a3_operating_curve as a3  # noqa: E402

MODELS = [("LG", "Llama-3.1-8B"), ("QN", "Qwen3-14B\n(no think)"), ("QT", "Qwen3-14B\n(think)"), ("L70", "Llama-3.3-70B")]
SINGLE = [("utt", "utterance only", "o"), ("ctx", "+ context", "s"), ("bio", "+ bio card", "D"), ("ctx+bio", "+ context + bio", "v")]
MUTED = "#9a988f"


def main():
    sub = load_subsample()
    rids, gold, dlg = sub["rid"].values, sub["gold"].values, sub["Dialogue_ID"].values
    boot = Bootstrapper(dlg, 2000, seed=11)
    P = {}

    def pred(cid):
        if cid not in P:
            P[cid] = load_log(LOGS / COND[cid].log).reindex(rids)["pred"].fillna("unknown").values
        return P[cid]

    def wci(p):
        lo, hi = boot.ci(lambda ix: wf1(gold[ix], p[ix]))
        return wf1(gold, p), lo, hi

    # ---------------------------------------------------------------- vote (same procedure/seed as b_tier_results)
    rng = np.random.default_rng(5)
    vote, curves, S_by = [], {}, {}
    for pre, _ in MODELS:
        spec = specialist_table(COND[f"{pre}-council"].log, rids)
        S = a3.class_scores(spec, weighted=True)
        S_by[pre] = S
        curves[pre] = a3.curve(S, gold)
        cv, sd = a3.cv_tuned(S, gold, dlg, "wf1", rng)
        vote.append({"model": pre, "cv_vote_wf1": cv, "cv_sd": sd})
    V = pd.DataFrame(vote).set_index("model")
    V.to_csv(RESULTS / "paper_vote.csv")

    # ---------------------------------------------------------------- figure 1: headline
    plt = setup_matplotlib()
    fig, ax = plt.subplots(figsize=(6.6, 2.7))
    xs = np.arange(len(MODELS))
    offs = np.linspace(-0.3, 0.3, len(SINGLE) + 2)
    for j, (m, lab, mk) in enumerate(SINGLE):
        for i, (pre, _) in enumerate(MODELS):
            w, lo, hi = wci(pred(f"{pre}-{m}"))
            ax.errorbar(xs[i] + offs[j], w, yerr=[[w - lo], [hi - w]], fmt=mk, color=MUTED, ms=4.5, lw=1, capsize=0,
                        mfc="white" if m != "utt" else MUTED, label=lab if i == 0 else None)
    for i, (pre, _) in enumerate(MODELS):
        w, lo, hi = wci(pred(f"{pre}-council"))
        ax.errorbar(xs[i] + offs[-2], w, yerr=[[w - lo], [hi - w]], fmt="o", color=SERIES[0]["color"], ms=6, lw=1.4,
                    capsize=0, label="MOSAIC council" if i == 0 else None)
        ax.errorbar(xs[i] + offs[-1], V.loc[pre, "cv_vote_wf1"], yerr=V.loc[pre, "cv_sd"], fmt="s",
                    color=SERIES[1]["color"], ms=5, lw=1, capsize=0, label="CV-tuned specialist vote" if i == 0 else None)
    ax.set_xticks(xs, [m for _, m in MODELS])
    ax.set_ylabel("weighted F1")
    ax.set_ylim(0.32, 0.70)
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, 1.22), handletextpad=0.3, columnspacing=1.0)
    save_fig(fig, "fig_headline")
    plt.close(fig)

    # ---------------------------------------------------------------- figure 2: operating curves
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.1), sharex=True, sharey=True)
    abl = {"LG": ["LG-rm-all", "LG-norule-inv"], "QT": ["QT-rm-all", "QT-norule-inv"], "QN": ["QN-rm-all"], "L70": ["L70-rm-all"]}
    for ax, (pre, name) in zip(axes, MODELS):
        cur = curves[pre]
        ax.plot(cur["R_neutral"], cur["minority_recall"], color=SERIES[0]["color"], lw=1.4,
                label="specialist vote, neutral bias swept")
        pts = [(f"{pre}-council", "council", SERIES[1]["color"], "s", 6)]
        pts += [(c, "rules removed / inverted", SERIES[2]["color"], "^", 6) for c in abl[pre]]
        pts += [(f"{pre}-utt", "single prompt (utt)", MUTED, "D", 5)]
        seen = set()
        for cid, lab, col, mk, ms in pts:
            m = metrics(gold, pred(cid))
            ax.plot(m["R_neutral"], m["minority_recall"], mk, color=col, ms=ms, mec="white", mew=0.8,
                    label=lab if lab not in seen else None)
            seen.add(lab)
        ax.set_title(name.replace("\n", " "))
        ax.set_xlabel("neutral recall")
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 0.6)
    axes[0].set_ylabel("mean non-neutral recall")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.10))
    fig.tight_layout()
    save_fig(fig, "fig_operating_curves")
    plt.close(fig)

    # ---------------------------------------------------------------- per-class recall
    rows = []
    for pre, _ in MODELS:
        for m in ("utt", "ctx+bio", "council"):
            mm = metrics(gold, pred(f"{pre}-{m}"))
            rows.append({"cid": f"{pre}-{m}", **{l: mm[f"R_{l}"] for l in LABELS}, "wf1": mm["wf1"], "mf1": mm["mf1"],
                         "pred_neutral": float(np.mean(pred(f"{pre}-{m}") == "neutral"))})
    pd.DataFrame(rows).to_csv(RESULTS / "paper_per_class.csv", index=False)

    # ---------------------------------------------------------------- cost
    rows = []
    for pre, _ in MODELS:
        for m in ("utt", "ctx+bio", "council"):
            d = pd.read_csv(LOGS / COND[f"{pre}-{m}"].log, low_memory=False)
            rows.append({"cid": f"{pre}-{m}", "calls": 7 if m == "council" else 1,
                         "prompt_tokens": d["prompt_tokens"].mean(), "completion_tokens": d["completion_tokens"].mean(),
                         "usd_per_1k_utt": 1000 * d["cost_usd"].sum() / len(d)})
    C = pd.DataFrame(rows)
    C.to_csv(RESULTS / "paper_cost.csv", index=False)
    print(V.round(4)); print(pd.DataFrame(rows).round(1).to_string(index=False))
    print(pd.read_csv(RESULTS / "paper_per_class.csv").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
