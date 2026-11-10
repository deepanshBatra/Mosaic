"""
A3 -- Neutral vs minority-class operating curve, built from cached specialist outputs.

A parameter-free stand-in for the aggregator: score each class by the summed confidence
of the specialists voting for it, add a bias b to the neutral score, predict the argmax.
Sweeping b traces the neutral-recall / minority-recall trade-off available from the
specialists' votes alone. The actual aggregator runs (council, 70B aggregator, rule
inversion) and the single-prompt baselines are placed on the same axes.

Questions answered:
  * Is "conservative bias" a point on a trade-off curve (a policy setting) or a loss?
  * Do aggregator runs sit on, above or below the vote frontier?
  * What does an honestly tuned bias achieve? (b chosen on half the dialogues,
    evaluated on the other half, repeated)

Outputs: results/a3_operating_curve.{md,csv}, figures/a3_operating_curve.{pdf,png}
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (COND, LABELS, LOGS, RESULTS, SERIES, SPECIALISTS, INK_2, load_log, load_subsample,  # noqa: E402
                    md_table, metrics, predictions, save_fig, setup_matplotlib, specialist_table, write_md)

MODELS = {
    "Llama-3.1-8B": {"packets": "llama3.1_8b_mosaic_council.csv",
                     "aggregators": ["L-council", "L-agg70B", "L-norule"],
                     "single": ["L-utt", "L-ctx", "L-ctx+bio"]},
    "Qwen3-VL-8B-Thinking": {"packets": "qwen3_8b_mosaic_council_subset.csv",
                             "aggregators": ["Q-council", "Q-norule"],
                             "single": ["Q-utt", "Q-ctx"]},
}
BIASES = np.round(np.arange(-4.0, 4.01, 0.05), 2)
N_CV = 200
# label placement (points, points, alignment) to avoid collisions in the figure
LABEL_OFFSETS = {"L-ctx+bio": (0, -11, "center"), "L-ctx": (0, 5, "center"), "L-norule": (6, 0, "left"),
                 "Q-utt": (6, 2, "left"), "Q-council": (-7, 3, "right"), "Q-ctx": (6, 2, "left")}
NEUTRAL = LABELS.index("neutral")


def class_scores(spec: pd.DataFrame, weighted: bool) -> np.ndarray:
    S = np.zeros((len(spec), len(LABELS)))
    for a in SPECIALISTS:
        lab = spec[f"{a}_label"].values
        w = spec[f"{a}_conf"].clip(0, 1).values if weighted else np.ones(len(spec))
        for k, l in enumerate(LABELS):
            S[:, k] += np.where(lab == l, w, 0.0)
    return S


def decide(S: np.ndarray, b: float) -> np.ndarray:
    T = S.copy()
    T[:, NEUTRAL] += b
    return np.array(LABELS, dtype=object)[T.argmax(1)]   # ties -> earlier label in LABELS order


def curve(S, gold, ix=None):
    ix = np.arange(len(gold)) if ix is None else ix
    rows = []
    for b in BIASES:
        m = metrics(gold[ix], decide(S[ix], b))
        rows.append({"bias": b, "R_neutral": m["R_neutral"], "minority_recall": m["minority_recall"],
                     "wf1": m["wf1"], "mf1": m["mf1"], "acc": m["acc"]})
    return pd.DataFrame(rows)


def frontier_gap(cur: pd.DataFrame, rn: float, mr: float) -> float:
    """Minority recall of the point minus the vote curve's minority recall at the same neutral recall."""
    c = cur.sort_values("R_neutral").drop_duplicates("R_neutral")
    return float(mr - np.interp(rn, c["R_neutral"], c["minority_recall"]))


def cv_tuned(S, gold, dialogues, objective: str, rng) -> tuple[float, float]:
    """Pick b on a random half of the dialogues, score on the other half. Returns (mean, sd)."""
    uniq = np.unique(dialogues)
    scores = []
    for _ in range(N_CV):
        half = set(rng.choice(uniq, len(uniq) // 2, replace=False))
        tr = np.flatnonzero(np.isin(dialogues, list(half)))
        te = np.flatnonzero(~np.isin(dialogues, list(half)))
        best = curve(S, gold, tr).sort_values(objective, ascending=False).iloc[0]["bias"]
        scores.append(metrics(gold[te], decide(S[te], best))[objective])
    return float(np.mean(scores)), float(np.std(scores))


def main():
    rng = np.random.default_rng(7)
    sub = load_subsample()
    rids, gold, dlg = sub["rid"].values, sub["gold"].values, sub["Dialogue_ID"].values

    points, summary, curves = [], [], {}
    for model, cfg in MODELS.items():
        spec = specialist_table(cfg["packets"], rids)
        for weighted in (False, True):
            S = class_scores(spec, weighted)
            cur = curve(S, gold)
            kind = "confidence-weighted vote" if weighted else "count vote"
            cur.insert(0, "model", model)
            cur.insert(1, "vote", kind)
            curves[(model, kind)] = cur
            b0 = cur.loc[cur["bias"].abs().idxmin()]
            for objective in ("wf1", "mf1"):
                mean, sd = cv_tuned(S, gold, dlg, objective, rng)
                best = cur.sort_values(objective, ascending=False).iloc[0]
                summary.append({"model": model, "vote": kind, "objective": objective,
                                "untuned_b0": b0[objective], "cv_tuned_mean": mean, "cv_tuned_sd": sd,
                                "test_oracle_best": best[objective], "oracle_bias": best["bias"]})
        cw = curves[(model, "confidence-weighted vote")]
        for cid in cfg["aggregators"] + cfg["single"]:
            p = predictions(cid, rids)
            if p is None:
                continue
            m = metrics(gold, p)
            points.append({"model": model, "cid": cid, "kind": "aggregator" if cid in cfg["aggregators"] else "single prompt",
                           "R_neutral": m["R_neutral"], "minority_recall": m["minority_recall"], "wf1": m["wf1"], "mf1": m["mf1"],
                           "gap_to_vote_frontier": frontier_gap(cw, m["R_neutral"], m["minority_recall"])})

    P, Sm = pd.DataFrame(points), pd.DataFrame(summary)
    C = pd.concat(curves.values(), ignore_index=True)
    C.to_csv(RESULTS / "a3_operating_curve_points.csv", index=False)
    P.to_csv(RESULTS / "a3_operating_curve.csv", index=False)
    Sm.to_csv(RESULTS / "a3_vote_tuning.csv", index=False)

    # ------------------------------------------------------------------ figure
    plt = setup_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.0), sharey=True)
    for ax, (model, cfg) in zip(axes, MODELS.items()):
        cw = curves[(model, "confidence-weighted vote")]
        ax.plot(cw["R_neutral"], cw["minority_recall"], color=SERIES[0]["color"], ls="-", lw=1.6,
                label="specialist vote, neutral bias swept")
        b0 = cw.loc[cw["bias"].abs().idxmin()]
        ax.plot(b0["R_neutral"], b0["minority_recall"], marker="o", color=SERIES[0]["color"], ms=5, ls="none")
        ax.annotate("plain vote (b=0)", (b0["R_neutral"], b0["minority_recall"]), xytext=(-6, -10),
                    textcoords="offset points", fontsize=7, color=INK_2, ha="right")
        for _, r in P[P["model"] == model].iterrows():
            s = SERIES[1] if r["kind"] == "aggregator" else SERIES[2]
            ax.plot(r["R_neutral"], r["minority_recall"], marker=s["marker"], color=s["color"], ms=6, ls="none",
                    mec="white", mew=0.8)
            dx, dy, ha = LABEL_OFFSETS.get(r["cid"], (5, 3, "left"))
            ax.annotate(r["cid"], (r["R_neutral"], r["minority_recall"]), xytext=(dx, dy), textcoords="offset points",
                        fontsize=7, color=INK_2, ha=ha)
        ax.set_title(model, loc="left")
        ax.set_xlabel("neutral recall")
        ax.set_xlim(0, 1.02)
    axes[0].set_ylabel("mean recall, 6 non-neutral classes")
    handles = [plt.Line2D([], [], color=SERIES[0]["color"], lw=1.6, label="specialist vote, neutral bias swept"),
               plt.Line2D([], [], color=SERIES[1]["color"], marker="s", ls="none", label="aggregator runs"),
               plt.Line2D([], [], color=SERIES[2]["color"], marker="^", ls="none", label="single-prompt baselines")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save_fig(fig, "a3_operating_curve")

    write_md("a3_operating_curve", [
        "# A3 -- Neutral vs minority-class operating curve\n",
        "Vote rule: each class scored by the (confidence-weighted or count) votes of the 6 specialists; a bias b is "
        "added to neutral; argmax wins (ties -> earlier label in alphabetical order). b in [-4, 4].\n",
        "## Where each system sits\n",
        "`gap_to_vote_frontier` > 0: the system recovers more minority recall than the specialist vote does at the "
        "same neutral recall (it adds information); < 0: it sits below the curve (it loses information).\n",
        md_table(P, floatfmt=".3f"),
        "\n## What a vote achieves\n",
        f"`untuned_b0`: plain vote. `cv_tuned_mean`: b chosen on a random half of the dialogues, scored on the other "
        f"half ({N_CV} repeats) -- an honest number. `test_oracle_best`: b tuned on the test set itself (upper bound, "
        "not reportable as a result).\n",
        md_table(Sm, floatfmt=".4f"),
        "\nFigure: `figures/a3_operating_curve.pdf`. Full curves: `a3_operating_curve_points.csv`.",
    ])
    print(md_table(P, floatfmt=".3f"))
    print(md_table(Sm, floatfmt=".4f"))


if __name__ == "__main__":
    main()
