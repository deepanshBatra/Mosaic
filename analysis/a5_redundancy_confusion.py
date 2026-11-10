"""
A5 -- Specialist redundancy and confusion matrices.

  * pairwise Cohen's kappa between specialists' labels (do they say the same thing?)
  * pairwise correlation of their correctness (do they fail on the same utterances?)
  * per-specialist predicted-neutral share and neutral recall
  * row-normalised confusion matrices for the key conditions (where does neutral go?)

Outputs: results/a5_redundancy_confusion.md, results/a5_confusion_<cid>.csv,
         figures/a5_confusion.{pdf,png}
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (LABELS, RESULTS, SPECIALISTS, SPECIALIST_SHORT, INK, load_subsample, md_table,  # noqa: E402
                    predictions, save_fig, setup_matplotlib, specialist_table, write_md)

COUNCILS = {"Llama council": "llama3.1_8b_mosaic_council.csv", "Qwen council": "qwen3_8b_mosaic_council_subset.csv"}
CONFUSION = ["L-utt", "L-ctx", "L-council", "Q-ctx", "Q-council"]
FIG_CONFUSION = ["L-utt", "L-ctx", "L-council", "Q-council"]
ABBR = {"anger": "ang", "disgust": "dis", "fear": "fea", "joy": "joy", "neutral": "neu", "sadness": "sad", "surprise": "sur"}


def pairwise(spec: pd.DataFrame, gold: np.ndarray):
    short = [SPECIALIST_SHORT[a] for a in SPECIALISTS]
    K = pd.DataFrame(np.eye(len(SPECIALISTS)), index=short, columns=short)
    E = K.copy()
    ok = {a: (spec[f"{a}_label"].values == gold).astype(float) for a in SPECIALISTS}
    for i, a in enumerate(SPECIALISTS):
        for j, b in enumerate(SPECIALISTS):
            if j <= i:
                continue
            K.iloc[i, j] = K.iloc[j, i] = cohen_kappa_score(spec[f"{a}_label"], spec[f"{b}_label"])
            E.iloc[i, j] = E.iloc[j, i] = np.corrcoef(ok[a], ok[b])[0, 1]
    return K.reset_index(names="specialist"), E.reset_index(names="specialist")


def confusion(gold, pred) -> pd.DataFrame:
    cm = pd.crosstab(pd.Categorical(gold, LABELS), pd.Categorical(pred, LABELS + ["unknown"]), dropna=False)
    cm = cm.loc[LABELS, LABELS]  # unknown predictions are <0.5% everywhere; dropped from the display
    return cm


def main():
    sub = load_subsample()
    gold, rids = sub["gold"].values, sub["rid"].values
    sections = ["# A5 -- Specialist redundancy and confusion matrices\n"]
    for name, log in COUNCILS.items():
        spec = specialist_table(log, rids)
        K, E = pairwise(spec, gold)
        prof = pd.DataFrame([{"specialist": SPECIALIST_SHORT[a],
                              "acc": (spec[f"{a}_label"].values == gold).mean(),
                              "pred_neutral_share": (spec[f"{a}_label"].values == "neutral").mean(),
                              "neutral_recall": (spec[f"{a}_label"].values[gold == "neutral"] == "neutral").mean(),
                              "mean_confidence": spec[f"{a}_conf"].mean()} for a in SPECIALISTS])
        off = K.set_index("specialist").values[np.triu_indices(len(SPECIALISTS), 1)]
        sections += [f"## {name}\n",
                     f"Mean pairwise kappa {off.mean():.3f} (min {off.min():.3f}, max {off.max():.3f}). "
                     "Gold neutral share is 0.481.\n",
                     md_table(prof, floatfmt=".3f"),
                     "\nCohen's kappa between specialist labels:\n", md_table(K, floatfmt=".2f"),
                     "\nCorrelation of correctness (1 = fail on exactly the same utterances):\n", md_table(E, floatfmt=".2f"), ""]

    cms = {}
    for cid in CONFUSION:
        p = predictions(cid, rids)
        if p is None:
            continue
        cm = confusion(gold, p)
        cms[cid] = cm
        cm.to_csv(RESULTS / f"a5_confusion_{cid}.csv")
        norm = (cm.div(cm.sum(axis=1), axis=0) * 100).round(1)
        norm.index.name = "gold \\ pred"
        sections += [f"## Confusion (row %, gold -> predicted): {cid}\n", md_table(norm.reset_index(), floatfmt=".1f"), ""]

    plt = setup_matplotlib()
    fig, axes = plt.subplots(1, len(FIG_CONFUSION), figsize=(7.2, 2.3), sharey=True)
    for ax, cid in zip(axes, FIG_CONFUSION):
        cm = cms[cid]
        norm = cm.div(cm.sum(axis=1), axis=0).values
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(LABELS)):
            for j in range(len(LABELS)):
                if norm[i, j] >= 0.15:
                    ax.text(j, i, f"{norm[i, j] * 100:.0f}", ha="center", va="center", fontsize=6,
                            color="white" if norm[i, j] > 0.55 else INK)
        ax.set_xticks(range(len(LABELS)), [ABBR[l] for l in LABELS], rotation=90)
        ax.set_yticks(range(len(LABELS)), [ABBR[l] for l in LABELS])
        ax.grid(False)
        ax.set_title(cid, loc="left")
        ax.set_xlabel("predicted")
    axes[0].set_ylabel("gold")
    fig.tight_layout()
    save_fig(fig, "a5_confusion")
    write_md("a5_redundancy_confusion", sections + ["Figure: `figures/a5_confusion.pdf` (cells >= 15% labelled)."])
    print("\n".join(sections))


if __name__ == "__main__":
    main()
