"""
F -- Split WF1 into its two jobs, for every configuration we ran.

  neutral detection  binary macro-F1 of neutral vs any emotion (an unparsed / out-of-taxonomy answer counts as
                     "not neutral", since it did not say neutral)
  emotion choice     accuracy on lines where BOTH gold and prediction are one of the six emotions:
                     once the model commits to an emotion, does it pick the right one?

Claim tested: within a backbone, council / thinking / sampling / few-shot move neutral detection while emotion
choice stays roughly flat. Reported per backbone: spread (range, sd) of each part across configurations,
paired-bootstrap differences of each part against the zero-shot utt prompt, and the anchor figure
(WF1 vs predicted-neutral rate, gold rate marked).

Outputs: results/f_decomposition.md, f_parts.csv, f_part_deltas.csv, f_spread.csv; figures/fig_neutral_rate.{pdf,png}
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (COND, INK_2, LABELS, LOGS, NON_NEUTRAL, RESULTS, SERIES, Bootstrapper, load_log,  # noqa: E402
                    load_subsample, md_table, save_fig, setup_matplotlib, wf1, write_md)
import d_self_consistency as d  # noqa: E402

FS_DIR = LOGS / "tier_b" / "fs"
FS_MODES = ["fs_retr", "fs_rand", "fs_bal", "fs_retr_nolab"]
AGG_KEYS = ("ctrl", "rm-", "no-prior", "norule", "loo-", "packet")
TYPES = {  # type -> (legend label, style)
    # reference marks in dark ink (not a categorical slot: 4 hues fail the all-pairs check); methods use the
    # three validated slots of common.SERIES, and every type also has its own marker
    "single": ("single prompt (temp 0)", {"color": INK_2, "marker": "o"}),
    "council": ("council", {"color": SERIES[0]["color"], "marker": "s"}),
    "agg": ("aggregator re-run / ablation", {"color": SERIES[0]["color"], "marker": "s", "hollow": True}),
    "sc": ("self-consistency, majority of 5", {"color": SERIES[1]["color"], "marker": "^"}),
    "fs": ("few-shot", {"color": SERIES[2]["color"], "marker": "D"}),
}


def parts(gold, pred):
    gn, pn = gold == "neutral", pred == "neutral"
    f1 = []
    for g, p in ((gn, pn), (~gn, ~pn)):
        tp = np.sum(g & p); prec = tp / max(p.sum(), 1); rec = tp / max(g.sum(), 1)
        f1.append(0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec))
    both = np.isin(gold, NON_NEUTRAL) & np.isin(pred, NON_NEUTRAL)
    return float(np.mean(f1)), float(np.mean(gold[both] == pred[both])) if both.any() else np.nan, int(both.sum())


def configurations(rids):
    """Yield (backbone_prefix, backbone_name, type, name, predictions)."""
    names = {**{p: n for p, (_, n) in d.BACKBONES.items()}}
    for pre, (stem, nice) in d.BACKBONES.items():
        for c in COND.values():
            if not c.cid.startswith(pre + "-") or not (LOGS / c.log).exists():
                continue
            rest = c.cid[len(pre) + 1:]
            typ = "council" if rest == "council" else "agg" if any(k in rest for k in AGG_KEYS) else "single"
            yield pre, nice, typ, rest, load_log(LOGS / c.log, usecols=[]).reindex(rids)["pred"].fillna("unknown").values
        for mode, mname in d.MODES.items():
            samples, _ = d.load_samples(stem, mode, rids)
            if len(samples) >= 5:
                yield pre, nice, "sc", f"sc5-{mname}", d.majority(samples[:5])
        for mode in FS_MODES:
            path = FS_DIR / f"{stem}_{mode}.csv"
            if path.exists():
                yield pre, nice, "fs", mode, load_log(path, usecols=[]).reindex(rids)["pred"].fillna("unknown").values


def main():
    sub = load_subsample()
    rids, gold, dlg = sub["rid"].values, sub["gold"].values, sub["Dialogue_ID"].values
    gold_neutral = float(np.mean(gold == "neutral"))
    boot = Bootstrapper(dlg, 2000, seed=11)

    rows, P = [], {}
    for pre, nice, typ, name, p in configurations(rids):
        nd, ec, n_both = parts(gold, p)
        P[(pre, name)] = p
        rows.append({"backbone": nice, "pre": pre, "type": typ, "config": name, "wf1": wf1(gold, p),
                     "pred_neutral": float(np.mean(p == "neutral")), "neutral_detection_f1": nd,
                     "emotion_choice_acc": ec, "n_both_emotion": n_both})
    T = pd.DataFrame(rows)

    # spread within backbone (all configs, and the main methods only)
    spread = []
    for (pre, nice), g in T.groupby(["pre", "backbone"], sort=False):
        for scope, gg in (("all configurations", g), ("main methods (no aggregator ablations)", g[g["type"] != "agg"])):
            spread.append({"backbone": nice, "scope": scope, "n_configs": len(gg),
                           "nd_range": gg["neutral_detection_f1"].max() - gg["neutral_detection_f1"].min(),
                           "nd_sd": gg["neutral_detection_f1"].std(),
                           "ec_range": gg["emotion_choice_acc"].max() - gg["emotion_choice_acc"].min(),
                           "ec_sd": gg["emotion_choice_acc"].std(),
                           "pred_neutral_range": gg["pred_neutral"].max() - gg["pred_neutral"].min(),
                           "corr_wf1_nd": gg["wf1"].corr(gg["neutral_detection_f1"]),
                           "corr_wf1_ec": gg["wf1"].corr(gg["emotion_choice_acc"]),
                           "corr_wf1_absdev_neutral_rate": gg["wf1"].corr((gg["pred_neutral"] - gold_neutral).abs())})
    S = pd.DataFrame(spread)

    # paired differences of each part vs zero-shot utt, for the main methods
    deltas = []
    for (pre, name), p in P.items():
        ref = P.get((pre, "utt"))
        typ = T[(T["pre"] == pre) & (T["config"] == name)]["type"].iloc[0]
        if ref is None or name == "utt" or typ == "agg":
            continue
        out = {"backbone": T[T["pre"] == pre]["backbone"].iloc[0], "config": name, "type": typ}
        for k, f in (("nd", lambda ix, q: parts(gold[ix], q[ix])[0]), ("ec", lambda ix, q: parts(gold[ix], q[ix])[1]),
                     ("wf1", lambda ix, q: wf1(gold[ix], q[ix]))):
            full = np.arange(len(gold))
            out[f"d_{k}"] = f(full, p) - f(full, ref)
            lo, hi = boot.ci(lambda ix: f(ix, p) - f(ix, ref))
            out[f"{k}_lo"], out[f"{k}_hi"], out[f"{k}_sig"] = lo, hi, bool(lo > 0 or hi < 0)
        # emotion choice on a COMMON line set (gold and both predictions are emotions): removes the selection effect
        # of a lower neutral rate committing on harder lines
        common = np.isin(gold, NON_NEUTRAL) & np.isin(p, NON_NEUTRAL) & np.isin(ref, NON_NEUTRAL)
        hit_p, hit_r = (p == gold) & common, (ref == gold) & common

        def ecc(ix):
            n = common[ix].sum()
            return (hit_p[ix].sum() - hit_r[ix].sum()) / n if n else 0.0
        out["n_common"] = int(common.sum())
        out["d_ec_common"] = ecc(np.arange(len(gold)))
        lo, hi = boot.ci(ecc)
        out["ecc_lo"], out["ecc_hi"], out["ecc_sig"] = lo, hi, bool(lo > 0 or hi < 0)
        deltas.append(out)
    D = pd.DataFrame(deltas)

    # ------------------------------------------------------------ anchor figure
    plt = setup_matplotlib()
    pres = list(dict.fromkeys(T["pre"]))
    fig, axes = plt.subplots(1, len(pres), figsize=(7.2, 2.35), sharey=True)
    for ax, pre in zip(np.atleast_1d(axes), pres):
        g = T[T["pre"] == pre]
        ax.axvline(gold_neutral, color=INK_2, lw=0.8, ls=(0, (3, 2)), zorder=1)
        for typ in ("agg", "single", "sc", "fs", "council"):
            gg = g[g["type"] == typ]
            if gg.empty:
                continue
            st = TYPES[typ][1]
            ax.scatter(gg["pred_neutral"], gg["wf1"], s=22 if typ != "council" else 34, marker=st["marker"],
                       facecolors="none" if st.get("hollow") else st["color"], edgecolors=st["color"] if st.get("hollow") else "white",
                       linewidths=0.9 if st.get("hollow") else 0.6, zorder=3, label=TYPES[typ][0])
        u = g[g["config"] == "utt"]
        if len(u):
            ax.annotate("utt", (u["pred_neutral"].iloc[0], u["wf1"].iloc[0]), xytext=(4, 3), textcoords="offset points",
                        fontsize=7, color=INK_2)
        ax.set_title(g["backbone"].iloc[0].replace("Qwen3-14B ", "Qwen3-14B\n"), fontsize=8)
        ax.set_xlim(0.05, 0.95)
        ax.set_xticks([0.2, 0.5, 0.8])
        ax.set_xlabel("predicted neutral")
    np.atleast_1d(axes)[0].set_ylabel("weighted F1")
    h, l = np.atleast_1d(axes)[0].get_legend_handles_labels()
    for ax in np.atleast_1d(axes)[1:]:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh); l.append(ll)
    fig.legend(h, l, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.12), handletextpad=0.3, columnspacing=1.0)
    fig.text(0.995, 0.01, f"dashed: gold neutral rate ({gold_neutral:.0%})", ha="right", fontsize=7, color=INK_2)
    fig.tight_layout()
    save_fig(fig, "fig_neutral_rate")

    for name, df in (("parts", T), ("part_deltas", D), ("spread", S)):
        df.to_csv(RESULTS / f"f_{name}.csv", index=False)
    write_md("f_decomposition", [
        "# F -- WF1 split into neutral detection and emotion choice\n",
        f"Neutral detection: binary macro-F1 (neutral vs any emotion). Emotion choice: accuracy where gold and prediction "
        f"are both one of the six emotions. Gold neutral rate {gold_neutral:.3f}. CIs: dialogue bootstrap (2000).\n",
        "## Spread within each backbone\n", md_table(S, floatfmt=".3f"),
        "\n## Paired differences vs zero-shot utt (nd = neutral detection, ec = emotion choice)\n", md_table(D, floatfmt=".3f"),
        "\n## Every configuration\n", md_table(T.drop(columns=["pre"]), floatfmt=".3f"),
    ])
    print((RESULTS / "f_decomposition.md").read_text(encoding="utf-8")[:6000])


if __name__ == "__main__":
    main()
