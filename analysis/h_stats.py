"""
H -- Statistical hygiene for the negative-result claims.

H1  Tuned-bias votes with honest intervals. The neutral bias is tuned INSIDE every bootstrap resample: the resample's
    dialogues are split in two halves (whole dialogues per fold, so no leakage), b is tuned on one half and applied to the
    other and vice versa, giving out-of-fold predictions for the whole resample. CIs and paired differences are then
    percentiles over resamples, so tuning noise is included. Systems: 5-sample self-consistency votes (Tier D) and the
    specialist votes of the four councils (paper RQ3).
H2  Multiple comparisons. Every paired WF1 test (p from the bootstrap SE, normal approximation) is Holm-corrected
    within its family (paper RQ1-5 = Tier B/C; Tier D; Tier E; H1) and across all families together.

Outputs: results/h_stats.md, h_tuned_bias.csv, h_holm.csv
"""
from __future__ import annotations

import sys
from math import erfc, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import COND, LABELS, LOGS, RESULTS, Bootstrapper, load_log, load_subsample, md_table, specialist_table, wf1, write_md  # noqa: E402
import a3_operating_curve as a3  # noqa: E402
import d_self_consistency as d  # noqa: E402

BIASES = np.round(np.arange(-4.0, 4.001, 0.1), 2)
BIASES = BIASES[np.argsort(np.abs(BIASES), kind="stable")]     # ties in the tuning objective -> smallest |b|
NEU = LABELS.index("neutral")
CODE = {l: i for i, l in enumerate(LABELS)}


def enc(a) -> np.ndarray:
    return np.array([CODE.get(x, 7) for x in a], dtype=np.int64)


def fast_wf1(g: np.ndarray, p: np.ndarray) -> float:
    """Weighted F1 over the gold classes (identical to common.wf1 / sklearn weighted), labels encoded 0..7."""
    cm = np.bincount(g * 8 + p, minlength=64).reshape(8, 8)
    tp, pt, gt = np.diag(cm).astype(float), cm.sum(0).astype(float), cm.sum(1).astype(float)
    prec = np.divide(tp, pt, out=np.zeros(8), where=pt > 0)
    rec = np.divide(tp, gt, out=np.zeros(8), where=gt > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(8), where=(prec + rec) > 0)
    return float((f1 * gt).sum() / gt.sum())


def decide_all(S: np.ndarray) -> np.ndarray:
    """(n_bias, n) argmax decisions for every bias on the grid."""
    T = np.repeat(S[None, :, :], len(BIASES), axis=0)
    T[:, :, NEU] += BIASES[:, None]
    return T.argmax(2)


def oof_predictions(S, g, dlg, rng) -> np.ndarray:
    """2-fold over whole dialogues: tune b on one fold, predict the other. Returns encoded predictions."""
    uniq = np.unique(dlg)
    half = rng.choice(uniq, len(uniq) // 2, replace=False)
    A = np.isin(dlg, half)
    out = np.empty(len(g), dtype=np.int64)
    for tr, te in ((A, ~A), (~A, A)):
        D = decide_all(S[tr])
        best = int(np.argmax([fast_wf1(g[tr], D[k]) for k in range(len(BIASES))]))
        T = S[te].copy()
        T[:, NEU] += BIASES[best]
        out[te] = T.argmax(1)
    return out


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def main():
    sub = load_subsample()
    rids, gold_s, dlg = sub["rid"].values, sub["gold"].values, sub["Dialogue_ID"].values
    g = enc(gold_s)
    boot = Bootstrapper(dlg, 2000, seed=11)
    assert abs(fast_wf1(g, g) - 1.0) < 1e-12

    def base(cid):
        c = COND.get(cid)
        return enc(load_log(LOGS / c.log, usecols=[]).reindex(rids)["pred"].fillna("unknown").values) \
            if c is not None and (LOGS / c.log).exists() else None

    # sanity: fast_wf1 == common.wf1
    chk = base("LG-utt")
    assert abs(fast_wf1(g, chk) - wf1(gold_s, np.array([LABELS[i] if i < 7 else "unknown" for i in chk], dtype=object))) < 1e-9

    systems = []
    for pre, (stem, nice) in d.BACKBONES.items():
        for mode, mname in d.MODES.items():
            samples, _ = d.load_samples(stem, mode, rids)
            if len(samples) >= 5:
                systems.append((nice, f"5-sample vote + tuned bias ({mname})", d.vote_counts(samples[:5]),
                                {f"same prompt, temp 0": base(f"{pre}-{mname}"), "council": base(f"{pre}-council"),
                                 "plain majority of 5": enc(d.majority(samples[:5]))}))
        if pre != "G27" and base(f"{pre}-council") is not None:
            spec = specialist_table(COND[f"{pre}-council"].log, rids)
            systems.append((nice, "specialist vote + tuned bias", a3.class_scores(spec, weighted=True),
                            {"council": base(f"{pre}-council"), "utt": base(f"{pre}-utt")}))

    rows, tests = [], []
    for nice, name, S, refs in systems:
        rng = np.random.default_rng(101)
        point = np.mean([fast_wf1(g, oof_predictions(S, g, dlg, rng)) for _ in range(50)])
        vals, dvals = [], {k: [] for k, v in refs.items() if v is not None}
        for ix in boot.samples:
            pr = oof_predictions(S[ix], g[ix], dlg[ix], rng)
            w = fast_wf1(g[ix], pr)
            vals.append(w)
            for k in dvals:
                dvals[k].append(w - fast_wf1(g[ix], refs[k][ix]))
        lo, hi = np.percentile(vals, [2.5, 97.5])
        row = {"backbone": nice, "system": name, "wf1_tuned": point, "lo": lo, "hi": hi}
        for k, dv in dvals.items():
            dv = np.array(dv)
            dpt = point - fast_wf1(g, refs[k])
            dlo, dhi = np.percentile(dv, [2.5, 97.5])
            p = float(erfc(abs(dpt) / dv.std(ddof=1) / sqrt(2)))
            row[f"d_vs_{k}"], row[f"d_vs_{k}_lo"], row[f"d_vs_{k}_hi"] = dpt, dlo, dhi
            tests.append({"family": "H1 tuned-bias votes", "question": f"H1 vs {k}", "test": f"{nice}: {name} - {k}", "d_wf1": dpt,
                          "lo": dlo, "hi": dhi, "p": p})
        rows.append(row)
    H1 = pd.DataFrame(rows)

    # ------------------------------------------------------------ H2 Holm
    b = pd.read_csv(RESULTS / "b_tier_deltas.csv")
    for r in b.itertuples():
        tests.append({"family": "Tier B/C (paper RQ1-5)", "question": str(r.question).split(" ")[0], "test": f"{r.question}: {r.b} - {r.a}", "d_wf1": r.d_wf1,
                      "lo": r.lo, "hi": r.hi, "p": r.p})
    ds = pd.read_csv(RESULTS / "d_sc_deltas.csv")
    dup = ds["vs"].str.startswith("best single") & ds.apply(lambda r: f"({r.prompt})" in r.vs, axis=1)
    for r in ds[~dup].itertuples():                       # 'best single' == 'temp-0 same prompt' is one test, not two
        tests.append({"family": "Tier D self-consistency", "question": "D vs " + r.vs.split(" (")[0], "test": f"{r.backbone} {r.prompt} n={r.n_samples} - {r.vs}",
                      "d_wf1": r.d_wf1, "lo": r.lo, "hi": r.hi, "p": r.p})
    es = pd.read_csv(RESULTS / "e_fs_deltas.csv")
    for r in es.itertuples():
        tests.append({"family": "Tier E few-shot", "question": r.question.split(" ")[0], "test": f"{r.backbone} {r.question}: {r.system}", "d_wf1": r.d_wf1,
                      "lo": r.lo, "hi": r.hi, "p": r.p})
    T = pd.DataFrame(tests)
    T["sig_raw"] = (T["lo"] > 0) | (T["hi"] < 0)
    T["p_holm_family"] = np.nan
    for fam, idx in T.groupby("family").groups.items():
        T.loc[idx, "p_holm_family"] = holm(T.loc[idx, "p"].values)
    T["p_holm_question"] = np.nan                      # narrowest family: one research question / comparison type
    for q, idx in T.groupby("question").groups.items():
        T.loc[idx, "p_holm_question"] = holm(T.loc[idx, "p"].values)
    T["p_holm_all"] = holm(T["p"].values)
    T["survives_question"] = T["p_holm_question"] < 0.05
    T["survives_family"] = T["p_holm_family"] < 0.05
    T["survives_all"] = T["p_holm_all"] < 0.05

    summ = T.groupby("family").agg(tests=("p", "size"), sig_raw=("sig_raw", "sum"), p_lt_05=("p", lambda x: int((x < 0.05).sum())),
                                   holm_question=("survives_question", "sum"), holm_family=("survives_family", "sum"),
                                   holm_all=("survives_all", "sum")).reset_index()
    summ.loc[len(summ)] = ["ALL", len(T), int(T["sig_raw"].sum()), int((T["p"] < 0.05).sum()), int(T["survives_question"].sum()),
                           int(T["survives_family"].sum()), int(T["survives_all"].sum())]
    byq = T.groupby(["family", "question"]).agg(tests=("p", "size"), sig_raw=("sig_raw", "sum"),
                                                holm_question=("survives_question", "sum")).reset_index()

    H1.to_csv(RESULTS / "h_tuned_bias.csv", index=False)
    T.to_csv(RESULTS / "h_holm.csv", index=False)
    keep = T[T["sig_raw"] | (T["p"] < 0.1)].sort_values(["family", "p"])
    write_md("h_stats", [
        "# H -- tuned-bias intervals and multiple comparisons\n",
        "## H1 Tuned-bias votes (bias tuned inside each of 2000 dialogue-bootstrap resamples, 2-fold over whole dialogues)\n",
        md_table(H1, floatfmt=".3f"),
        "\n## H2 Holm correction (p: normal approximation from the bootstrap SE)\n", md_table(summ, floatfmt=".0f"),
        "\nFamilies: per research question / comparison type (narrowest), per tier, and all tests together.\n",
        "\n### Per question\n", md_table(byq, floatfmt=".0f"),
        "\n### Tests significant before correction or with p < 0.10\n",
        md_table(keep[["family", "test", "d_wf1", "lo", "hi", "p", "p_holm_question", "p_holm_family", "p_holm_all", "survives_question", "survives_family", "survives_all"]],
                 floatfmt=".4f"),
    ])
    print((RESULTS / "h_stats.md").read_text(encoding="utf-8")[:5000])


if __name__ == "__main__":
    main()
