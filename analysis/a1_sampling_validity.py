"""
A1 -- Is there an episode-arc / tonal-clustering confound in MELD, and does the
stratified 700-utterance subsample protect against it?

Uses the 8 conditions that were run on the FULL test set (2,610 utterances), so the
"true" WF1 of each condition is known. For several ~700-utterance sampling schemes we
draw many samples and measure how far the sample's numbers land from the full-set
numbers -- for single-condition WF1, for the paired deltas the paper relies on, and
for the ranking of conditions.

Part 1 (arc existence): are emotion labels clustered by episode / season / position
in the dialogue more than chance?  Part 2 (sampling error): bias/variance per scheme.

Outputs: results/a1_sampling_validity.{md,csv}, figures/a1_sampling_error.{pdf,png}
"""
from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, kendalltau

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from common import (COND, LABELS, LOGS, RESULTS, SERIES, INK_2, load_log, load_subsample,  # noqa: E402
                    load_test, md_table, save_fig, setup_matplotlib, wf1, write_md)

FULL_CONDS = ["L-utt", "L-ctx", "L-bio", "L-ctx+bio", "L-council", "L-agg70B", "Q-utt", "Q-ctx"]
KEY_DELTAS = [("L-utt", "L-ctx"), ("L-ctx+bio", "L-council"), ("L-utt", "L-council"),
              ("Q-utt", "Q-ctx"), ("L-council", "L-agg70B")]
TARGET = 700
N_RANDOM = 2000      # draws per random scheme
N_STRATIFIED = 40    # independent annealing runs (each ~20 s)
N_PERM = 5000


# ----------------------------------------------------------------------------- data
def load_full_predictions(test: pd.DataFrame) -> dict[str, np.ndarray]:
    out = {}
    for cid in FULL_CONDS:
        df = load_log(LOGS / COND[cid].log, usecols=[])
        p = df.reindex(test["rid"])["pred"]
        assert p.notna().all(), f"{cid} does not cover the full test set"
        out[cid] = p.values
    return out


# ----------------------------------------------------------------------------- part 1
def tv_distance(a: np.ndarray, b: np.ndarray) -> float:
    return 0.5 * np.abs(a - b).sum()


def arc_tests(test: pd.DataFrame, rng) -> tuple[list[dict], pd.DataFrame]:
    rows = []
    # (a) Episode clustering: are dialogues from the same episode more alike in their
    # emotion mix than dialogues from different episodes?  Permutation test that
    # shuffles dialogues across episodes while keeping episode sizes fixed.
    dlg = test.groupby("Dialogue_ID").agg(S=("Season", "first"), E=("Episode", "first"), n=("gold", "size"))
    dist = pd.crosstab(test["Dialogue_ID"], test["gold"]).reindex(columns=LABELS, fill_value=0)
    dist = dist.div(dist.sum(axis=1), axis=0).loc[dlg.index].values
    ep = (dlg["S"].astype(str) + "_" + dlg["E"].astype(str)).values
    n = len(dist)
    D = 0.5 * np.abs(dist[:, None, :] - dist[None, :, :]).sum(-1)
    iu = np.triu_indices(n, 1)

    def same_minus_diff(labels):
        same = labels[iu[0]] == labels[iu[1]]
        return D[iu][same].mean(), D[iu][~same].mean()

    s_obs, d_obs = same_minus_diff(ep)
    gap_obs = d_obs - s_obs
    gaps = np.array([np.subtract(*same_minus_diff(rng.permutation(ep))[::-1]) for _ in range(N_PERM)])
    rows.append({"test": "episode clustering of dialogue emotion mix (TV distance)",
                 "observed": f"same-episode {s_obs:.3f} vs different-episode {d_obs:.3f} (gap {gap_obs:+.3f})",
                 "null": f"permutation gap mean {gaps.mean():+.3f}, 95th pct {np.percentile(gaps, 95):+.3f}",
                 "p_value": float((np.sum(gaps >= gap_obs) + 1) / (N_PERM + 1))})

    # (b) Season effect on the label distribution
    ct = pd.crosstab(test["Season"], test["gold"]).reindex(columns=LABELS, fill_value=0)
    chi2, p, dof, _ = chi2_contingency(ct)
    cramer = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
    rows.append({"test": "season x emotion (chi-square)", "observed": f"chi2={chi2:.1f}, dof={dof}, Cramer's V={cramer:.3f}",
                 "null": "independence", "p_value": float(p)})

    # (c) Position within dialogue (arc inside a scene)
    pos = test.groupby("Dialogue_ID")["Utterance_ID"].transform(lambda x: x.rank(method="first") - 1)
    length = test.groupby("Dialogue_ID")["Utterance_ID"].transform("size")
    rel = np.where(length > 1, pos / (length - 1).clip(lower=1), 0.0)
    third = pd.cut(rel, [-0.01, 1 / 3, 2 / 3, 1.0], labels=["start", "middle", "end"])
    ct = pd.crosstab(third, test["gold"]).reindex(columns=LABELS, fill_value=0)
    chi2, p, dof, _ = chi2_contingency(ct)
    cramer = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
    rows.append({"test": "position-in-dialogue tercile x emotion (chi-square)",
                 "observed": f"chi2={chi2:.1f}, dof={dof}, Cramer's V={cramer:.3f}", "null": "independence", "p_value": float(p)})
    pos_table = (ct.div(ct.sum(axis=1), axis=0) * 100).round(1).reset_index().rename(columns={"row_0": "position", "index": "position"})
    return rows, pos_table


# ----------------------------------------------------------------------------- part 2
def build_index(test: pd.DataFrame):
    dlg_rows = {d: np.flatnonzero(test["Dialogue_ID"].values == d) for d in test["Dialogue_ID"].unique()}
    dlg = test.groupby("Dialogue_ID").agg(S=("Season", "first"), E=("Episode", "first")).reset_index()
    dlg["ep"] = dlg["S"].astype(str) + "_" + dlg["E"].astype(str)
    ep_rows = {e: np.concatenate([dlg_rows[d] for d in g["Dialogue_ID"]]) for e, g in dlg.groupby("ep")}
    corpus_order = dlg.sort_values(["S", "E", "Dialogue_ID"])["Dialogue_ID"].tolist()
    id_order = sorted(dlg_rows)
    return dlg_rows, ep_rows, corpus_order, id_order


def take_until(units, rows_of, rng=None) -> np.ndarray:
    picked, total = [], 0
    for u in units:
        picked.append(rows_of[u])
        total += len(rows_of[u])
        if total >= TARGET:
            break
    return np.concatenate(picked)


def contiguous(order, rows_of, rng) -> np.ndarray:
    start = rng.integers(len(order))
    return take_until(order[start:] + order[:start], rows_of)


def _stratified_worker(seed: int):
    import generate_meld_subsample as g
    test = pd.read_csv(g.RAW_TEST_CSV)
    dlg_df, x, _ = g.select_dialogues(test, seed=seed, verbose=False)
    return dlg_df.loc[x == 1, "Dialogue_ID"].tolist()


def evaluate_sample(ix, gold, preds, full_wf1, full_rank, full_share) -> dict:
    g = gold[ix]
    w = {c: wf1(g, preds[c][ix]) for c in FULL_CONDS}
    out = {f"err_{c}": w[c] - full_wf1[c] for c in FULL_CONDS}
    for a, b in KEY_DELTAS:
        out[f"derr_{a}>{b}"] = (w[b] - w[a]) - (full_wf1[b] - full_wf1[a])
        out[f"flip_{a}>{b}"] = np.sign(w[b] - w[a]) != np.sign(full_wf1[b] - full_wf1[a])
    out["kendall_tau"] = kendalltau([w[c] for c in FULL_CONDS], full_rank).statistic
    share = pd.Series(g).value_counts(normalize=True).reindex(LABELS, fill_value=0).values
    out["max_class_dev"] = np.abs(share - full_share).max()
    out["neutral_share"] = share[LABELS.index("neutral")]
    out["n_utts"] = len(ix)
    return out


def summarise(scheme: str, draws: list[dict]) -> dict:
    df = pd.DataFrame(draws)
    err = df[[f"err_{c}" for c in FULL_CONDS]].values
    row = {"scheme": scheme, "draws": len(df), "mean_utts": df["n_utts"].mean(),
           "wf1_rmse": float(np.sqrt((err ** 2).mean())),
           "wf1_abs_bias": float(np.abs(err.mean(0)).mean()),
           "wf1_err_p05": float(np.percentile(err, 5)), "wf1_err_p95": float(np.percentile(err, 95)),
           "delta_rmse": float(np.sqrt((df[[c for c in df if c.startswith("derr_")]].values ** 2).mean())),
           "sign_flip_rate": float(df[[c for c in df if c.startswith("flip_")]].values.mean()),
           "kendall_tau_mean": df["kendall_tau"].mean(),
           "max_class_dev_mean": df["max_class_dev"].mean(),
           "neutral_share_sd": df["neutral_share"].std()}
    return row


# ----------------------------------------------------------------------------- main
def main():
    rng = np.random.default_rng(2026)
    test = load_test()
    gold = test["gold"].values
    preds = load_full_predictions(test)
    full_wf1 = {c: wf1(gold, preds[c]) for c in FULL_CONDS}
    full_rank = [full_wf1[c] for c in FULL_CONDS]
    full_share = test["gold"].value_counts(normalize=True).reindex(LABELS).values

    print("Part 1: arc tests ...")
    arc_rows, pos_table = arc_tests(test, rng)

    print("Part 2: sampling schemes ...")
    dlg_rows, ep_rows, corpus_order, id_order = build_index(test)
    dlg_ids, ep_ids = list(dlg_rows), list(ep_rows)
    schemes = {
        "random utterances (breaks dialogues)": lambda: rng.choice(len(test), TARGET, replace=False),
        "random whole dialogues": lambda: take_until(rng.permutation(dlg_ids), dlg_rows),
        "random whole episodes (episode-clustered)": lambda: take_until(rng.permutation(ep_ids), ep_rows),
        "contiguous Dialogue_ID block": lambda: contiguous(id_order, dlg_rows, rng),
        "contiguous season/episode block (corpus order)": lambda: contiguous(corpus_order, dlg_rows, rng),
    }
    args = (gold, preds, full_wf1, full_rank, full_share)
    all_draws, summary = {}, []
    for name, draw in schemes.items():
        all_draws[name] = [evaluate_sample(draw(), *args) for _ in range(N_RANDOM)]
        summary.append(summarise(name, all_draws[name]))
        print(f"  {name}: done")

    print(f"  stratified annealing x{N_STRATIFIED} (parallel) ...")
    with Pool() as pool:
        selections = pool.map(_stratified_worker, range(1, N_STRATIFIED + 1))
    strat = [evaluate_sample(np.concatenate([dlg_rows[d] for d in sel]), *args) for sel in selections]
    all_draws["stratified annealing (ours, other seeds)"] = strat
    summary.append(summarise("stratified annealing (ours, other seeds)", strat))

    sub = load_subsample()
    ours_ix = np.flatnonzero(test["rid"].isin(set(sub["rid"])).values)
    ours = evaluate_sample(ours_ix, *args)
    summary.append({**summarise("our subsample (seed 101)", [ours]), "draws": 1})

    summ = pd.DataFrame(summary)
    summ.to_csv(RESULTS / "a1_sampling_validity.csv", index=False)
    ours_err = pd.DataFrame([{"condition": c, "full_2610": full_wf1[c], "subsample_700": full_wf1[c] + ours[f"err_{c}"],
                              "error": ours[f"err_{c}"]} for c in FULL_CONDS])

    # ---- figure: distribution of WF1 error per scheme (pooled over the 8 conditions)
    plt = setup_matplotlib()
    order = list(all_draws)
    fig, ax = plt.subplots(figsize=(6.2, 2.9))
    s = SERIES[0]
    for i, name in enumerate(order):
        e = pd.DataFrame(all_draws[name])[[f"err_{c}" for c in FULL_CONDS]].values.ravel()
        lo, q1, med, q3, hi = np.percentile(e, [5, 25, 50, 75, 95])
        ax.plot([lo, hi], [i, i], color=s["color"], lw=1.2, solid_capstyle="round")
        ax.plot([q1, q3], [i, i], color=s["color"], lw=4.5, solid_capstyle="round")
        ax.plot([med], [i], marker="o", color="white", mec=s["color"], mew=1.4, ms=5, ls="none")
    e = np.array([ours[f"err_{c}"] for c in FULL_CONDS])
    ax.plot(e, [len(order)] * len(e), marker="D", color=SERIES[1]["color"], ls="none", ms=4.5)
    ax.set_yticks(range(len(order) + 1), order + ["our subsample (8 conditions)"])
    ax.invert_yaxis()
    ax.axvline(0, color=INK_2, lw=0.8)
    ax.set_xlabel("WF1 on ~700-utterance sample minus WF1 on full test set")
    ax.grid(axis="y", visible=False)
    ax.set_title("Sampling error by scheme (bar: 25-75th pct, whisker: 5-95th pct; 8 conditions pooled)", loc="left")
    save_fig(fig, "a1_sampling_error")

    write_md("a1_sampling_validity", [
        "# A1 -- Sampling validity and the episode-arc confound\n",
        f"Full-test-set conditions used: {', '.join(FULL_CONDS)}. Random schemes: {N_RANDOM} draws each; "
        f"stratified: {N_STRATIFIED} independent annealing runs (seeds 1-{N_STRATIFIED}).\n",
        "## Part 1 -- is there clustering / an arc to correct for?\n", md_table(pd.DataFrame(arc_rows), floatfmt=".4g"),
        "\nLabel distribution (%) by position within dialogue:\n", md_table(pos_table, floatfmt=".1f"),
        "\n## Part 2 -- sampling error by scheme\n",
        "`wf1_rmse`: RMSE of per-condition WF1 vs full set. `delta_rmse` / `sign_flip_rate`: error in the paired "
        f"deltas {', '.join(f'{a}->{b}' for a, b in KEY_DELTAS)} and how often the sample gets their sign wrong. "
        "`kendall_tau_mean`: rank agreement of the 8 conditions with the full set.\n",
        md_table(summ),
        "\n## Our subsample vs the full test set\n", md_table(ours_err),
        "\nFigure: `figures/a1_sampling_error.pdf`",
    ])
    print(md_table(pd.DataFrame(arc_rows), floatfmt=".4g"))
    print(md_table(pos_table, floatfmt=".1f"))
    print(md_table(summ))
    print(md_table(ours_err))


if __name__ == "__main__":
    main()
