"""
A2 -- Aggregator faithfulness: what does the aggregator do with its specialists' votes?

For each council run (and the aggregator-only rule ablations, which reuse the same
cached specialist packets):
  * how often the final label equals the specialists' plurality label
  * accuracy when it follows vs overrides the plurality, and the net value of overrides
  * direction of overrides (towards / away from neutral)
  * per-specialist agreement with the final label ("who does the aggregator side with")
  * whether the self-reported `dominant_agent` actually holds the final label
  * headroom: on rows the aggregator gets wrong, how often a specialist / the plurality was right

Outputs: results/a2_aggregator_faithfulness.{md,csv}
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (COND, LOGS, RESULTS, SPECIALISTS, SPECIALIST_SHORT, load_log, load_subsample,  # noqa: E402
                    md_table, specialist_table, write_md)

# run id -> log whose specialist packets the aggregator actually saw
RUNS = {
    "L-council": "llama3.1_8b_mosaic_council.csv",
    "L-agg70B": "llama3.3_70b_aggregator_mosaic_council.csv",
    "L-norule": "llama3.1_8b_mosaic_council.csv",
    "Q-council": "qwen3_8b_mosaic_council_subset.csv",
    "Q-norule": "qwen3_8b_mosaic_council_subset.csv",
}


def plurality(row_labels: list[str]) -> tuple[str, int, bool]:
    """(label, votes, tie). Ties are broken towards neutral, else alphabetically --
    the same rule as the specialist-vote baseline in paper_tables.py."""
    c = Counter(row_labels).most_common()
    top = [l for l, n in c if n == c[0][1]]
    lab = top[0] if len(top) == 1 else ("neutral" if "neutral" in top else sorted(top)[0])
    return lab, c[0][1], len(top) > 1


def analyse(run: str, packet_log: str, sub: pd.DataFrame) -> tuple[dict, list[dict]]:
    rids = sub["rid"].values
    gold = sub["gold"].values
    log = load_log(LOGS / COND[run].log, usecols=["dominant_agent"]).reindex(rids)
    final = log["pred"].fillna("unknown").values
    ok = ~log["api_fail"].fillna(True).astype(bool).values
    spec = specialist_table(packet_log, rids)
    labels = np.stack([spec[f"{a}_label"].values for a in SPECIALISTS], axis=1)

    plur = [plurality(list(r)) for r in labels]
    plab = np.array([p[0] for p in plur])
    votes = np.array([p[1] for p in plur])
    unanimous = votes == len(SPECIALISTS)
    m = ok  # exclude silent-fallback rows from every statistic
    follow = (final == plab) & m
    override = (final != plab) & m
    agg_ok, plur_ok = final == gold, plab == gold
    any_ok = (labels == gold[:, None]).any(1)

    summary = {
        "run": run, "n": int(m.sum()),
        "acc_aggregator": agg_ok[m].mean(), "acc_plurality": plur_ok[m].mean(),
        "follow_rate": follow.sum() / m.sum(),
        "acc_when_follow": agg_ok[follow].mean(),
        "override_rate": override.sum() / m.sum(),
        "acc_when_override": agg_ok[override].mean() if override.any() else np.nan,
        "plurality_acc_on_overrides": plur_ok[override].mean() if override.any() else np.nan,
        "overrides_helpful": int((override & agg_ok & ~plur_ok).sum()),
        "overrides_harmful": int((override & ~agg_ok & plur_ok).sum()),
        "overrides_both_wrong": int((override & ~agg_ok & ~plur_ok).sum()),
        "override_to_neutral": int((override & (final == "neutral")).sum()),
        "override_from_neutral": int((override & (plab == "neutral")).sum()),
        "unanimous_rate": unanimous[m].mean(),
        "follow_when_unanimous": (final == plab)[unanimous & m].mean(),
        "acc_when_unanimous": agg_ok[unanimous & m].mean(),
        "wrong_rows_with_some_specialist_right": any_ok[~agg_ok & m].mean(),
        "wrong_rows_with_plurality_right": plur_ok[~agg_ok & m].mean(),
    }
    summary["net_override_gain_pts"] = 100 * (summary["overrides_helpful"] - summary["overrides_harmful"]) / m.sum()

    # self-reported dominant agent: does it actually carry the final label?
    dom = log["dominant_agent"].fillna("").astype(str).str.strip().values
    known = np.isin(dom, SPECIALISTS) & m
    if known.any():
        idx = {a: i for i, a in enumerate(SPECIALISTS)}
        dom_lab = np.array([labels[r, idx[d]] if d in idx else "" for r, d in enumerate(dom)])
        summary["dominant_agent_reported"] = known.sum() / m.sum()
        summary["dominant_agent_holds_final_label"] = (dom_lab[known] == final[known]).mean()

    per_spec = []
    for j, a in enumerate(SPECIALISTS):
        lab = labels[:, j]
        per_spec.append({"run": run, "specialist": SPECIALIST_SHORT[a],
                         "agrees_with_final": (lab == final)[m].mean(),
                         "specialist_acc": (lab == gold)[m].mean(),
                         "sole_holder_of_final": ((lab == final) & ((labels == final[:, None]).sum(1) == 1))[m].mean(),
                         "reported_dominant_share": (dom[m] == a).mean()})
    return summary, per_spec


def main():
    sub = load_subsample()
    summaries, specs = [], []
    for run, packet_log in RUNS.items():
        if not (LOGS / COND[run].log).exists():
            continue
        s, p = analyse(run, packet_log, sub)
        summaries.append(s)
        specs += p
    S, P = pd.DataFrame(summaries), pd.DataFrame(specs)
    S.to_csv(RESULTS / "a2_aggregator_faithfulness.csv", index=False)
    P.to_csv(RESULTS / "a2_per_specialist.csv", index=False)
    T = S.set_index("run").T.reset_index().rename(columns={"index": "metric"})
    write_md("a2_aggregator_faithfulness", [
        "# A2 -- Aggregator faithfulness\n",
        "Plurality = most common label among the 6 specialists (ties -> neutral, else alphabetical). "
        "Rows with silent API fallbacks are excluded. `net_override_gain_pts` = (helpful - harmful overrides) "
        "as accuracy points.\n",
        md_table(T, floatfmt=".3f"),
        "\n## Per specialist\n",
        "`sole_holder_of_final`: share of rows where this specialist is the ONLY one whose label the aggregator chose.\n",
        md_table(P, floatfmt=".3f"),
    ])
    print(md_table(T, floatfmt=".3f"))
    print(md_table(P, floatfmt=".3f"))


if __name__ == "__main__":
    main()
