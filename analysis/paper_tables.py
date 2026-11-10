"""
paper_tables.py -- single source of truth for every number reported in PAPER.TEX.

Reads logs/ only (no API calls). Writes analysis/results/:
  conditions.csv        per-condition metrics on the 700-utterance subsample (+ full 2610 test set when available)
  per_class.csv         per-class precision / recall / F1 per condition
  paired_deltas.csv     paired WF1 / macro-F1 deltas with dialogue-clustered bootstrap 95% CIs
  specialists.csv       per-specialist and specialist-vote baselines from cached council packets
  summary.md            human-readable version of all of the above

Usage:
  .venv/Scripts/python.exe analysis/paper_tables.py            # default 2000 bootstrap resamples
  .venv/Scripts/python.exe analysis/paper_tables.py --boot 500 # faster
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "logs"
OUT = Path(__file__).resolve().parent / "results"
SUBSAMPLE = ROOT / "data" / "meld_test_subsample_700.csv"
TEST = ROOT / "data" / "test_sent_emo.csv"
LABELS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
SPECIALISTS = ["character_profiler", "relational_graph_manager", "social_dynamics_expert",
               "context_manager", "emotional_shift_detector", "empathy_reasoner"]


@dataclass(frozen=True)
class Condition:
    cid: str          # short id used in the paper / tables
    log: str          # file name in logs/
    model: str
    provider: str
    desc: str


# ---------------------------------------------------------------------------------------
# Registry: every condition the paper reports. Add new runs here, nowhere else.
# provider matters: LLaMA full-pipeline runs used Groq (llama-3.1-8b-instant); the
# aggregator-only ablations re-ran the aggregator through OpenRouter.
# ---------------------------------------------------------------------------------------
CONDITIONS = [
    Condition("L-utt",      "llama3.1_8b_baseline.csv",                         "Llama-3.1-8B", "groq", "single prompt, utterance only"),
    Condition("L-ctx",      "llama3.1_8b_baseline_context.csv",                 "Llama-3.1-8B", "groq", "single prompt, +3-turn context"),
    Condition("L-bio",      "llama3.1_8b_utterance_bio_cards.csv",              "Llama-3.1-8B", "groq", "single prompt, +bio card"),
    Condition("L-ctx+bio",  "llama3.1_8b_context_bio_cards.csv",                "Llama-3.1-8B", "groq", "single prompt, +context +bio card"),
    Condition("L-council",  "llama3.1_8b_mosaic_council.csv",                   "Llama-3.1-8B", "groq", "full MOSAIC council"),
    Condition("L-agg70B",   "llama3.3_70b_aggregator_mosaic_council.csv",       "Llama-3.1-8B + 3.3-70B agg", "groq", "council, 70B aggregator"),
    Condition("L-norule",   "llama3.1_8b_mosaic_council_ablation_norule.csv",   "Llama-3.1-8B", "openrouter", "aggregator re-run, rule-inverted prompt"),
    Condition("L-loo-ctx",  "llama3.1_8b_mosaic_council_loo_contextmgr.csv",    "Llama-3.1-8B", "openrouter", "aggregator re-run, -context_manager"),
    Condition("L-loo-emp",  "llama3.1_8b_mosaic_council_loo_empathy.csv",       "Llama-3.1-8B", "openrouter", "aggregator re-run, -empathy_reasoner"),
    Condition("L-loo-shf",  "llama3.1_8b_mosaic_council_loo_shiftdetect.csv",   "Llama-3.1-8B", "openrouter", "aggregator re-run, -emotional_shift_detector"),
    Condition("L-loo-soc",  "llama3.1_8b_mosaic_council_loo_socialdyn.csv",     "Llama-3.1-8B", "openrouter", "aggregator re-run, -social_dynamics_expert"),
    Condition("L-reagg",    "llama3.1_8b_mosaic_council_reagg_control.csv",     "Llama-3.1-8B", "openrouter", "aggregator re-run, nothing dropped (control)"),
    Condition("Q-utt",      "qwen3_8b_baseline.csv",                            "Qwen3-VL-8B-Thinking", "openrouter", "single prompt, utterance only"),
    Condition("Q-ctx",      "qwen3_8b_baseline_context.csv",                    "Qwen3-VL-8B-Thinking", "openrouter", "single prompt, +3-turn context"),
    Condition("Q-council",  "qwen3_8b_mosaic_council_subset.csv",               "Qwen3-VL-8B-Thinking", "openrouter", "full MOSAIC council"),
    Condition("Q-norule",   "qwen3_8b_mosaic_council_ablation_norule.csv",      "Qwen3-VL-8B-Thinking", "openrouter", "aggregator re-run, rule-inverted prompt"),
    Condition("Q-loo-ctx",  "qwen3_8b_mosaic_council_loo_contextmgr.csv",       "Qwen3-VL-8B-Thinking", "openrouter", "aggregator re-run, -context_manager"),
    Condition("Q-loo-emp",  "qwen3_8b_mosaic_council_loo_empathy.csv",          "Qwen3-VL-8B-Thinking", "openrouter", "aggregator re-run, -empathy_reasoner"),
    Condition("Q-loo-shf",  "qwen3_8b_mosaic_council_loo_shiftdetect.csv",      "Qwen3-VL-8B-Thinking", "openrouter", "aggregator re-run, -emotional_shift_detector"),
    Condition("Q-loo-soc",  "qwen3_8b_mosaic_council_loo_socialdyn.csv",        "Qwen3-VL-8B-Thinking", "openrouter", "aggregator re-run, -social_dynamics_expert"),
    Condition("Q-reagg",    "qwen3_8b_mosaic_council_reagg_control.csv",        "Qwen3-VL-8B-Thinking", "openrouter", "aggregator re-run, nothing dropped (control)"),
    Condition("D-utt",      "deepseek_r1_distill_llama8b_baseline.csv",         "DeepSeek-R1-Distill-Llama-8B", "openrouter", "single prompt, utterance only (all API calls empty)"),
]

# (a, b, question) -- delta is b - a
COMPARISONS = [
    ("L-utt", "L-ctx", "F1: context contamination (Llama)"),
    ("L-utt", "L-bio", "F2: bio-card injection (Llama)"),
    ("L-utt", "L-ctx+bio", "F2: context+bio injection (Llama)"),
    ("Q-utt", "Q-ctx", "F5: context injection (Qwen)"),
    ("L-utt", "L-council", "F3: council vs utterance-only (Llama)"),
    ("L-ctx+bio", "L-council", "F3: council vs same-information single prompt (Llama)"),
    ("Q-ctx", "Q-council", "F3: council vs best single prompt (Qwen)"),
    ("L-council", "L-agg70B", "F4: 70B aggregator"),
    ("L-council", "L-reagg", "control: provider/settings change only (Llama)"),
    ("Q-council", "Q-reagg", "control: re-run noise only (Qwen)"),
] + [
    (ref, f"{m}-{a}", f"F6: {lab} ({'Llama' if m == 'L' else 'Qwen'}, vs {ref})")
    for m in ("L", "Q")
    for ref in (f"{m}-council", f"{m}-reagg")
    for a, lab in (("norule", "rule inversion"), ("loo-ctx", "-context_manager"), ("loo-emp", "-empathy_reasoner"),
                   ("loo-shf", "-emotional_shift_detector"), ("loo-soc", "-social_dynamics_expert"))
]


# ---------------------------------------------------------------------------------------
def norm_label(x) -> str:
    s = str(x).strip().lower()
    return s if s in LABELS else "unknown"


def load_log(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    df["record_id"] = df["record_id"].astype(str).str.strip()
    df = df.drop_duplicates("record_id", keep="last").set_index("record_id")
    df["pred"] = df["predicted_emotion"].map(norm_label)
    # A row is an API failure if the runner wrote a fallback instead of a model answer.
    fail = pd.Series(False, index=df.index)
    for col in ("raw_response", "raw_aggregator_response"):
        if col in df.columns:
            fail |= df[col].fillna("").astype(str).str.strip().eq("")
    if "reasoning" in df.columns:
        fail |= df["reasoning"].fillna("").astype(str).str.contains("Fallback on error", regex=False)
    df["api_fail"] = fail
    return df


def metrics(gold, pred) -> dict:
    p, r, f, _ = precision_recall_fscore_support(gold, pred, labels=LABELS, zero_division=0)
    return {
        "acc": accuracy_score(gold, pred),
        "wf1": f1_score(gold, pred, labels=LABELS, average="weighted", zero_division=0),
        "mf1": f1_score(gold, pred, labels=LABELS, average="macro", zero_division=0),
        "macro_recall": float(np.mean(r)),
        **{f"P_{l}": p[i] for i, l in enumerate(LABELS)},
        **{f"R_{l}": r[i] for i, l in enumerate(LABELS)},
        **{f"F1_{l}": f[i] for i, l in enumerate(LABELS)},
    }


class Bootstrapper:
    """Dialogue-clustered bootstrap: resample whole dialogues, since utterances within a
    dialogue are not independent (and the council feeds its prior prediction forward)."""

    def __init__(self, dialogue_ids: np.ndarray, n: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        uniq = np.unique(dialogue_ids)
        groups = {d: np.flatnonzero(dialogue_ids == d) for d in uniq}
        self.samples = [np.concatenate([groups[d] for d in rng.choice(uniq, len(uniq))]) for _ in range(n)]

    def ci(self, stat) -> tuple[float, float]:
        vals = np.array([stat(ix) for ix in self.samples])
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return float(lo), float(hi)


def wf1(g, p):
    return f1_score(g, p, labels=LABELS, average="weighted", zero_division=0)


def mf1(g, p):
    return f1_score(g, p, labels=LABELS, average="macro", zero_division=0)


# ---------------------------------------------------------------------------------------
def specialist_baselines(council_log: Path, sub: pd.DataFrame, tag: str) -> list[dict]:
    """Free baselines from the cached specialist packets: each specialist alone, plurality
    vote over the six specialists (ties -> neutral), and the oracle (any specialist right)."""
    df = pd.read_csv(council_log, usecols=["record_id", "specialist_analysis_packet"], low_memory=False)
    df["record_id"] = df["record_id"].astype(str)
    df = df.drop_duplicates("record_id", keep="last").set_index("record_id").reindex(sub["rid"])
    gold = sub["gold"].values
    labels = {a: [] for a in SPECIALISTS}
    for pkt in df["specialist_analysis_packet"].fillna("{}"):
        try:
            obj = json.loads(pkt)
        except json.JSONDecodeError:
            obj = {}
        for a in SPECIALISTS:
            labels[a].append(norm_label((obj.get(a) or {}).get("label", "neutral")))
    rows = []
    for a in SPECIALISTS:
        m = metrics(gold, labels[a])
        rows.append({"council": tag, "predictor": a, **{k: m[k] for k in ("acc", "wf1", "mf1", "R_neutral")}})
    votes = []
    for i in range(len(gold)):
        c = Counter(labels[a][i] for a in SPECIALISTS).most_common()
        top = [l for l, n in c if n == c[0][1]]
        votes.append(top[0] if len(top) == 1 else ("neutral" if "neutral" in top else sorted(top)[0]))
    m = metrics(gold, votes)
    rows.append({"council": tag, "predictor": "plurality_vote_6", **{k: m[k] for k in ("acc", "wf1", "mf1", "R_neutral")}})
    oracle = np.mean([gold[i] in {labels[a][i] for a in SPECIALISTS} for i in range(len(gold))])
    rows.append({"council": tag, "predictor": "oracle_any_specialist", "acc": oracle})
    return rows


# ---------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap resamples")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    sub = pd.read_csv(SUBSAMPLE)
    sub["rid"] = sub["Recognition_ID"].astype(str)
    sub["gold"] = sub["Emotion"].str.strip().str.lower()
    gold = sub["gold"].values
    n_test = len(pd.read_csv(TEST))
    boot = Bootstrapper(sub["Dialogue_ID"].values, args.boot)

    preds, fails, cond_rows, class_rows = {}, {}, [], []
    for c in CONDITIONS:
        path = LOGS / c.log
        if not path.exists():
            print(f"[skip] {c.cid}: {c.log} not found (not run yet)")
            continue
        df = load_log(path)
        s = df.reindex(sub["rid"])
        missing = int(s["pred"].isna().sum())
        p = s["pred"].fillna("unknown").values
        f = s["api_fail"].fillna(True).astype(bool).values
        preds[c.cid], fails[c.cid] = p, f
        m = metrics(gold, p)
        lo, hi = boot.ci(lambda ix: wf1(gold[ix], p[ix]))
        clean = ~f
        row = {"cid": c.cid, "model": c.model, "provider": c.provider, "desc": c.desc, "log": c.log,
               "n": len(sub) - missing, "missing": missing, "api_fail": int(f.sum()),
               "unknown_pred": int((p == "unknown").sum()),
               **{k: m[k] for k in ("acc", "wf1", "mf1", "macro_recall")},
               "wf1_lo": lo, "wf1_hi": hi,
               "wf1_clean": wf1(gold[clean], p[clean]) if clean.any() else np.nan,
               "R_neutral": m["R_neutral"], "P_neutral": m["P_neutral"],
               "pred_neutral_share": float(np.mean(p == "neutral"))}
        if len(df) >= n_test:  # full test set available
            row["wf1_full2610"] = wf1(df["gold_emotion"].map(norm_label), df["pred"])
            row["mf1_full2610"] = mf1(df["gold_emotion"].map(norm_label), df["pred"])
        cond_rows.append(row)
        class_rows.append({"cid": c.cid, **{k: v for k, v in m.items() if k[:2] in ("P_", "R_", "F1")}})

    delta_rows = []
    for a, b, q in COMPARISONS:
        if a not in preds or b not in preds:
            continue
        pa, pb = preds[a], preds[b]
        ok = ~(fails[a] | fails[b])
        d = wf1(gold, pb) - wf1(gold, pa)
        lo, hi = boot.ci(lambda ix: wf1(gold[ix], pb[ix]) - wf1(gold[ix], pa[ix]))
        dm = mf1(gold, pb) - mf1(gold, pa)
        mlo, mhi = boot.ci(lambda ix: mf1(gold[ix], pb[ix]) - mf1(gold[ix], pa[ix]))
        delta_rows.append({"question": q, "a": a, "b": b, "d_wf1": d, "d_wf1_lo": lo, "d_wf1_hi": hi,
                           "wf1_sig": bool(lo > 0 or hi < 0),
                           "d_mf1": dm, "d_mf1_lo": mlo, "d_mf1_hi": mhi, "mf1_sig": bool(mlo > 0 or mhi < 0),
                           "d_wf1_clean_rows": wf1(gold[ok], pb[ok]) - wf1(gold[ok], pa[ok]),
                           "n_clean_rows": int(ok.sum()),
                           "agreement": float(np.mean(pa == pb))})

    spec_rows = []
    for tag, log in (("Llama council", "llama3.1_8b_mosaic_council.csv"), ("Qwen council", "qwen3_8b_mosaic_council_subset.csv")):
        if (LOGS / log).exists():
            spec_rows += specialist_baselines(LOGS / log, sub, tag)

    cond, cls, deltas, spec = map(pd.DataFrame, (cond_rows, class_rows, delta_rows, spec_rows))
    cond.to_csv(OUT / "conditions.csv", index=False)
    cls.to_csv(OUT / "per_class.csv", index=False)
    deltas.to_csv(OUT / "paired_deltas.csv", index=False)
    spec.to_csv(OUT / "specialists.csv", index=False)

    fmt = lambda df: df.to_markdown(index=False, floatfmt=".4f")
    rec_cols = ["cid"] + [f"R_{l}" for l in LABELS]
    md = [
        "# MOSAIC results (auto-generated by analysis/paper_tables.py -- do not edit by hand)\n",
        f"Evaluation set: {SUBSAMPLE.name} ({len(sub)} utterances, {sub['Dialogue_ID'].nunique()} dialogues). "
        f"CIs: dialogue-clustered bootstrap, {args.boot} resamples, 95%.\n",
        "`api_fail` = rows where the API call failed and the old runner silently wrote `neutral`. "
        "`wf1_clean` excludes them.\n",
        "## Conditions\n", fmt(cond.drop(columns=["log", "desc"])),
        "\n## Per-class recall\n", fmt(cls[rec_cols]),
        "\n## Paired deltas (b - a)\n",
        fmt(deltas[["question", "a", "b", "d_wf1", "d_wf1_lo", "d_wf1_hi", "wf1_sig", "d_mf1", "mf1_sig", "d_wf1_clean_rows", "agreement"]]),
        "\n## Specialist-level baselines (from cached council packets, no API calls)\n", fmt(spec),
    ]
    (OUT / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
