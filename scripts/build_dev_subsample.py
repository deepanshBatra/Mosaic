"""Build a ~300-utterance dev subsample for the knowledge-council work.

Source: data/train_sent_emo.csv ONLY (the project's dev pool). The test split is never read.
Unit of sampling: whole dialogues (every utterance of a chosen Dialogue_ID is kept, in order).
Objective: the subsample's emotion mix matches the full dev pool's mix (L1 distance on
proportions), with the total utterance count within [TARGET - TOL, TARGET + TOL].
Few-shot demonstrations (data/fewshot_examples.json) are drawn from ~97% of these dialogues, so
they cannot be excluded; the overlap is recorded in the stats file instead.

Search: seeded random start + simulated annealing over add / drop / swap moves. Deterministic for a fixed SEED.
"""
import json
import math
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_pipeline import LABELS, clean_ascii  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEV = ROOT / "data" / "train_sent_emo.csv"
FEWSHOT = ROOT / "data" / "fewshot_examples.json"
OUT_CSV = ROOT / "data" / "dev_subsample_300.csv"
OUT_STATS = ROOT / "data" / "dev_subsample_300_stats.json"
SEED = 2026
TARGET, TOL = 300, 5
ITERS = 200_000


def load_dev() -> pd.DataFrame:
    df = pd.read_csv(DEV)
    df["utt"] = df["Utterance"].map(clean_ascii).str.strip()
    df["label"] = df["Emotion"].str.strip().str.lower()
    return df


def fewshot_dialogues(df: pd.DataFrame) -> set:
    """Dialogue_IDs that supplied few-shot examples. train_row indexes the filtered frame
    built in build_fewshot_examples.py, so rebuild that frame to map rows back."""
    if not FEWSHOT.exists():
        return set()
    filt = df[(df["utt"] != "") & df["label"].isin(LABELS)].reset_index(drop=True)
    data = json.loads(FEWSHOT.read_text(encoding="utf-8"))
    rows = set()

    def walk(o):
        if isinstance(o, dict):
            if "train_row" in o:
                rows.add(int(o["train_row"]))
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk(data)
    return set(filt.loc[sorted(rows), "Dialogue_ID"].tolist())


def main():
    df = load_dev()
    assert set(df["label"]) <= set(LABELS), set(df["label"]) - set(LABELS)
    target_p = df["label"].value_counts(normalize=True).reindex(LABELS, fill_value=0.0)

    fs_dids = fewshot_dialogues(df)
    counts = df.groupby("Dialogue_ID")["label"].value_counts().unstack(fill_value=0).reindex(columns=LABELS, fill_value=0)
    dids = counts.index.tolist()
    vec = {d: counts.loc[d].to_numpy() for d in dids}
    size = {d: int(vec[d].sum()) for d in dids}
    tp = target_p.to_numpy()

    def cost(tot):
        n = tot.sum()
        if n == 0:
            return 1e9
        pen = max(0, abs(n - TARGET) - TOL) * 0.05
        return float(abs(tot / n - tp).sum()) + pen

    rng = random.Random(SEED)
    order = dids[:]
    rng.shuffle(order)
    chosen, tot = set(), 0 * vec[dids[0]]
    for d in order:
        if tot.sum() + size[d] <= TARGET:
            chosen.add(d)
            tot = tot + vec[d]
        if tot.sum() >= TARGET - TOL:
            break

    cur = cost(tot)
    best, best_set = cur, set(chosen)
    out = [d for d in dids if d not in chosen]
    for it in range(ITERS):
        T = 0.02 * (1 - it / ITERS) + 1e-5
        move = rng.random()
        add = rem = None
        if move < 0.6 and chosen:
            rem, add = rng.choice(sorted(chosen)), rng.choice(out)
        elif move < 0.8:
            add = rng.choice(out)
        elif chosen:
            rem = rng.choice(sorted(chosen))
        new = tot.copy()
        if add is not None and add not in chosen:
            new = new + vec[add]
        else:
            add = None
        if rem is not None:
            new = new - vec[rem]
        c = cost(new)
        if c <= cur or rng.random() < math.exp((cur - c) / T):
            if rem is not None:
                chosen.discard(rem)
                out.append(rem)
            if add is not None:
                chosen.add(add)
                out.remove(add)
            tot, cur = new, c
            n = tot.sum()
            if cur < best and abs(n - TARGET) <= TOL:
                best, best_set = cur, set(chosen)

    sub = df[df["Dialogue_ID"].isin(best_set)].sort_values(["Dialogue_ID", "Utterance_ID"])
    sub.drop(columns=["utt", "label"]).to_csv(OUT_CSV, index=False)

    sub_p = sub["label"].value_counts(normalize=True).reindex(LABELS, fill_value=0.0)
    sub_n = sub["label"].value_counts().reindex(LABELS, fill_value=0)
    stats = {
        "source": DEV.name, "seed": SEED, "iterations": ITERS, "target_utterances": TARGET, "tolerance": TOL,
        "utterances": int(len(sub)), "dialogues": int(len(best_set)),
        "dialogues_also_fewshot_sources": len(best_set & fs_dids),
        "l1_emotion_distance": round(float(abs(sub_p - target_p).sum()), 5),
        "emotion": {lab: {"count": int(sub_n[lab]), "sub_pct": round(100 * sub_p[lab], 2),
                          "dev_pct": round(100 * target_p[lab], 2)} for lab in LABELS},
        "dialogue_ids": sorted(int(d) for d in best_set),
    }
    OUT_STATS.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in stats.items() if k != "dialogue_ids"}, indent=2))


if __name__ == "__main__":
    main()
