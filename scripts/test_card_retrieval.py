"""Retrieval smoke test for knowledge cards: no LLM calls.

Index: each card's `sounds_like` lines (TF-IDF word 1-2 + char_wb 2-5, same recipe as
build_fewshot_examples.py). A card's score for a query = max cosine over its lines.
Queries: dev lines (data/train_sent_emo.csv) from dialogues NOT in the 300-line sample.
Never reads test data.
"""
import argparse, json, random, sys
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_pipeline import clean_ascii  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FLAG_SHARE = 0.35


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cards")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--show", type=int, default=20)
    a = ap.parse_args()

    cards = [json.loads(l) for l in open(a.cards, encoding="utf-8")]
    docs = [(c["id"], s) for c in cards for s in c["sounds_like"]]
    sample = set(json.loads((ROOT / "data" / "dev_subsample_300_stats.json").read_text())["dialogue_ids"])
    dev = pd.read_csv(ROOT / "data" / "train_sent_emo.csv")
    dev["utt"] = dev["Utterance"].map(clean_ascii).str.strip()
    q = dev[~dev["Dialogue_ID"].isin(sample) & (dev["utt"] != "")].reset_index(drop=True)

    word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"(?u)\b\w+\b|[!?]")
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)
    corpus = q["utt"].tolist() + [s for _, s in docs]
    word.fit(corpus); char.fit(corpus)
    emb = lambda xs: hstack([word.transform(xs), char.transform(xs)]).tocsr()
    sims = (emb(q["utt"]) @ emb([s for _, s in docs]).T).toarray() / 2.0

    ids = [c["id"] for c in cards]
    card_sim = np.stack([sims[:, [i for i, (cid, _) in enumerate(docs) if cid == k]].max(1) for k in ids], 1)
    order = np.argsort(-card_sim, 1)
    top1 = [ids[j] for j in order[:, 0]]

    n = len(q)
    print(f"query lines: {n} (dev, {q['Dialogue_ID'].nunique()} dialogues outside the 300-line sample)\n")
    print(f"{'card':8} {'top-1 picks':>11} {'share':>7}  {'mean top-1 sim':>14}  suggests")
    cnt = Counter(top1)
    for k, c in zip(ids, cards):
        m = card_sim[np.array(top1) == k, ids.index(k)]
        share = cnt[k] / n
        flag = "  <-- FLAG >35%" if share > FLAG_SHARE else ""
        print(f"{k:8} {cnt[k]:>11} {share:>7.1%}  {(m.mean() if len(m) else 0):>14.3f}  {c['suggests']}{flag}")
    best = card_sim.max(1)
    print(f"\ntop-1 similarity: median {np.median(best):.3f}, p90 {np.percentile(best, 90):.3f}, max {best.max():.3f}")

    rng = random.Random(a.seed)
    print(f"\n{a.show} random lines (seed {a.seed}):")
    for i in sorted(rng.sample(range(n), a.show)):
        j1, j2 = order[i, 0], order[i, 1]
        print(f"- [{q.at[i, 'Emotion']}] {q.at[i, 'utt'][:90]}\n    1. {ids[j1]} {card_sim[i, j1]:.3f}   2. {ids[j2]} {card_sim[i, j2]:.3f}")


if __name__ == "__main__":
    main()
