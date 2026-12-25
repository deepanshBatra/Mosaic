"""Retrieval smoke test for knowledge cards: no LLM calls.

Encoder: sentence-transformers/all-MiniLM-L6-v2 (local, CPU), cosine on normalised embeddings.
Index: each card's `sounds_like` lines; a card's score for a query = max cosine over its lines.
Queries: official MELD dev lines (data/dev_sent_emo.csv) from dialogues NOT in the 300-line
sample, encoded two ways:
  (a) line   - the line alone
  (b) prev   - the previous line of the same dialogue, a newline, then the line
               (first lines of a dialogue have no previous line and fall back to (a))
No cutoff is applied. Never reads train or test.
"""
import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_pipeline import clean_ascii  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
FLAG_SHARE = 0.35
PCTS = [5, 10, 25, 50, 75, 90, 95]


def load_queries():
    sample = set(json.loads((ROOT / "data" / "dev_subsample_300_stats.json").read_text())["dialogue_ids"])
    dev = pd.read_csv(ROOT / "data" / "dev_sent_emo.csv").sort_values(["Dialogue_ID", "Utterance_ID"])
    dev["utt"] = dev["Utterance"].map(clean_ascii).str.strip()
    dev["prev_utt"] = dev.groupby("Dialogue_ID")["utt"].shift(1).fillna("")
    q = dev[~dev["Dialogue_ID"].isin(sample) & (dev["utt"] != "")].reset_index(drop=True)
    q["q_line"] = q["utt"]
    q["q_prev"] = [f"{p}\n{u}" if p else u for p, u in zip(q["prev_utt"], q["utt"])]
    return q, len(sample)


def show(q, i, ids, card_sim, order):
    j1, j2 = order[i, 0], order[i, 1]
    prev = f"   (prev: {q.at[i, 'prev_utt'][:60]})" if q.at[i, "prev_utt"] else "   (first line)"
    print(f"- [{q.at[i, 'Emotion']}] {q.at[i, 'utt'][:90]}{prev}\n"
          f"    1. {ids[j1]} {card_sim[i, j1]:.3f}   2. {ids[j2]} {card_sim[i, j2]:.3f}")


def report(name, q, ids, cards, card_sim, rand_idx):
    order = np.argsort(-card_sim, 1)
    best = card_sim[np.arange(len(q)), order[:, 0]]
    top1 = [ids[j] for j in order[:, 0]]
    n = len(q)
    print(f"\n{'=' * 100}\nQUERY ({name})\n{'=' * 100}")
    print("top-1 score percentiles: " + "  ".join(f"p{p}={np.percentile(best, p):.3f}" for p in PCTS)
          + f"  max={best.max():.3f}")
    print(f"\n{'card':8} {'top-1 picks':>11} {'share':>7}  {'mean top-1':>10}  suggests")
    cnt = Counter(top1)
    for k, c in zip(ids, cards):
        m = best[np.array(top1) == k]
        share = cnt[k] / n
        flag = "  <-- FLAG >35%" if share > FLAG_SHARE else ""
        print(f"{k:8} {cnt[k]:>11} {share:>7.1%}  {(m.mean() if len(m) else 0):>10.3f}  {c['suggests']}{flag}")

    print(f"\n20 random lines (same lines for both queries):")
    for i in rand_idx:
        show(q, i, ids, card_sim, order)
    srt = np.argsort(-best)
    mid = n // 2
    for label, idx in [("HIGHEST", srt[:10]), ("MIDDLE", srt[mid - 5:mid + 5]), ("LOWEST", srt[-10:])]:
        print(f"\n10 {label}-scoring lines:")
        for i in idx:
            show(q, i, ids, card_sim, order)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cards")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(MODEL, device="cpu")

    cards = [json.loads(l) for l in open(a.cards, encoding="utf-8")]
    ids = [c["id"] for c in cards]
    docs = [(c["id"], s) for c in cards for s in c["sounds_like"]]
    D = model.encode([s for _, s in docs], normalize_embeddings=True, batch_size=64)
    owner = np.array([cid for cid, _ in docs])

    q, n_sample_dlg = load_queries()
    print(f"query lines: {len(q)} (dev, {q['Dialogue_ID'].nunique()} dialogues outside the "
          f"{n_sample_dlg}-dialogue sample); {int((q['prev_utt'] == '').sum())} are first lines with no previous line")
    rand_idx = sorted(random.Random(a.seed).sample(range(len(q)), 20))

    for name, col in [("a) line alone", "q_line"), ("b) previous line + line", "q_prev")]:
        Q = model.encode(q[col].tolist(), normalize_embeddings=True, batch_size=64)
        sims = Q @ D.T
        card_sim = np.stack([sims[:, owner == k].max(1) for k in ids], 1)
        report(name, q, ids, cards, card_sim, rand_idx)


if __name__ == "__main__":
    main()
