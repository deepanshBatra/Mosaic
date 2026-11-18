"""
build_fewshot_examples.py -- pick the in-context examples for the Tier E few-shot study, once, deterministically.

Examples come ONLY from the MELD *training* split (data/train_sent_emo.csv); the test subsample is never a source.
k = 7 so the balanced condition is exactly one example per label.

  retr   the 7 training utterances most similar to the target (TF-IDF word 1-2 + char 2-5 grams, cosine),
         ordered least -> most similar (most similar sits next to the query)
  rand   7 random training utterances (natural label mix, ~47% neutral), random order
  bal    one random training utterance per label, random order

(fs_retr_nolab reuses `retr` with the labels hidden, so it needs no entry here.)
Retrieval is lexical because no embedding library is installed; swap `retrieve()` for an embedding model to test that.

Output: data/fewshot_examples.json  {condition: {record_id: [{"train_row", "utterance", "label", "sim"}]}}
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_pipeline import LABELS, clean_ascii, load_dataset  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TRAIN = ROOT / "data" / "train_sent_emo.csv"
OUT = ROOT / "data" / "fewshot_examples.json"
K = 7


def seed_for(rid: str, cond: str) -> int:
    return int(hashlib.sha256(f"{cond}|{rid}".encode()).hexdigest()[:8], 16)


def main():
    train = pd.read_csv(TRAIN)
    train["utt"] = train["Utterance"].map(clean_ascii).str.strip()
    train["label"] = train["Emotion"].str.strip().str.lower()
    train = train[(train["utt"] != "") & train["label"].isin(LABELS)].reset_index(drop=True)
    test = load_dataset()
    q = test["Utterance"].map(clean_ascii).str.strip().tolist()

    word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, lowercase=True, token_pattern=r"(?u)\b\w+\b|[!?]")
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, lowercase=True)
    Xtr = hstack([word.fit_transform(train["utt"]), char.fit_transform(train["utt"])]).tocsr()
    Xq = hstack([word.transform(q), char.transform(q)]).tocsr()
    # rows are L2-normalised per block -> divide by 2 to get cosine of the concatenation in [0, 1]
    sims = (Xq @ Xtr.T).toarray() / 2.0

    def item(j, s=None):
        return {"train_row": int(j), "utterance": train.at[j, "utt"], "label": train.at[j, "label"],
                "sim": None if s is None else round(float(s), 4)}

    by_label = {l: np.flatnonzero(train["label"].values == l) for l in LABELS}
    out = {"retr": {}, "rand": {}, "bal": {}}
    for i, rid in enumerate(test["record_id"]):
        top = np.argsort(-sims[i])[:K][::-1]                       # least -> most similar
        out["retr"][rid] = [item(j, sims[i, j]) for j in top]
        rng = np.random.default_rng(seed_for(rid, "rand"))
        out["rand"][rid] = [item(j) for j in rng.choice(len(train), K, replace=False)]
        rng = np.random.default_rng(seed_for(rid, "bal"))
        picks = [int(rng.choice(by_label[l])) for l in LABELS]
        rng.shuffle(picks)
        out["bal"][rid] = [item(j) for j in picks]

    OUT.write_text(json.dumps({"k": K, "retrieval": "tfidf word1-2+char_wb2-5 cosine", "source": "train_sent_emo.csv",
                               "examples": out}, ensure_ascii=False), encoding="utf-8")
    # quick diagnostics
    for c in out:
        labs = [e["label"] for v in out[c].values() for e in v]
        print(f"{c:5s} neutral share of examples {np.mean(np.array(labs) == 'neutral'):.3f}")
    gold = test["Emotion"].str.strip().str.lower().values
    near = np.array([out["retr"][r][-1]["label"] for r in test["record_id"]])
    print(f"nearest-neighbour label = gold: {np.mean(near == gold):.3f}; mean top-1 sim "
          f"{np.mean([out['retr'][r][-1]['sim'] for r in test['record_id']]):.3f}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
