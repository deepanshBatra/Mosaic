"""Check that invented `sounds_like` lines do not match or closely resemble MELD lines.

Compares each line against data/train_sent_emo.csv, data/dev_sent_emo.csv and
data/test_sent_emo.csv. Test is used ONLY as a collision guard: test lines are never
printed or written, only the max similarity score per invented line is reported.
Flags: exact match after normalisation, char-TF-IDF cosine >= CHAR_T, or word-token Jaccard >= JAC_T.
"""
import json, re, sys
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_pipeline import clean_ascii  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CHAR_T, JAC_T = 0.70, 0.60


def norm(s): return re.sub(r"[^a-z0-9 ]+", "", clean_ascii(str(s)).lower()).split()


def main(cards_path):
    cards = [json.loads(l) for l in open(cards_path, encoding="utf-8")]
    lines = [(c["id"], s) for c in cards for s in c["sounds_like"]]
    pools = {name: pd.read_csv(ROOT / "data" / f)["Utterance"].map(clean_ascii).str.strip().tolist()
             for name, f in [("train", "train_sent_emo.csv"), ("dev", "dev_sent_emo.csv"), ("test", "test_sent_emo.csv")]}
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True).fit(sum(pools.values(), []))
    q = vec.transform([s for _, s in lines])
    flagged = 0
    for name, pool in pools.items():
        sims = (q @ vec.transform(pool).T).toarray()
        ptoks = [set(norm(p)) for p in pool]
        pnorm = {" ".join(norm(p)) for p in pool}
        for i, (cid, s) in enumerate(lines):
            j = sims[i].argmax(); toks = set(norm(s))
            jac = max(len(toks & t) / len(toks | t) for t in ptoks if t)
            exact = " ".join(norm(s)) in pnorm
            bad = exact or sims[i, j] >= CHAR_T or jac >= JAC_T
            flagged += bad
            nearest = "(test line withheld)" if name == "test" else pool[j]
            print(f"{'FLAG' if bad else 'ok  '} {name:5} {cid:7} char={sims[i, j]:.2f} jac={jac:.2f} | {s} || nearest: {nearest}")
    print("flagged:", flagged)
    return flagged


if __name__ == "__main__":
    sys.exit(1 if main(sys.argv[1]) else 0)
