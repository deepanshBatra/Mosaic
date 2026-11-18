"""
D -- Self-consistency: does majority-voting N sampled answers of ONE full-view prompt beat
     (a) the same prompt at temperature 0, (b) the best single prompt, and (c) the MOSAIC council?

Runs: logs/tier_b/sc/<stem>_<mode>_s<k>.csv (scripts/tier_b/run_self_consistency.sh), temperature 0.7,
same pinned host / prompt / max tokens as the Tier B/C temperature-0 runs.

Aggregation of the first n samples (n = 1, 3, 5, ...):
  * majority : most frequent label; ties -> the tied label that appeared first in sample order
  * cv-bias  : vote counts + one neutral bias b, b picked on half the dialogues and scored on the
               other half (200 splits) -- the same procedure as the specialist vote in the paper (a3.cv_tuned)

Outputs: results/d_self_consistency.md, d_sc_results.csv, d_sc_deltas.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (COND, LABELS, LOGS, RESULTS, Bootstrapper, load_log, load_subsample, md_table,  # noqa: E402
                    metrics, wf1, write_md)
import a3_operating_curve as a3  # noqa: E402

SC_DIR = LOGS / "tier_b" / "sc"
BACKBONES = {"LG": ("llama31_8b_groq", "Llama-3.1-8B"), "QN": ("qwen3_14b_nothink", "Qwen3-14B no think"),
             "QT": ("qwen3_14b_think", "Qwen3-14B think"), "L70": ("llama33_70b", "Llama-3.3-70B"),
             "G27": ("gemma3_27b", "Gemma-3-27B")}  # G27: no self-consistency samples / council (skipped where absent)
MODES = {"utt": "utt", "ctxbio": "ctx+bio"}
SINGLE = ("utt", "ctx", "bio", "ctx+bio")
NS = (1, 3, 5, 7, 9)


def load_samples(stem: str, mode: str, rids) -> tuple[list[np.ndarray], list[pd.DataFrame]]:
    preds, logs = [], []
    k = 1
    while (SC_DIR / f"{stem}_{mode}_s{k}.csv").exists():
        df = load_log(SC_DIR / f"{stem}_{mode}_s{k}.csv",
                      usecols=["prompt_tokens", "completion_tokens", "cost_usd", "temperature", "provider"]).reindex(rids)
        preds.append(df["pred"].fillna("missing").values)
        logs.append(df)
        k += 1
    return preds, logs


def vote_counts(samples: list[np.ndarray]) -> np.ndarray:
    """(n_utt, n_labels) counts; + a tiny weight decreasing with sample order breaks ties towards the earliest sample."""
    S = np.zeros((len(samples[0]), len(LABELS)))
    for j, p in enumerate(samples):
        for k, l in enumerate(LABELS):
            S[:, k] += (p == l) * (1.0 + 1e-3 * (len(samples) - j) / len(samples))
    return S


def majority(samples: list[np.ndarray]) -> np.ndarray:
    S = vote_counts(samples)
    out = np.array(LABELS, dtype=object)[S.argmax(1)]
    out[S.max(1) == 0] = "unknown"
    return out


def main():
    sub = load_subsample()
    rids, gold, dlg = sub["rid"].values, sub["gold"].values, sub["Dialogue_ID"].values
    boot = Bootstrapper(dlg, 2000, seed=11)
    rng = np.random.default_rng(23)

    def base(cid):
        if cid not in COND:
            return None
        path = LOGS / COND[cid].log
        return load_log(path, usecols=[]).reindex(rids)["pred"].fillna("unknown").values if path.exists() else None

    def paired(pa, pb):
        d = wf1(gold, pb) - wf1(gold, pa)
        lo, hi, p, _ = boot.test(lambda ix: wf1(gold[ix], pb[ix]) - wf1(gold[ix], pa[ix]), d)
        return d, lo, hi, bool(lo > 0 or hi < 0), p

    rows, deltas = [], []
    for pre, (stem, nice) in BACKBONES.items():
        singles = {m: base(f"{pre}-{m}") for m in SINGLE}
        singles = {m: p for m, p in singles.items() if p is not None}
        council = base(f"{pre}-council")
        best_m = max(singles, key=lambda m: wf1(gold, singles[m])) if singles else None
        for mode, mname in MODES.items():
            samples, logs = load_samples(stem, mode, rids)
            if not samples:
                continue
            complete = [int((s != "missing").sum()) for s in samples]
            t0 = singles.get(mname)
            per_sample = [wf1(gold, s) for s in samples]
            in_tok = np.mean([l["prompt_tokens"].mean() for l in logs])
            out_tok = np.mean([l["completion_tokens"].mean() for l in logs])
            usd_1k = np.mean([l["cost_usd"].sum() / l["cost_usd"].notna().sum() * 1000 for l in logs])
            for n in [n for n in NS if n <= len(samples)]:
                sm = samples[:n]
                p = majority(sm)
                m = metrics(gold, p)
                lo, hi = boot.ci(lambda ix: wf1(gold[ix], p[ix]))
                S = vote_counts(sm)
                cv_w, cv_sd = a3.cv_tuned(S, gold, dlg, "wf1", rng) if n > 1 else (np.nan, np.nan)
                unanimous = float(np.mean(S.max(1) >= n)) if n > 1 else np.nan
                rows.append({"backbone": nice, "prompt": mname, "n_samples": n, "rows_complete": min(complete[:n]),
                             "wf1": m["wf1"], "wf1_lo": lo, "wf1_hi": hi, "cv_bias_wf1": cv_w, "cv_bias_sd": cv_sd,
                             "mf1": m["mf1"], "R_neutral": m["R_neutral"], "minority_recall": m["minority_recall"],
                             "pred_neutral": float(np.mean(p == "neutral")), "unanimous": unanimous,
                             "any_sample_right": float(np.mean(np.any(np.stack(sm) == gold, axis=0))),
                             "t0_wf1": wf1(gold, t0) if t0 is not None else np.nan,
                             "council_wf1": wf1(gold, council) if council is not None else np.nan,
                             "best_single": f"{best_m} {wf1(gold, singles[best_m]):.3f}" if best_m else "",
                             "single_sample_wf1_mean": float(np.mean(per_sample[:n])),
                             "single_sample_wf1_sd": float(np.std(per_sample[:n])) if n > 1 else np.nan,
                             "input_tok_per_utt": in_tok * n, "output_tok_per_utt": out_tok * n, "usd_per_1k_utt": usd_1k * n})
                for ref_name, ref in (("temp-0 same prompt", t0), (f"best single ({best_m})", singles.get(best_m)),
                                      ("council", council)):
                    if ref is None:
                        continue
                    d, dlo, dhi, sig, pv = paired(ref, p)
                    deltas.append({"backbone": nice, "prompt": mname, "n_samples": n, "vs": ref_name,
                                   "d_wf1": d, "lo": dlo, "hi": dhi, "sig": sig, "p": pv, "agreement": float(np.mean(ref == p))})
            if len(samples) >= 3:  # does voting help beyond the temperature change? n=1 vs n=max, same samples
                p1, pn = samples[0], majority(samples)
                d, dlo, dhi, sig, pv = paired(p1, pn)
                deltas.append({"backbone": nice, "prompt": mname, "n_samples": len(samples), "vs": "1 sample (voting gain)",
                               "d_wf1": d, "lo": dlo, "hi": dhi, "sig": sig, "p": pv, "agreement": float(np.mean(p1 == pn))})

    R, D = pd.DataFrame(rows), pd.DataFrame(deltas)
    if R.empty:
        print(f"no self-consistency runs found in {SC_DIR}")
        return
    R.to_csv(RESULTS / "d_sc_results.csv", index=False)
    D.to_csv(RESULTS / "d_sc_deltas.csv", index=False)
    write_md("d_self_consistency", [
        "# Tier D -- self-consistency (temperature 0.7, majority vote over n samples)\n",
        "CIs: dialogue bootstrap (2000). `cv_bias_wf1`: vote with a neutral bias tuned on half the dialogues "
        "(mean/sd of 200 splits). `t0_wf1`: the same prompt at temperature 0 (Tier B/C). Noise floor ~0.01 WF1.\n",
        "## Results\n", md_table(R, floatfmt=".3f"),
        "\n## Paired WF1 differences (self-consistency minus reference)\n", md_table(D, floatfmt=".3f"),
    ])
    print((RESULTS / "d_self_consistency.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
