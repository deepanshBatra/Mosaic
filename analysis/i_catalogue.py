"""i_catalogue.py -- the paper's experiment catalogue (Appendix), generated from the run logs.

One entry per condition in common.TIER_B: ID, question, what changed, what stayed fixed,
prompt file, result, and a full classification report (precision, recall, F1, support).
Everything except the "question" text is read from the logs themselves:
run settings (mode, prompt file, cache, dropped agent, flags, model, host, token limit)
from the log columns, metrics from the predictions, paired differences from
results/b_tier_deltas.csv (written by b_tier_results.py with the same bootstrap).

Writes paper/catalogue.tex (\\input by paper/main.tex) and results/i_catalogue.csv.
Run: python analysis/i_catalogue.py   (after b_tier_results.py)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (LABELS, LOGS, RESULTS, ROOT, TIER_B, Bootstrapper, load_log, load_subsample,  # noqa: E402
                    prf, sklearn_agreement_check, wf1, mf1)

OUT_TEX = ROOT / "paper" / "catalogue.tex"
DEFAULT_AGG = "council_aggregator.txt"
# Same mapping as scripts/run_pipeline.py SYSTEM_PROMPTS: single-prompt system text is taken
# verbatim from these notebooks; the user turn is built in run_pipeline.build_single_prompt.
SYSTEM_NOTEBOOK = {"utt": "llama3.1_8b_baseline", "ctx": "llama3.1_8b_baseline_context",
                   "bio": "llama3.1_8b_utterance_bio_cards", "ctxbio": "llama3.1_8b_context_bio_cards"}
ADDED_INPUT = {"utt": "Nothing is added: the model sees only the target utterance.",
               "ctx": "Adds the up to 3 previous turns of the same dialogue.",
               "bio": "Adds the speaker's one-sentence bio card.",
               "ctxbio": "Adds both the up to 3 previous turns and the bio card (the same raw input as the council)."}
AGG_PROMPT_CHANGE = {"council_aggregator_rm_all.txt": "removes all three neutral-leaning rules from the aggregator prompt",
                     "council_aggregator_norule.txt": "uses the original study's ``no-rule'' prompt, which inverts the rules",
                     "council_aggregator_rm_neutral_default.txt": "removes the default-to-neutral rule",
                     "council_aggregator_rm_challenge.txt": "removes the challenge-non-neutral step",
                     "council_aggregator_rm_exceptions.txt": "removes the surprise/disgust/fear exceptions"}
BACKBONE = {"LG": "Llama-3.1-8B", "QT": "Qwen3-14B, thinking on", "QN": "Qwen3-14B, thinking off",
            "L70": "Llama-3.3-70B", "G27": "Gemma-3-27B"}


def tex(s) -> str:
    """Escape plain text (model names, file names) for LaTeX."""
    s = str(s)
    for a, b in (("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"), ("$", r"\$")):
        s = s.replace(a, b)
    return s


def f3(x) -> str:
    """.540 / -.051 style, as in the paper's tables."""
    s = f"{x:.3f}"
    return s.replace("0.", ".", 1) if abs(x) < 1 else s


def sgn(x) -> str:
    return ("+" if x >= 0 else "$-$") + f3(abs(x))


def one(log: pd.DataFrame, col):
    if col not in log.columns:
        return None
    v = log[col].dropna().unique()
    assert len(v) <= 1, (col, v[:5])
    return v[0] if len(v) else None


def question(cid: str) -> str:
    pre, kind = cid.split("-", 1)
    if pre == "G27":
        return ("Third model family: zero-shot reference for RQ6 and the neutral-detection analysis."
                if kind == "utt" else "Third model family: does same-dialogue context help a single prompt (RQ1)?")
    if kind in ("utt", "ctx", "bio", "ctx+bio"):
        q = "RQ1: does extra input hurt a single prompt? Also a single-prompt baseline for RQ2."
        return q + (" RQ5: thinking on vs.\\ off with the same weights." if pre in ("QT", "QN") else "")
    if kind == "council":
        q = "RQ2: does the council beat a single prompt with the same input? RQ3: the vote analysis uses its specialist outputs."
        return q + (" RQ5: thinking on vs.\\ off." if pre in ("QT", "QN") else "")
    if kind.startswith("ctrl"):
        return ("Noise floor: how much does an identical aggregator re-run change?"
                + (" Also the reference for the RQ4 ablations." if kind == "ctrl1" else ""))
    return "RQ4: which parts of the aggregator's policy, inputs and specialists matter?"


def describe(c, log: pd.DataFrame) -> tuple[str, str, str]:
    """(what changed, what stayed fixed, prompt file) from the log's own run settings."""
    model, host = one(log, "model_name"), one(log, "provider")
    rmode, maxtok = one(log, "reasoning_mode"), one(log, "max_tokens")
    think = {"on": " (thinking on)", "off": " (thinking off)"}.get(str(rmode), "")
    temp = one(log, "temperature")
    temp = 0 if temp is None or pd.isna(temp) else temp
    base = f"Model \\texttt{{{tex(model)}}}{think}, served by {tex(host)}; temperature {temp:g}; max {int(maxtok):,} new tokens; the same 700 lines"
    mode = one(log, "mode")
    if mode in SYSTEM_NOTEBOOK:  # single prompt
        changed = ADDED_INPUT[mode]
        fixed = base + "; the shared single-prompt template and output format."
        prompt = (f"System text from \\texttt{{notebooks/unsupervised/{tex(SYSTEM_NOTEBOOK[mode])}.ipynb}}; "
                  "user turn from \\texttt{scripts/run\\_pipeline.py}.")
    elif mode == "council":
        agg = one(log, "aggregator_prompt")
        changed = "Replaces the single prompt with the full seven-agent council, run end to end."
        fixed = (base + f"; up to {int(one(log, 'context_window'))} previous turns of the same dialogue; bio cards; "
                 "the same agent prompts on every backbone.")
        prompt = (f"Six specialist prompts and \\texttt{{{tex(agg)}}} in "
                  "\\texttt{src/council\\_prompts\\_unsupervised/}.")
    else:  # aggregator-only re-run on cached specialist outputs
        pf, cache = one(log, "prompt_file"), one(log, "cache")
        drop, no_prior, pkt, rep = one(log, "dropped_agent"), one(log, "no_prior"), one(log, "packet_only"), one(log, "repeat")
        parts = []
        if pf != DEFAULT_AGG:
            parts.append(AGG_PROMPT_CHANGE[pf].capitalize())
        if drop not in (None, "none"):
            parts.append(f"Removes \\texttt{{{tex(drop)}}} from the specialist packet")
        if bool(no_prior):
            parts.append("Replaces the aggregator's previous prediction with ``No prior council result available.''")
        if bool(pkt):
            parts.append("Hides the raw context and bio card from the aggregator (packet only)")
        changed = ("; ".join(parts) + ".") if parts else f"Nothing: an identical re-run of the aggregator (repeat {int(rep)})."
        fixed = (base + f"; the cached specialist outputs, context, bio cards and previous predictions of \\texttt{{{tex(cache)}}}"
                 + ("; every other part of the aggregator prompt." if parts else "."))
        prompt = f"\\texttt{{src/council\\_prompts\\_unsupervised/{tex(pf)}}}."
    return changed, fixed, prompt


def main():
    sub = load_subsample()
    rids, gold, dlg = sub["rid"].values, sub["gold"].values, sub["Dialogue_ID"].values
    boot = Bootstrapper(dlg, 2000, seed=11)  # same resamples as b_tier_results.py
    deltas = pd.read_csv(RESULTS / "b_tier_deltas.csv")
    ref = pd.read_csv(RESULTS / "b_tier_conditions.csv").set_index("cid")

    rows, entries = [], []
    for c in TIER_B:
        log_full = pd.read_csv(LOGS / c.log, low_memory=False)
        log = load_log(LOGS / c.log, usecols=[]).reindex(rids)
        pred = log["pred"].fillna("unknown").values
        sklearn_agreement_check(gold, pred)
        p, r, f, s, acc = prf(gold, pred)
        w, m = wf1(gold, pred), mf1(gold, pred)
        lo, hi = boot.ci(lambda ix: wf1(gold[ix], pred[ix]))
        if c.cid in ref.index:  # must reproduce the Tier B/C table exactly
            assert np.isclose(w, ref.at[c.cid, "wf1"]) and np.isclose(lo, ref.at[c.cid, "wf1_lo"]), c.cid
        oot = int((~pd.Series(pred).isin(LABELS)).sum())
        pn = float(np.mean(pred == "neutral"))
        changed, fixed, prompt = describe(c, log_full)

        comp = deltas[deltas["b"] == c.cid]
        comp_txt = "; ".join(
            f"vs.\\ \\texttt{{{tex(d.a)}}}: {sgn(d.d_wf1)} [{sgn(d.lo)}, {sgn(d.hi)}]{'$^{\\ast}$' if d.sig else ''}"
            for d in comp.itertuples())
        result = (f"WF1 {f3(w)} [{f3(lo)}, {f3(hi)}], macro F1 {f3(m)}, accuracy {f3(acc)}; "
                  f"{100 * pn:.0f}\\% of lines predicted neutral (gold 48\\%)."
                  + (f" Paired WF1 difference {comp_txt}." if comp_txt else ""))
        rows.append({"cid": c.cid, "log": c.log, "wf1": w, "wf1_lo": lo, "wf1_hi": hi, "mf1": m, "acc": acc,
                     "pred_neutral": pn, "out_of_taxonomy": oot,
                     **{f"{k}_{l}": v[i] for k, v in (("P", p), ("R", r), ("F1", f)) for i, l in enumerate(LABELS)}})

        rep = ["\\begin{tabular}{@{}lrrrr@{}}", "\\toprule", "class & precision & recall & F1 & support \\\\", "\\midrule"]
        rep += [f"{l} & {p[i]:.3f} & {r[i]:.3f} & {f[i]:.3f} & {int(s[i])} \\\\" for i, l in enumerate(LABELS)]
        n = int(s.sum())
        rep += ["\\midrule", f"accuracy & & & {acc:.3f} & {n} \\\\",
                f"macro avg & {p.mean():.3f} & {r.mean():.3f} & {f.mean():.3f} & {n} \\\\",
                f"weighted avg & {(p * s).sum() / n:.3f} & {(r * s).sum() / n:.3f} & {w:.3f} & {n} \\\\",
                "\\bottomrule", "\\end{tabular}"]
        oot_txt = (f"\\\\[2pt]{{\\scriptsize {oot} repl{'ies' if oot != 1 else 'y'} without a valid label, scored as wrong.}}"
                   if oot else "")
        entries.append("\n".join([
            "\\noindent\\begin{minipage}{\\linewidth}",
            f"\\textbf{{\\texttt{{{tex(c.cid)}}}}} \\quad {{\\small {BACKBONE[c.cid.split('-')[0]]}; log \\texttt{{logs/{tex(c.log)}}}}}\\\\[2pt]",
            "\\begin{minipage}[t]{0.53\\linewidth}\\scriptsize",
            f"\\textbf{{Question.}} {question(c.cid)}\\\\[1pt]",
            f"\\textbf{{What changed.}} {changed}\\\\[1pt]",
            f"\\textbf{{What stayed fixed.}} {fixed}\\\\[1pt]",
            f"\\textbf{{Prompt.}} {prompt}\\\\[1pt]",
            f"\\textbf{{Result.}} {result}",
            "\\end{minipage}\\hfill",
            "\\begin{minipage}[t]{0.44\\linewidth}\\vspace{0pt}\\scriptsize\\centering",
            *rep, oot_txt,
            "\\end{minipage}",
            "\\end{minipage}\\par\\medskip\n"]))

    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS / "i_catalogue.csv", index=False)
    header = ("% GENERATED by analysis/i_catalogue.py from the run logs -- do not edit by hand.\n"
              f"% {len(TIER_B)} conditions (common.TIER_B).\n")
    OUT_TEX.write_text(header + "\n".join(entries), encoding="utf-8")
    print(f"{len(TIER_B)} entries -> {OUT_TEX}")


if __name__ == "__main__":
    main()
