"""Shared loaders, registry, metrics and plotting style for all analysis scripts.

Every analysis script imports from here so that label normalisation, failure
detection and the bootstrap are identical everywhere.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

# pandas 3 infers an Arrow string dtype whose `.values` are extension arrays, which break
# numpy broadcasting (labels == gold[:, None]). Plain object strings throughout.
pd.set_option("future.infer_string", False)

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "logs"
RESULTS = Path(__file__).resolve().parent / "results"
FIGURES = Path(__file__).resolve().parent / "figures"
SUBSAMPLE = ROOT / "data" / "meld_test_subsample_700.csv"
TEST = ROOT / "data" / "test_sent_emo.csv"

LABELS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
NON_NEUTRAL = [l for l in LABELS if l != "neutral"]
SPECIALISTS = ["character_profiler", "relational_graph_manager", "social_dynamics_expert",
               "context_manager", "emotional_shift_detector", "empathy_reasoner"]
SPECIALIST_SHORT = {"character_profiler": "char", "relational_graph_manager": "rel",
                    "social_dynamics_expert": "soc", "context_manager": "ctx",
                    "emotional_shift_detector": "shift", "empathy_reasoner": "emp"}


@dataclass(frozen=True)
class Condition:
    cid: str          # short id used in the paper / tables
    log: str          # file name in logs/
    model: str
    provider: str
    desc: str


# Registry: every condition the paper reports. Add new runs here, nowhere else.
# provider matters: LLaMA full-pipeline runs used Groq (llama-3.1-8b-instant); the
# aggregator-only ablations re-ran the aggregator through OpenRouter.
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

# ---- Tier B / C runs (logs/tier_b/, produced by scripts/run_pipeline.py and scripts/run_aggregator.py).
# Everything pinned to one host: LLaMA -> Groq (same host as the original council), Qwen3-14B -> DeepInfra.
# Single prompts use same-dialogue 3-turn context; "bio" is bio-card only (fixes the original notebooks).
_LG, _QT, _QN = "Llama-3.1-8B (Groq, OR)", "Qwen3-14B think", "Qwen3-14B no-think"
_L70 = "Llama-3.3-70B (DeepInfra)"
TIER_B = [
    Condition("LG-utt", "tier_b/llama31_8b_groq_utt.csv", _LG, "groq", "single prompt, utterance only"),
    Condition("LG-ctx", "tier_b/llama31_8b_groq_ctx.csv", _LG, "groq", "single prompt, +3-turn same-dialogue context"),
    Condition("LG-bio", "tier_b/llama31_8b_groq_bio.csv", _LG, "groq", "single prompt, +bio card only"),
    Condition("LG-ctx+bio", "tier_b/llama31_8b_groq_ctxbio.csv", _LG, "groq", "single prompt, +context +bio"),
    Condition("LG-council", "tier_b/llama31_8b_groq_council.csv", _LG, "groq", "full council re-run end to end"),
    *[Condition(f"LG-ctrl{r}", f"tier_b/llama31_8b_groq_agg_control_r{r}.csv", _LG, "groq",
                f"aggregator re-run on original packets, nothing changed (repeat {r})") for r in (1, 2, 3)],
    Condition("LG-norule-inv", "tier_b/llama31_8b_groq_agg_norule_inverted.csv", _LG, "groq", "aggregator, original rule-INVERTED prompt"),
    Condition("LG-rm-neutral", "tier_b/llama31_8b_groq_agg_rm_neutral_default.csv", _LG, "groq", "aggregator, neutral default removed"),
    Condition("LG-rm-challenge", "tier_b/llama31_8b_groq_agg_rm_challenge.csv", _LG, "groq", "aggregator, challenge-non-neutral step removed"),
    Condition("LG-rm-exceptions", "tier_b/llama31_8b_groq_agg_rm_exceptions.csv", _LG, "groq", "aggregator, surprise/disgust/fear exceptions removed"),
    Condition("LG-rm-all", "tier_b/llama31_8b_groq_agg_rm_all.csv", _LG, "groq", "aggregator, all three rules removed"),
    Condition("LG-no-prior", "tier_b/llama31_8b_groq_agg_no_prior.csv", _LG, "groq", "aggregator, no prior-prediction feedback"),
    Condition("LG-packet-only", "tier_b/llama31_8b_groq_agg_packet_only.csv", _LG, "groq", "aggregator, packet only (no context / bio)"),
    *[Condition(f"LG-loo-{s}", f"tier_b/llama31_8b_groq_agg_loo_{a}.csv", _LG, "groq", f"aggregator, -{a}")
      for s, a in (("ctx", "context_manager"), ("emp", "empathy_reasoner"), ("shf", "emotional_shift_detector"),
                   ("soc", "social_dynamics_expert"))],
    *[Condition(f"{p}-{m.replace('ctxbio', 'ctx+bio')}", f"tier_b/qwen3_14b_{t}_{m}.csv", lab, "deepinfra", desc)
      for p, t, lab in (("QT", "think", _QT), ("QN", "nothink", _QN))
      for m, desc in (("utt", "single prompt, utterance only"), ("ctx", "single prompt, +3-turn context"),
                      ("bio", "single prompt, +bio card only"), ("ctxbio", "single prompt, +context +bio"),
                      ("council", "full council"))],
    *[Condition(f"QT-ctrl{r}", f"tier_b/qwen3_14b_think_agg_control_r{r}.csv", _QT, "deepinfra",
                f"aggregator re-run on QT-council packets, nothing changed (repeat {r})") for r in (1, 2)],
    Condition("QT-rm-all", "tier_b/qwen3_14b_think_agg_rm_all.csv", _QT, "deepinfra", "aggregator, all three rules removed"),
    Condition("QT-no-prior", "tier_b/qwen3_14b_think_agg_no_prior.csv", _QT, "deepinfra", "aggregator, no prior-prediction feedback"),
    Condition("QT-norule-inv", "tier_b/qwen3_14b_think_agg_norule_inverted.csv", _QT, "deepinfra", "aggregator, rule-INVERTED prompt"),
    *[Condition(f"QT-loo-{s}", f"tier_b/qwen3_14b_think_agg_loo_{a}.csv", _QT, "deepinfra", f"aggregator, -{a}")
      for s, a in (("ctx", "context_manager"), ("emp", "empathy_reasoner"), ("shf", "emotional_shift_detector"),
                   ("soc", "social_dynamics_expert"))],
    # ---- Tier C follow-up: scale (Llama-3.3-70B, DeepInfra fp8) and Qwen no-think aggregator ablations
    *[Condition(f"L70-{m.replace('ctxbio', 'ctx+bio')}", f"tier_b/llama33_70b_{m}.csv", _L70, "deepinfra", desc)
      for m, desc in (("utt", "single prompt, utterance only"), ("ctx", "single prompt, +3-turn context"),
                      ("bio", "single prompt, +bio card only"), ("ctxbio", "single prompt, +context +bio"),
                      ("council", "full council"))],
    *[Condition(f"L70-ctrl{r}", f"tier_b/llama33_70b_agg_control_r{r}.csv", _L70, "deepinfra",
                f"aggregator re-run on L70-council packets, nothing changed (repeat {r})") for r in (1, 2)],
    Condition("L70-rm-all", "tier_b/llama33_70b_agg_rm_all.csv", _L70, "deepinfra", "aggregator, all three rules removed"),
    Condition("L70-no-prior", "tier_b/llama33_70b_agg_no_prior.csv", _L70, "deepinfra", "aggregator, no prior-prediction feedback"),
    Condition("QN-ctrl1", "tier_b/qwen3_14b_nothink_agg_control_r1.csv", _QN, "deepinfra", "aggregator re-run on QN-council packets"),
    Condition("QN-rm-all", "tier_b/qwen3_14b_nothink_agg_rm_all.csv", _QN, "deepinfra", "aggregator, all three rules removed"),
    Condition("QN-no-prior", "tier_b/qwen3_14b_nothink_agg_no_prior.csv", _QN, "deepinfra", "aggregator, no prior-prediction feedback"),
    Condition("QN-loo-shf", "tier_b/qwen3_14b_nothink_agg_loo_emotional_shift_detector.csv", _QN, "deepinfra", "aggregator, -emotional_shift_detector"),
    # ---- third model family (Gemma-3-27B-it, DeepInfra fp8): single prompts only, no council
    Condition("G27-utt", "tier_b/gemma3_27b_utt.csv", "Gemma-3-27B (DeepInfra)", "deepinfra", "single prompt, utterance only"),
    Condition("G27-ctx", "tier_b/gemma3_27b_ctx.csv", "Gemma-3-27B (DeepInfra)", "deepinfra", "single prompt, +3-turn context"),
]
CONDITIONS = CONDITIONS + TIER_B
COND = {c.cid: c for c in CONDITIONS}
# Full-pipeline council runs (specialist packets + prior-prediction feedback are in these logs)
COUNCIL_RUNS = {"L-council": "llama3.1_8b_mosaic_council.csv",
                "L-agg70B": "llama3.3_70b_aggregator_mosaic_council.csv",
                "Q-council": "qwen3_8b_mosaic_council_subset.csv"}


# ----------------------------------------------------------------------------- loading
def norm_label(x) -> str:
    s = str(x).strip().lower()
    return s if s in LABELS else "unknown"


def load_subsample() -> pd.DataFrame:
    sub = pd.read_csv(SUBSAMPLE)
    sub["rid"] = sub["Recognition_ID"].astype(str)
    sub["gold"] = sub["Emotion"].str.strip().str.lower()
    return sub


def load_test() -> pd.DataFrame:
    t = pd.read_csv(TEST)
    t["rid"] = (t["Dialogue_ID"].astype(str) + "_" + t["Utterance_ID"].astype(str) + "_"
                + t["Season"].astype(str) + "_" + t["Episode"].astype(str))
    t["gold"] = t["Emotion"].str.strip().str.lower()
    return t


def load_log(path: Path, usecols=None) -> pd.DataFrame:
    """Load a log indexed by record_id, with normalised `pred` and an `api_fail` flag
    (rows where the old runner silently wrote a fallback instead of a model answer)."""
    if usecols is not None:
        header = pd.read_csv(path, nrows=0).columns
        wanted = {"record_id", "predicted_emotion", "raw_response", "raw_aggregator_response", "reasoning", *usecols}
        usecols = [c for c in header if c in wanted]
    if usecols is not None:
        usecols = list(dict.fromkeys(usecols + [c for c in ("Dialogue_ID", "Utterance_ID", "Season", "Episode") if c in header]))
    df = pd.read_csv(path, low_memory=False, usecols=usecols)
    # One row of llama3.1_8b_context_bio_cards.csv (117_8_6_17) has a blank record_id;
    # rebuild any blank id from its components.
    blank = df["record_id"].isna()
    if blank.any() and {"Dialogue_ID", "Utterance_ID", "Season", "Episode"} <= set(df.columns):
        df.loc[blank, "record_id"] = (df.loc[blank, "Dialogue_ID"].astype(str) + "_" + df.loc[blank, "Utterance_ID"].astype(str)
                                      + "_" + df.loc[blank, "Season"].astype(str) + "_" + df.loc[blank, "Episode"].astype(str))
    df["record_id"] = df["record_id"].astype(str).str.strip()
    df = df.drop_duplicates("record_id", keep="last").set_index("record_id")
    df["pred"] = df["predicted_emotion"].map(norm_label)
    fail = pd.Series(False, index=df.index)
    for col in ("raw_response", "raw_aggregator_response"):
        if col in df.columns:
            fail |= df[col].fillna("").astype(str).str.strip().eq("")
    if "reasoning" in df.columns:
        fail |= df["reasoning"].fillna("").astype(str).str.contains("Fallback on error", regex=False)
    df["api_fail"] = fail
    return df


def predictions(cid: str, rids) -> np.ndarray | None:
    """Predictions of a registered condition aligned to `rids` (None if the log is missing)."""
    path = LOGS / COND[cid].log
    if not path.exists():
        return None
    return load_log(path, usecols=[]).reindex(rids)["pred"].fillna("unknown").values


def parse_packet(pkt) -> dict:
    """specialist_analysis_packet JSON -> {agent: (label, confidence)}. Missing -> ('neutral', 0)."""
    try:
        obj = json.loads(pkt) if isinstance(pkt, str) else {}
    except json.JSONDecodeError:
        obj = {}
    out = {}
    for a in SPECIALISTS:
        o = obj.get(a) or {}
        try:
            conf = float(o.get("confidence", 0.0))
        except (TypeError, ValueError):
            conf = 0.0
        out[a] = (norm_label(o.get("label", "neutral")), conf)
    return out


def specialist_table(council_log: str, rids) -> pd.DataFrame:
    """One row per utterance: <agent>_label, <agent>_conf for the six specialists."""
    df = load_log(LOGS / council_log, usecols=["specialist_analysis_packet"]).reindex(rids)
    rows = [parse_packet(p) for p in df["specialist_analysis_packet"]]
    out = pd.DataFrame(index=pd.Index(rids, name="rid"))
    for a in SPECIALISTS:
        out[f"{a}_label"] = [r[a][0] for r in rows]
        out[f"{a}_conf"] = [r[a][1] for r in rows]
    return out


# ----------------------------------------------------------------------------- metrics
# Vectorised replacements for sklearn's precision_recall_fscore_support(labels=LABELS,
# zero_division=0): same definitions (any label outside LABELS counts as a miss), ~100x
# faster, which matters for the bootstrap / sampling / threshold sweeps.
# Checked against sklearn by sklearn_agreement_check() below.
_CODE = {l: i for i, l in enumerate(LABELS)}
_K = len(LABELS) + 1  # last code = "anything else"


def _encode(x) -> np.ndarray:
    return np.fromiter((_CODE.get(v, _K - 1) for v in x), dtype=np.int64, count=len(x))


def prf(gold, pred):
    g, p = _encode(gold), _encode(pred)
    cm = np.bincount(g * _K + p, minlength=_K * _K).reshape(_K, _K)[:-1]  # rows: true LABELS
    tp = np.diag(cm[:, :-1]).astype(float)
    support = cm.sum(1).astype(float)
    pred_n = cm[:, :-1].sum(0).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(pred_n > 0, tp / pred_n, 0.0)
        rec = np.where(support > 0, tp / support, 0.0)
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0.0)
    return prec, rec, f1, support, float(tp.sum() / max(len(g), 1))


def wf1(g, p):
    _, _, f, s, _ = prf(g, p)
    return float((f * s).sum() / s.sum()) if s.sum() else 0.0


def mf1(g, p):
    return float(prf(g, p)[2].mean())


def sklearn_agreement_check(gold, pred) -> None:
    assert np.isclose(wf1(gold, pred), f1_score(gold, pred, labels=LABELS, average="weighted", zero_division=0))
    assert np.isclose(mf1(gold, pred), f1_score(gold, pred, labels=LABELS, average="macro", zero_division=0))
    p, r, f, _ = precision_recall_fscore_support(gold, pred, labels=LABELS, zero_division=0)
    pp, rr, ff, _, acc = prf(gold, pred)
    assert np.allclose(p, pp) and np.allclose(r, rr) and np.allclose(f, ff)
    assert np.isclose(acc, accuracy_score(gold, pred))


def metrics(gold, pred) -> dict:
    p, r, f, _, acc = prf(gold, pred)
    return {
        "acc": acc,
        "wf1": wf1(gold, pred),
        "mf1": mf1(gold, pred),
        "macro_recall": float(np.mean(r)),
        "minority_recall": float(np.mean([r[i] for i, l in enumerate(LABELS) if l != "neutral"])),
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

    def test(self, stat, point: float) -> tuple[float, float, float, float]:
        """(lo, hi, p_normal, p_percentile) for a paired difference whose full-sample value is `point`.
        p_normal = two-sided normal approximation from the bootstrap SE (resolves small p, used for Holm);
        p_percentile = 2 * min(share <= 0, share >= 0), floored at 1/n (cannot go below 1/n resamples)."""
        from math import erfc, sqrt
        vals = np.array([stat(ix) for ix in self.samples])
        lo, hi = np.percentile(vals, [2.5, 97.5])
        se = vals.std(ddof=1)
        p_norm = 1.0 if se == 0 else float(erfc(abs(point) / se / sqrt(2)))
        p_perc = max(2 * min(np.mean(vals <= 0), np.mean(vals >= 0)), 1 / len(vals))
        return float(lo), float(hi), p_norm, float(min(p_perc, 1.0))


# ----------------------------------------------------------------------------- output
def write_md(name: str, sections: list[str]) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{name}.md"
    path.write_text("\n".join(sections) + "\n", encoding="utf-8")
    return path


def md_table(df: pd.DataFrame, floatfmt=".4f") -> str:
    return df.to_markdown(index=False, floatfmt=floatfmt)


# ----------------------------------------------------------------------------- plotting
# Reference categorical palette (dataviz skill), first three slots only: they pass the
# all-pairs CVD and normal-vision checks, so they are safe for scatter/line charts.
# Every series also gets a distinct marker + line style so figures survive grayscale print.
SERIES = [
    {"color": "#2a78d6", "marker": "o", "ls": "-"},   # blue
    {"color": "#eb6834", "marker": "s", "ls": "--"},  # orange
    {"color": "#1baf7a", "marker": "^", "ls": ":"},   # aqua
]
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3de", "#ffffff"


def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "serif", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.edgecolor": INK_2, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.6, "lines.markersize": 5,
        "legend.frameon": False, "pdf.fonttype": 42,
    })
    FIGURES.mkdir(parents=True, exist_ok=True)
    return plt


def save_fig(fig, name: str):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.png", dpi=200, bbox_inches="tight")
