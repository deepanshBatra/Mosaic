"""
Derive the decomposed rule-ablation aggregator prompts from council_aggregator.txt.

The original "norule" prompt (council_aggregator_norule.txt) did not just remove the
neutral rules -- it replaced them with "without defaulting to neutral" and dropped the
surprise/disgust/fear exceptions, i.e. it INVERTED the policy. These variants remove one
rule at a time (and all three together) WITHOUT adding any anti-neutral instruction:

  rm_neutral_default  - drop the "ambiguous -> neutral" system line and the Step 5 default;
                        keep the label-specific cues as plain guidance
  rm_challenge        - replace Step 3 ("challenge / down-weight non-neutral claims") with a
                        symmetric "weigh every claim by its evidence"
  rm_exceptions       - keep the neutral default, drop the SURPRISE / DISGUST / FEAR exceptions
  rm_all              - all three removals together

Each replacement is asserted to match exactly once, so a changed base prompt fails loudly.
Usage:  python scripts/make_rule_ablation_prompts.py
"""
from pathlib import Path

PROMPTS = Path(__file__).resolve().parent.parent / "src" / "council_prompts_unsupervised"
BASE = PROMPTS / "council_aggregator.txt"
DASH = "—"

NEUTRAL_LINE = ("Make one direct emotion decision from the evidence.\n"
                "If the evidence is mixed, indirect, or ambiguous, output neutral.\n")
NEUTRAL_LINE_NEW = "Make one direct emotion decision from the evidence.\n"

STEP5_DEFAULT = (f'Step 5 {DASH} NEUTRAL DEFAULT WITH LABEL-SPECIFIC EXCEPTIONS\n'
                 'Default to "neutral" when evidence is mixed or genuinely ambiguous.\n'
                 'Before finalizing neutral, check these exceptions:\n')
STEP5_DEFAULT_NEW = (f'Step 5 {DASH} LABEL-SPECIFIC CUES\n'
                     'Check these label-specific cues:\n')

STEP3 = (f"Step 3 {DASH} CHALLENGE ANY STRONG NON-NEUTRAL CLAIM\n"
         "If a specialist predicts a non-neutral label, check whether the \\\n"
         "utterance itself contains explicit emotional evidence. If the \\\n"
         "claim is only supported by context, baseline, or inference, \\\n"
         "down-weight it.\n")
STEP3_NEW = (f"Step 3 {DASH} WEIGH EACH SPECIALIST CLAIM\n"
             "Check every specialist claim against the utterance and the \\\n"
             "excerpt, and weigh it by the strength of its supporting evidence.\n")

EXC_START = "Before finalizing neutral, check these exceptions:\n"
EXC_END = 'flags genuine_shift=true toward avoidance, prefer "fear" over "neutral".\n'
STEP5_NO_EXC_HEADER = (f"Step 5 {DASH} NEUTRAL DEFAULT WITH LABEL-SPECIFIC EXCEPTIONS\n", f"Step 5 {DASH} NEUTRAL DEFAULT\n")


def replace_once(text: str, old: str, new: str) -> str:
    n = text.count(old)
    assert n == 1, f"expected exactly one match, found {n}: {old[:60]!r}"
    return text.replace(old, new)


def rm_neutral_default(t: str) -> str:
    t = replace_once(t, NEUTRAL_LINE, NEUTRAL_LINE_NEW)
    return replace_once(t, STEP5_DEFAULT, STEP5_DEFAULT_NEW)


def rm_challenge(t: str) -> str:
    return replace_once(t, STEP3, STEP3_NEW)


def rm_exceptions(t: str) -> str:
    start = t.index(EXC_START)
    end = t.index(EXC_END) + len(EXC_END)
    assert t.count(EXC_START) == 1 and t.count(EXC_END) == 1
    t = t[:start] + t[end:]
    return replace_once(t, *STEP5_NO_EXC_HEADER)


def rm_all(t: str) -> str:
    t = replace_once(t, NEUTRAL_LINE, NEUTRAL_LINE_NEW)
    t = rm_challenge(t)
    start = t.index(STEP5_DEFAULT)
    end = t.index(EXC_END) + len(EXC_END)
    return t[:start] + t[end:]


VARIANTS = {"rm_neutral_default": rm_neutral_default, "rm_challenge": rm_challenge,
            "rm_exceptions": rm_exceptions, "rm_all": rm_all}


def main():
    base = BASE.read_text(encoding="utf-8")
    for name, fn in VARIANTS.items():
        out = fn(base)
        ns: dict = {}
        exec(out, ns)  # must still define both prompt strings and format cleanly
        ns["COUNCIL_AGGREGATOR_USER"].format(speaker="s", utterance="u", context="c", bio_card="b",
                                             prior_council_result="p", specialist_analysis_packet="k")
        path = PROMPTS / f"council_aggregator_{name}.txt"
        path.write_text(out, encoding="utf-8", newline="\n")
        print(f"wrote {path.name} ({len(out) - len(base):+d} chars vs base)")


if __name__ == "__main__":
    main()
