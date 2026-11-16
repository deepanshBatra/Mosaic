# MOSAIC — Multi-Agent Council for Zero-Shot Emotion Recognition in Conversation

Diagnostic study of a multi-agent LLM council for ERC on MELD (text only). The current paper is [paper/main.tex](paper/main.tex) (rewritten after Tier B/C; the original draft is kept as [PAPER.TEX](PAPER.TEX)); the plan for the next revision is in [docs/PAPER_PLAN.md](docs/PAPER_PLAN.md).

## Layout

```
data/                         MELD train/test CSVs + the fixed 700-utterance evaluation subsample
src/
  generate_meld_subsample.py  builds data/meld_test_subsample_700.csv (seed 101)
  speaker_bio_cards_generator.ipynb   builds logs/speaker_bio_cards.txt from the TRAIN split (gpt-oss-120b)
  council_prompts_unsupervised/       system/user prompts for all 7 agents
notebooks/unsupervised/       one notebook per experimental condition (writes to logs/)
notebooks/archive/            superseded / abandoned runs (kept for the record)
scripts/
  run_ablation_sprint.py      aggregator-only re-runs on cached specialist outputs (rule + leave-one-out ablations, controls)
  generate_ablation_notebooks.py   generated the notebook versions of the same ablations
  evaluate_subsample_logs.py  quick per-log classification report on the 700 subsample
  openrouter_client.py        pinned-provider OpenRouter client with cost accounting and a budget guard
  run_pipeline.py             Tier B/C: single-prompt baselines (utt/ctx/bio/ctxbio) and the full council, any model
  run_aggregator.py           Tier B/C: aggregator-only re-runs on a cached council (rules, -agent, no-prior, repeats)
  tier_b/*.sh                 the exact batches that produced logs/tier_b/
analysis/
  common.py                   shared registry, loaders, metrics, bootstrap, figure style
  paper_tables.py             SINGLE SOURCE OF TRUTH for every number in the paper -> analysis/results/
  b_tier_results.py           Tier B/C comparisons -> results/b_tier_*
  c_paper_assets.py           figures + per-class / cost / vote tables for paper/main.tex
  a1_ ... a6_*.py             Tier A analyses (sampling validity, aggregator faithfulness, operating curve,
                              error propagation, specialist redundancy, cost) -> results/, figures/
docs/                         PAPER_PLAN.md, TIER_A_FINDINGS.md, TIER_B_FINDINGS.md
logs/                         one CSV per condition (predictions + all agent outputs)
logs/archive/                 older prompt versions and partial runs
logs/tier_b/                  Tier B/C runs (LG-*, QT-*, QN-*, L70-*), 700 rows each, with cost/provider columns
```

## Conditions → code → log

| ID | Condition | Produced by | Log |
|---|---|---|---|
| L-utt | Llama-3.1-8B, utterance only | `notebooks/unsupervised/llama3.1_8b_baseline.ipynb` | `llama3.1_8b_baseline.csv` |
| L-ctx | + 3-turn context | `llama3.1_8b_baseline_context.ipynb` | `llama3.1_8b_baseline_context.csv` |
| L-bio | + speaker bio card | `llama3.1_8b_utterance_bio_cards.ipynb` | `llama3.1_8b_utterance_bio_cards.csv` |
| L-ctx+bio | + context + bio card | `llama3.1_8b_context_bio_cards.ipynb` | `llama3.1_8b_context_bio_cards.csv` |
| L-council | full council, all Llama-3.1-8B | `llama3.1_8b_mosaic_council.ipynb` | `llama3.1_8b_mosaic_council.csv` |
| L-agg70B | council, Llama-3.3-70B aggregator | `llama3.3_70b_aggregator_mosaic_council.ipynb` | `llama3.3_70b_aggregator_mosaic_council.csv` |
| Q-utt / Q-ctx | Qwen3-VL-8B-Thinking single prompt | `qwen3_8b_baseline*.ipynb` | `qwen3_8b_baseline*.csv` |
| Q-council | full council, Qwen3-VL-8B-Thinking | `qwen3_8b_mosaic_council_subset.ipynb` | `qwen3_8b_mosaic_council_subset.csv` |
| {L,Q}-norule, {L,Q}-loo-* | aggregator re-run with rule-inverted prompt / one specialist dropped | `scripts/run_ablation_sprint.py --run-id A1..C6` | `*_ablation_norule.csv`, `*_loo_*.csv` |
| LG/QT/QN/L70-* | Tier B/C: fixed baselines, councils, controls, ablations (see docs/TIER_B_FINDINGS.md) | `scripts/run_pipeline.py`, `scripts/run_aggregator.py` | `logs/tier_b/*.csv` |
| D-utt | DeepSeek-R1-Distill-Llama-8B | `deepseek_r1_distill_llama8b_baseline.ipynb` | all 700 API calls returned empty — needs re-run |

The full registry, including descriptions and providers, is `CONDITIONS` in [analysis/paper_tables.py](analysis/paper_tables.py).

## Reproduce the paper's numbers (no API calls)

```bash
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt
.venv/Scripts/python analysis/paper_tables.py        # writes analysis/results/summary.md
```

Tier A analyses (also no API calls) are listed in [docs/TIER_A_FINDINGS.md](docs/TIER_A_FINDINGS.md).
Tier B/C results: `.venv/Scripts/python analysis/b_tier_results.py` (≈3 min), write-up in [docs/TIER_B_FINDINGS.md](docs/TIER_B_FINDINGS.md).

## Running new experiments

Tier B/C (preferred; pinned provider, every call costed, resumable):

```bash
.venv/Scripts/python scripts/run_pipeline.py --mode utt --model qwen/qwen3-14b --provider DeepInfra --reasoning off --name test --limit 1 --budget 0.05
.venv/Scripts/python scripts/run_aggregator.py --cache logs/tier_b/llama33_70b_council.csv --model meta-llama/llama-3.3-70b-instruct --provider DeepInfra --name test_agg --limit 5 --budget 0.05
```

Don't run two batches that write the same log at once; keep aggregator concurrency ≤6 on DeepInfra (429s).

Legacy:

```bash
cp .env.example .env    # add OpenRouter keys
.venv/Scripts/python scripts/run_ablation_sprint.py --run-id R1 --limit 5   # smoke test
.venv/Scripts/python scripts/run_ablation_sprint.py --run-id R1
.venv/Scripts/python scripts/run_ablation_sprint.py --run-id C1 --repair    # re-run only failed rows -> *_repaired.csv
```

## Known issues in existing logs

- **Silent neutral fallbacks.** Before the fix in `scripts/run_ablation_sprint.py`, a failed API call was logged as `neutral`. Affected: `qwen3_8b_mosaic_council_loo_contextmgr` (39 rows), `_loo_empathy` (23), `_ablation_norule` (6), `_loo_shiftdetect` (6), `_loo_socialdyn` (3), `qwen3_8b_baseline_context` (3). `paper_tables.py` reports these as `api_fail` and gives `wf1_clean`. Use `--repair` to fix without touching the original log.
- **Provider change in ablations.** Llama full-pipeline runs used Groq `llama-3.1-8b-instant` (max_tokens 1200); aggregator-only ablations used OpenRouter `meta-llama/llama-3.1-8b-instruct` (max_tokens 2048). Compare ablations against the R1/R2 controls, not only against the original council.
- **Prompt iteration on test.** Older prompt versions were scored on the test set (`logs/archive/*_0.xx.csv`); this must be disclosed in the paper.
- **Context leak in original baselines.** The original `*_context*` notebooks took context across dialogue boundaries (36% of subsample rows); the fixed versions are LG-ctx etc. The effect on L-ctx was n.s. (−0.014).
- **Out-of-taxonomy aggregator labels** (≈0.5–4%) are scored as neutral, as in the original pipeline (`parse_status = invalid_label`).
- Notebooks hard-code `PROJECT_ROOT = C:/Users/deepa/Mosaic`; change it if running elsewhere.
