import pandas as pd
from pathlib import Path
from evaluate_subsample_logs import load_subsample_ids, filter_subsample, DEFAULT_LABELS
from sklearn.metrics import classification_report, accuracy_score, f1_score

sub_rec_ids, sub_pairs, target_total = load_subsample_ids(Path('data/meld_test_subsample_700.csv'))

files = [
    ('llama3.1_8b_baseline.csv', 'LLaMA Baseline (Utterance Only)'),
    ('llama3.1_8b_baseline_context.csv', 'LLaMA Naive Context'),
    ('llama3.1_8b_utterance_bio_cards.csv', 'LLaMA Utterance + Persona'),
    ('llama3.1_8b_context_bio_cards.csv', 'LLaMA Context + Persona'),
    ('llama3.1_8b_mosaic_council.csv', 'LLaMA MOSAIC Council (All-8B)'),
    ('llama3.3_70b_aggregator_mosaic_council.csv', 'LLaMA Hybrid (8B + 70B Agg)'),
    ('qwen3_8b_baseline.csv', 'Qwen3 Baseline (Utterance Only)'),
    ('qwen3_8b_baseline_context.csv', 'Qwen3 Naive Context'),
    ('qwen3_8b_mosaic_council_subset.csv', 'Qwen3 MOSAIC Council (All-8B)'),
    ('llama3.1_8b_mosaic_council_ablation_norule.csv', 'LLaMA Council (No Rule)'),
    ('llama3.1_8b_mosaic_council_loo_contextmgr.csv', 'LLaMA LOO ContextMgr'),
    ('llama3.1_8b_mosaic_council_loo_shiftdetect.csv', 'LLaMA LOO ShiftDetect'),
    ('llama3.1_8b_mosaic_council_loo_socialdyn.csv', 'LLaMA LOO SocialDyn'),
    ('llama3.1_8b_mosaic_council_loo_empathy.csv', 'LLaMA LOO Empathy'),
    ('qwen3_8b_mosaic_council_ablation_norule.csv', 'Qwen3 Council (No Rule)'),
    ('qwen3_8b_mosaic_council_loo_contextmgr.csv', 'Qwen3 LOO ContextMgr'),
    ('qwen3_8b_mosaic_council_loo_shiftdetect.csv', 'Qwen3 LOO ShiftDetect'),
    ('qwen3_8b_mosaic_council_loo_socialdyn.csv', 'Qwen3 LOO SocialDyn'),
    ('qwen3_8b_mosaic_council_loo_empathy.csv', 'Qwen3 LOO Empathy')
]

for fname, label in files:
    df = pd.read_csv(Path('logs') / fname)
    filt = filter_subsample(df, sub_rec_ids, sub_pairs)
    gold_col = next(c for c in ['gold_emotion', 'Emotion', 'emotion', 'gold'] if c in filt.columns)
    pred_col = next(c for c in ['predicted_emotion', 'aggregator_prediction', 'prediction', 'pred', 'final_prediction'] if c in filt.columns)
    y_true = filt[gold_col].astype(str).str.strip().str.lower()
    y_pred = filt[pred_col].astype(str).str.strip().str.lower().where(lambda s: s.isin(DEFAULT_LABELS), 'unknown')
    acc = accuracy_score(y_true, y_pred)
    wf1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    mf1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    rep = classification_report(y_true, y_pred, labels=DEFAULT_LABELS, target_names=DEFAULT_LABELS, output_dict=True, zero_division=0)
    print(f"=== {label} ({fname}) ===")
    print(f"Acc: {acc*100:.2f}% | WF1: {wf1*100:.2f}% | MF1: {mf1*100:.2f}%")
    neu_r = rep['neutral']['recall'] * 100
    neu_f = rep['neutral']['f1-score'] * 100
    print(f"Neutral Recall: {neu_r:.2f}% | Neutral F1: {neu_f:.2f}%")
    rec_str = " | ".join([f"{k[:3]}: {rep[k]['recall']*100:.1f}%" for k in DEFAULT_LABELS])
    f1_str = " | ".join([f"{k[:3]}: {rep[k]['f1-score']*100:.1f}%" for k in DEFAULT_LABELS])
    print("Recalls: " + rec_str)
    print("F1s:     " + f1_str)
    print()
