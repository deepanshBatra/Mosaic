import pandas as pd
from sklearn.metrics import classification_report

DEFAULT_LABELS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]

def analyze_csv(path, name):
    try:
        df = pd.read_csv(path)
        print("=" * 60)
        print("EXPERIMENT:", name)
        print("=" * 60)
        print("Total rows:", len(df))
        if "is_correct" in df.columns:
            acc = pd.to_numeric(df["is_correct"], errors="coerce").fillna(0).mean()
            print("Accuracy:", round(acc, 4))
        gold = df["gold_emotion"].astype(str).str.strip().str.lower() if "gold_emotion" in df.columns else None
        pred_col = "predicted_emotion" if "predicted_emotion" in df.columns else None
        if gold is not None and pred_col:
            pred = df[pred_col].astype(str).str.strip().str.lower()
            pred = pred.where(pred.isin(DEFAULT_LABELS), "unknown")
            print(classification_report(gold, pred, labels=DEFAULT_LABELS, target_names=DEFAULT_LABELS, zero_division=0))
        print()
    except Exception as e:
        print("ERROR reading", path, "->", e)

experiments = [
    ("logs/llama3.1_8b_baseline.csv", "E1 - Utterance Only (no context, no persona)"),
    ("logs/llama3.1_8b_baseline_context.csv", "E2 - Utterance + Context (no persona)"),
    ("logs/llama3.1_8b_utterance_bio_cards.csv", "E3 - Utterance + Static Persona (no context)"),
    ("logs/llama3.1_8b_context_bio_cards.csv", "E3b - Utterance + Context + Bio Cards"),
    ("logs/llama3.1_8b_mosaic_council.csv", "E5 - Full Council (all-8B, with context)"),
    ("logs/llama3.1_8b_mosaic_custom_context.csv", "E5b - Full Council (all-8B, custom context slices)"),
    ("logs/llama3.3_70b_aggregator_mosaic_council.csv", "E6 - Hybrid Council (8B specialists + 70B aggregator)"),
]

for path, name in experiments:
    analyze_csv(path, name)
