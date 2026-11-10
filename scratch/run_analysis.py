import os
import pandas as pd
from sklearn.metrics import classification_report, accuracy_score, f1_score

DEFAULT_LABELS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]

log_dir = "logs"
files = sorted([f for f in os.listdir(log_dir) if f.endswith(".csv")])

out_lines = []

for fname in files:
    path = os.path.join(log_dir, fname)
    try:
        df = pd.read_csv(path)
        gold = df["gold_emotion"].astype(str).str.strip().str.lower() if "gold_emotion" in df.columns else None
        pred_col = None
        for col in ["predicted_emotion", "aggregator_prediction", "prediction", "pred"]:
            if col in df.columns:
                pred_col = col
                break
        
        out_lines.append("=" * 70)
        out_lines.append(f"FILE: {fname}")
        out_lines.append(f"Rows: {len(df)}")
        if gold is not None and pred_col is not None:
            pred = df[pred_col].astype(str).str.strip().str.lower()
            pred = pred.where(pred.isin(DEFAULT_LABELS), "unknown")
            
            acc = accuracy_score(gold, pred)
            wf1 = f1_score(gold, pred, average="weighted", zero_division=0)
            mf1 = f1_score(gold, pred, average="macro", zero_division=0)
            out_lines.append(f"Accuracy: {acc:.4f} | Weighted F1: {wf1:.4f} | Macro F1: {mf1:.4f}")
            out_lines.append(classification_report(gold, pred, labels=DEFAULT_LABELS, zero_division=0))
        else:
            out_lines.append(f"Columns available: {list(df.columns)}")
        out_lines.append("\n")
    except Exception as e:
        out_lines.append(f"Error reading {fname}: {e}\n")

with open("scratch/analysis_output.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(out_lines))

print("Wrote analysis to scratch/analysis_output.txt")
