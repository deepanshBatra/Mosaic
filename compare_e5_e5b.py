import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support

DEFAULT_LABELS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]

e1_df  = pd.read_csv('logs/llama3.1_8b_baseline.csv')
e5_df  = pd.read_csv('logs/llama3.1_8b_mosaic_council.csv')
e5b_df = pd.read_csv('logs/llama3.1_8b_mosaic_custom_context.csv')

def clean(df):
    df = df.copy()
    df["gold_emotion"]      = df["gold_emotion"].astype(str).str.strip().str.lower()
    df["predicted_emotion"] = df["predicted_emotion"].astype(str).str.strip().str.lower()
    df["predicted_emotion"] = df["predicted_emotion"].where(df["predicted_emotion"].isin(DEFAULT_LABELS), "neutral")
    return df

e1_df  = clean(e1_df)
e5_df  = clean(e5_df)
e5b_df = clean(e5b_df)

def get_metrics(df):
    p, r, f, _ = precision_recall_fscore_support(
        df["gold_emotion"], df["predicted_emotion"],
        labels=DEFAULT_LABELS, zero_division=0)
    wtd = f1_score(df["gold_emotion"], df["predicted_emotion"],
                   labels=DEFAULT_LABELS, average='weighted', zero_division=0)
    mac = f1_score(df["gold_emotion"], df["predicted_emotion"],
                   labels=DEFAULT_LABELS, average='macro', zero_division=0)
    return p, r, f, wtd, mac

e1p,  e1r,  e1f,  e1w,  e1m  = get_metrics(e1_df)
e5p,  e5r,  e5f,  e5w,  e5m  = get_metrics(e5_df)
e5bp, e5br, e5bf, e5bw, e5bm = get_metrics(e5b_df)

print("=== TREND: E1 vs E5 (standard) vs E5b (custom context, run 3) ===")
print(f"{'':12} {'E1':>6} {'E5':>6} {'E5b':>6} | {'E5b-E5':>8}")
print("-" * 52)
for i, lbl in enumerate(DEFAULT_LABELS):
    delta = e5bf[i] - e5f[i]
    flag = " +" if delta > 0.02 else (" -" if delta < -0.02 else "  ")
    print(f"{'F1-'+lbl:12} {e1f[i]:>6.3f} {e5f[i]:>6.3f} {e5bf[i]:>6.3f} |{delta:>+8.3f}{flag}")
print("-" * 52)
print(f"{'WtdF1':12} {e1w:>6.3f} {e5w:>6.3f} {e5bw:>6.3f} |{e5bw-e5w:>+8.3f}")
print(f"{'MacroF1':12} {e1m:>6.3f} {e5m:>6.3f} {e5bm:>6.3f} |{e5bm-e5m:>+8.3f}")

print()
print("=== NEUTRAL RECALL PROGRESSION ===")
for name, df in [("E1", e1_df), ("E5", e5_df), ("E5b", e5b_df)]:
    mask = df["gold_emotion"] == "neutral"
    rec  = (df.loc[mask, "predicted_emotion"] == "neutral").mean()
    print(f"  {name}: neutral recall = {rec:.4f}")

print()
print("=== WHERE NEUTRAL STILL LEAKS IN E5b ===")
wrong_neu = e5b_df[(e5b_df["gold_emotion"] == "neutral") &
                   (e5b_df["predicted_emotion"] != "neutral")]
print(wrong_neu["predicted_emotion"].value_counts())

print()
print("=== SURPRISE FALSE POSITIVE BREAKDOWN ===")
fp_surp = e5b_df[e5b_df["predicted_emotion"] == "surprise"]
print(fp_surp["gold_emotion"].value_counts())
print(f"Surprise precision: {(fp_surp['gold_emotion'] == 'surprise').mean():.4f}")
print(f"Total surprise predictions: {len(fp_surp)}")

if "dominant_agent" in e5b_df.columns:
    print()
    print("=== DOMINANT AGENT for remaining wrong-neutral (E5b) ===")
    print(wrong_neu["dominant_agent"].value_counts().head(8))
