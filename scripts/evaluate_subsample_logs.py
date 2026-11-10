import argparse
from pathlib import Path
import pandas as pd
from sklearn.metrics import classification_report, accuracy_score, f1_score

DEFAULT_LABELS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]

def load_subsample_ids(subsample_csv: Path):
    """Load Recognition_IDs and composite keys from the 700 subsample dataset."""
    if not subsample_csv.exists():
        raise FileNotFoundError(f"Subsample file not found at: {subsample_csv}")
    
    sub_df = pd.read_csv(subsample_csv)
    
    # Primary lookup: Recognition_ID (matches record_id in log CSVs)
    if "Recognition_ID" in sub_df.columns:
        rec_ids = set(sub_df["Recognition_ID"].astype(str).str.strip())
    else:
        rec_ids = set(
            sub_df["Dialogue_ID"].astype(str) + "_" +
            sub_df["Utterance_ID"].astype(str) + "_" +
            sub_df["Season"].astype(str) + "_" +
            sub_df["Episode"].astype(str)
        )
    
    # Secondary lookup: (Dialogue_ID, Utterance_ID)
    dialogue_utt_pairs = set(
        zip(sub_df["Dialogue_ID"].astype(str).str.strip(), sub_df["Utterance_ID"].astype(str).str.strip())
    )
    
    return rec_ids, dialogue_utt_pairs, len(sub_df)


def filter_subsample(df: pd.DataFrame, sub_rec_ids: set, sub_pairs: set) -> pd.DataFrame:
    """Filter a dataframe to keep only rows that belong to the subsample."""
    if "record_id" in df.columns:
        mask = df["record_id"].astype(str).str.strip().isin(sub_rec_ids)
        filtered = df[mask].copy()
        if len(filtered) > 0:
            return filtered

    # Fallback to Dialogue_ID & Utterance_ID matching if record_id is absent or not matched
    if "Dialogue_ID" in df.columns and "Utterance_ID" in df.columns:
        keys = list(zip(df["Dialogue_ID"].astype(str).str.strip(), df["Utterance_ID"].astype(str).str.strip()))
        mask = [k in sub_pairs for k in keys]
        return df[mask].copy()

    return pd.DataFrame()


def evaluate_log_file(file_path: Path, sub_rec_ids: set, sub_pairs: set, target_total: int, digits: int = 4):
    """Filter a single log CSV and print its sample set classification report."""
    print("=" * 72)
    print(f"FILE: {file_path.name}")
    print("=" * 72)
    
    try:
        df = pd.read_csv(file_path)
    except Exception as err:
        print(f"  [ERROR] Could not read CSV file: {err}\n")
        return

    # Filter to subsample rows
    filtered = filter_subsample(df, sub_rec_ids, sub_pairs)
    matched_count = len(filtered)
    
    print(f"Total Rows in File: {len(df)} | Subsample Rows Matched: {matched_count}/{target_total}")
    
    if matched_count == 0:
        print("  [WARNING] No rows matched the meld_test_subsample_700 dataset.\n")
        return

    # Identify gold emotion column
    gold_col = None
    for col in ["gold_emotion", "Emotion", "emotion", "gold"]:
        if col in filtered.columns:
            gold_col = col
            break

    # Identify predicted emotion column
    pred_col = None
    for col in ["predicted_emotion", "aggregator_prediction", "prediction", "pred", "final_prediction"]:
        if col in filtered.columns:
            pred_col = col
            break

    if not gold_col or not pred_col:
        print(f"  [WARNING] Could not find required columns (found gold: {gold_col}, pred: {pred_col}).")
        print(f"  Available columns: {list(filtered.columns)}\n")
        return

    # Standardize labels
    y_true = filtered[gold_col].astype(str).str.strip().str.lower()
    y_pred_raw = filtered[pred_col].astype(str).str.strip().str.lower()
    y_pred = y_pred_raw.where(y_pred_raw.isin(DEFAULT_LABELS), "unknown")

    unknown_count = int((y_pred == "unknown").sum())
    
    acc = accuracy_score(y_true, y_pred)
    wf1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    mf1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

    print(f"Accuracy: {acc:.{digits}f} | Weighted F1: {wf1:.{digits}f} | Macro F1: {mf1:.{digits}f}")
    if unknown_count > 0:
        print(f"Predictions mapped to 'unknown': {unknown_count}")
    print()
    print("Classification Report (Subsample 700):")
    print(classification_report(
        y_true,
        y_pred,
        labels=DEFAULT_LABELS,
        target_names=DEFAULT_LABELS,
        zero_division=0,
        digits=digits
    ))
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Filter log CSVs to meld_test_subsample_700 and display classification reports."
    )
    parser.add_argument(
        "--logs-dir",
        type=str,
        default="logs",
        help="Path to directory containing log CSV files (default: logs)"
    )
    parser.add_argument(
        "--subsample-csv",
        type=str,
        default="data/meld_test_subsample_700.csv",
        help="Path to meld_test_subsample_700.csv (default: data/meld_test_subsample_700.csv)"
    )
    parser.add_argument(
        "--file",
        type=str,
        default=None,
        help="Optional: specify a single CSV file in logs/ to evaluate"
    )
    parser.add_argument(
        "--digits",
        type=int,
        default=4,
        help="Number of decimal digits for report formatting (default: 4)"
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    logs_dir = Path(args.logs_dir)
    if not logs_dir.is_absolute():
        logs_dir = project_root / logs_dir

    subsample_path = Path(args.subsample_csv)
    if not subsample_path.is_absolute():
        subsample_path = project_root / subsample_path

    sub_rec_ids, sub_pairs, target_total = load_subsample_ids(subsample_path)

    if args.file:
        target_file = Path(args.file)
        if not target_file.is_absolute():
            target_file = logs_dir / target_file
        if not target_file.exists():
            print(f"Specified file does not exist: {target_file}")
            return
        evaluate_log_file(target_file, sub_rec_ids, sub_pairs, target_total, digits=args.digits)
    else:
        if not logs_dir.exists():
            print(f"Logs directory does not exist: {logs_dir}")
            return
        
        csv_files = sorted(logs_dir.glob("*.csv"))
        if not csv_files:
            print(f"No CSV files found in {logs_dir}")
            return

        print(f"Found {len(csv_files)} CSV files in {logs_dir.name}/.")
        print(f"Filtering against subsample dataset: {subsample_path.name} ({target_total} total records)\n")

        for csv_file in csv_files:
            evaluate_log_file(csv_file, sub_rec_ids, sub_pairs, target_total, digits=args.digits)


if __name__ == "__main__":
    main()
