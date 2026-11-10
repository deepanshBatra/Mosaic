"""
generate_meld_subsample.py

Builds a two-level stratified subsample of the MELD test set:
- Level 1: Block by Season and Episode first (allocating exact utterance quotas per Season
  proportional to the full test set, with wide episode dispersion).
- Level 2: Class-balance emotion distributions within blocks (preserving full-set class proportions).
- Constraint: Keeps all dialogues whole (100% intact conversational turns for context-dependent agents).
- Target: Exactly 700 utterances across intact dialogues.

Outputs:
1. data/meld_test_subsample_700.csv: Full tabular dataset (700 rows) with all MELD metadata.
2. data/subsample_dialogue_ids.json: Reusable list of 88 unique Dialogue_IDs.
3. data/subsample_utterance_ids.json: Reusable list of 700 Recognition_IDs (Dialogue_ID_Utterance_ID_Season_Episode).
4. data/subsample_stats.json: Comprehensive audit comparing the subsample against the full test set.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_TEST_CSV = DATA_DIR / "test_sent_emo.csv"

EMOTIONS = ["neutral", "joy", "anger", "surprise", "sadness", "disgust", "fear"]
MAIN_SPEAKERS = ["Joey", "Chandler", "Ross", "Rachel", "Monica", "Phoebe"]
TARGET_TOTAL = 700
RANDOM_SEED = 101
ANNEALING_ITERS = 250000


def select_dialogues(df: pd.DataFrame, seed: int = RANDOM_SEED, iters: int = ANNEALING_ITERS,
                     target_total: int = TARGET_TOTAL, verbose: bool = True):
    """Run the stratified simulated-annealing selection.

    Returns (dlg_df, best_x, season_targets): the per-dialogue table, a 0/1 selection
    mask over its rows, and the per-season utterance targets. Pure function of
    (df, seed, iters, target_total); build_subsample() calls it with the defaults.
    """
    total_full = len(df)
    
    # Dialogue-level aggregation
    dlg_df = df.groupby("Dialogue_ID").agg(
        Season=("Season", "first"),
        Episode=("Episode", "first"),
        n_utts=("Utterance_ID", "count"),
        **{e: ("Emotion", lambda x, em=e: (x == em).sum()) for e in EMOTIONS},
        **{spk: ("Speaker", lambda x, s=spk: (x == s).sum()) for spk in MAIN_SPEAKERS}
    ).reset_index()

    N = len(dlg_df)
    dlg_utts = dlg_df["n_utts"].values.astype(np.int32)
    seasons = dlg_df["Season"].values.astype(np.int32) - 1  # 0 to 8
    episodes = dlg_df["Episode"].values.astype(np.int32)
    dlg_emo = dlg_df[EMOTIONS].values.astype(np.float64)
    dlg_spk = dlg_df[MAIN_SPEAKERS].values.astype(np.float64)

    # Season-Episode indexing for clumping penalty
    se_pairs = list(zip(seasons, episodes))
    unique_se = sorted(list(set(se_pairs)))
    se_map = {pair: idx for idx, pair in enumerate(unique_se)}
    dlg_se_idx = np.array([se_map[p] for p in se_pairs], dtype=np.int32)
    num_se = len(unique_se)

    # Calculate exact targets from full test set
    full_props = (df["Emotion"].value_counts(normalize=True)[EMOTIONS]).values
    speaker_props = np.array([(df["Speaker"] == s).mean() for s in MAIN_SPEAKERS])
    season_counts_full = np.bincount(seasons, weights=dlg_utts)
    season_targets = np.round(season_counts_full / total_full * target_total).astype(np.int32)
    season_targets[2] += target_total - season_targets.sum()  # Season 3 adjustment to reach exactly target_total

    if verbose:
        print(f"Total full utterances: {total_full}")
        print(f"Season target utterances: {season_targets.tolist()}")

    # Deterministic Simulated Annealing
    np.random.seed(seed)

    # Initial state: pick ~26.8% of dialogues per season
    x = np.zeros(N, dtype=np.int32)
    for s in range(9):
        s_indices = np.where(seasons == s)[0]
        n_pick = max(1, int(round(len(s_indices) * 0.268)))
        picks = np.random.choice(s_indices, size=n_pick, replace=False)
        x[picks] = 1

    cur_total_utts = int(np.sum(x * dlg_utts))
    cur_season_utts = np.bincount(seasons, weights=x * dlg_utts, minlength=9).astype(np.int32)
    cur_emo_counts = np.sum(x[:, None] * dlg_emo, axis=0)
    cur_spk_counts = np.sum(x[:, None] * dlg_spk, axis=0)
    cur_se_counts = np.bincount(dlg_se_idx, weights=x, minlength=num_se).astype(np.int32)

    def calc_cost(tot_u, s_u, emo_c, spk_c, se_c):
        # 1. Target total utterance penalty
        c_u = (tot_u - target_total) ** 2 * 30.0
        # 2. Season balance penalty
        c_s = np.sum((s_u - season_targets) ** 2) * 10.0
        # 3. Emotion class balance (normalized chi-squared)
        if tot_u > 0:
            sub_props = emo_c / tot_u
            c_emo = np.sum(((sub_props - full_props) ** 2) / full_props) * 100000.0
            sub_spk_props = spk_c / tot_u
            c_spk = np.sum(((sub_spk_props - speaker_props) ** 2) / speaker_props) * 5000.0
        else:
            c_emo = 1e9
            c_spk = 1e9
        # 4. Episode clumping penalty
        c_ep = np.sum(np.maximum(0, se_c - 1)) * 12.0
        return c_u + c_s + c_emo + c_spk + c_ep

    cur_cost = calc_cost(cur_total_utts, cur_season_utts, cur_emo_counts, cur_spk_counts, cur_se_counts)
    best_cost = cur_cost
    best_x = x.copy()

    T_init = 100.0
    T_min = 0.001

    for it in range(iters):
        T = T_init * (T_min / T_init) ** (it / iters)
        move_type = np.random.rand()

        if move_type < 0.35:
            # Flip one dialogue
            idx = np.random.randint(0, N)
            sign = -1 if x[idx] == 1 else 1

            new_tot_u = cur_total_utts + sign * dlg_utts[idx]
            new_s_u = cur_season_utts.copy()
            new_s_u[seasons[idx]] += sign * dlg_utts[idx]
            new_emo_c = cur_emo_counts + sign * dlg_emo[idx]
            new_spk_c = cur_spk_counts + sign * dlg_spk[idx]
            new_se_c = cur_se_counts.copy()
            new_se_c[dlg_se_idx[idx]] += sign

            cand_cost = calc_cost(new_tot_u, new_s_u, new_emo_c, new_spk_c, new_se_c)
            delta = cand_cost - cur_cost

            if delta < 0 or np.random.rand() < np.exp(-delta / T):
                x[idx] ^= 1
                cur_total_utts = new_tot_u
                cur_season_utts = new_s_u
                cur_emo_counts = new_emo_c
                cur_spk_counts = new_spk_c
                cur_se_counts = new_se_c
                cur_cost = cand_cost
                if cur_cost < best_cost:
                    best_cost = cur_cost
                    best_x = x.copy()
        else:
            # Swap within same season
            s = np.random.randint(0, 9)
            s_selected = np.where((seasons == s) & (x == 1))[0]
            s_unselected = np.where((seasons == s) & (x == 0))[0]
            if len(s_selected) > 0 and len(s_unselected) > 0:
                out_idx = np.random.choice(s_selected)
                in_idx = np.random.choice(s_unselected)

                u_diff = dlg_utts[in_idx] - dlg_utts[out_idx]
                new_tot_u = cur_total_utts + u_diff
                new_s_u = cur_season_utts.copy()
                new_s_u[s] += u_diff
                new_emo_c = cur_emo_counts + dlg_emo[in_idx] - dlg_emo[out_idx]
                new_spk_c = cur_spk_counts + dlg_spk[in_idx] - dlg_spk[out_idx]
                new_se_c = cur_se_counts.copy()
                new_se_c[dlg_se_idx[out_idx]] -= 1
                new_se_c[dlg_se_idx[in_idx]] += 1

                cand_cost = calc_cost(new_tot_u, new_s_u, new_emo_c, new_spk_c, new_se_c)
                delta = cand_cost - cur_cost

                if delta < 0 or np.random.rand() < np.exp(-delta / T):
                    x[out_idx] = 0
                    x[in_idx] = 1
                    cur_total_utts = new_tot_u
                    cur_season_utts = new_s_u
                    cur_emo_counts = new_emo_c
                    cur_spk_counts = new_spk_c
                    cur_se_counts = new_se_c
                    cur_cost = cand_cost
                    if cur_cost < best_cost:
                        best_cost = cur_cost
                        best_x = x.copy()

    return dlg_df, best_x, season_targets


def build_subsample():
    print(f"Loading raw test set from {RAW_TEST_CSV}...")
    df = pd.read_csv(RAW_TEST_CSV)
    dlg_df, best_x, season_targets = select_dialogues(df)

    # Retrieve selected dialogues
    selected_dlg_df = dlg_df[best_x == 1].sort_values("Dialogue_ID").reset_index(drop=True)
    selected_dlg_ids = [int(x) for x in selected_dlg_df["Dialogue_ID"].tolist()]

    # Extract all utterances for selected dialogues (keeping conversations intact)
    subsample_df = df[df["Dialogue_ID"].isin(set(selected_dlg_ids))].copy()
    subsample_df.sort_values(["Dialogue_ID", "Utterance_ID"], inplace=True)
    subsample_df.reset_index(drop=True, inplace=True)

    # Add Recognition_ID matching the experiment pipeline convention
    subsample_df["Recognition_ID"] = (
        subsample_df["Dialogue_ID"].astype(str) + "_" +
        subsample_df["Utterance_ID"].astype(str) + "_" +
        subsample_df["Season"].astype(str) + "_" +
        subsample_df["Episode"].astype(str)
    )

    utterance_ids = subsample_df["Recognition_ID"].tolist()

    # Verification assertions
    assert len(subsample_df) == TARGET_TOTAL, f"Expected {TARGET_TOTAL} utterances, got {len(subsample_df)}"
    assert len(selected_dlg_ids) == len(set(selected_dlg_ids)), "Duplicate dialogue IDs detected"
    for d_id in selected_dlg_ids:
        raw_count = len(df[df["Dialogue_ID"] == d_id])
        sub_count = len(subsample_df[subsample_df["Dialogue_ID"] == d_id])
        assert raw_count == sub_count, f"Dialogue {d_id} was partially sampled ({sub_count}/{raw_count})!"

    print(f"\n[OK] Subsample successfully validated:")
    print(f"  - Total Utterances: {len(subsample_df)}")
    print(f"  - Total Intact Dialogues: {len(selected_dlg_ids)}")
    print(f"  - Unique Episodes Covered: {subsample_df.groupby(['Season', 'Episode']).ngroups}")

    # Prepare stats dictionary
    sub_emo_counts = subsample_df["Emotion"].value_counts()[EMOTIONS].to_dict()
    full_emo_counts = df["Emotion"].value_counts()[EMOTIONS].to_dict()
    
    stats = {
        "metadata": {
            "target_utterances": TARGET_TOTAL,
            "actual_utterances": len(subsample_df),
            "total_dialogues": len(selected_dlg_ids),
            "total_episodes": int(subsample_df.groupby(["Season", "Episode"]).ngroups),
            "seed": RANDOM_SEED,
            "annealing_iterations": ANNEALING_ITERS,
        },
        "season_distribution": {},
        "emotion_distribution": {},
        "speaker_distribution": {},
        "dialogue_ids": selected_dlg_ids,
    }

    print("\n--- Season Breakdown ---")
    for s in range(1, 10):
        actual_u = int((subsample_df["Season"] == s).sum())
        target_u = int(season_targets[s - 1])
        full_u = int((df["Season"] == s).sum())
        d_cnt = int((selected_dlg_df["Season"] == s).sum())
        ep_cnt = int(subsample_df[subsample_df["Season"] == s]["Episode"].nunique())
        stats["season_distribution"][f"Season_{s}"] = {
            "subsample_utterances": actual_u,
            "target_utterances": target_u,
            "full_utterances": full_u,
            "subsample_pct": round(actual_u / len(subsample_df) * 100, 2),
            "full_pct": round(full_u / len(df) * 100, 2),
            "dialogue_count": d_cnt,
            "episode_count": ep_cnt,
        }
        print(f"Season {s}: {actual_u:3d} utts (target {target_u:3d}), {d_cnt:2d} dlgs across {ep_cnt:2d} eps | Sub: {actual_u/len(subsample_df)*100:5.2f}% vs Full: {full_u/len(df)*100:5.2f}%")

    print("\n--- Emotion Class Proportions ---")
    for e in EMOTIONS:
        sub_c = int(sub_emo_counts[e])
        full_c = int(full_emo_counts[e])
        sub_p = sub_c / len(subsample_df)
        full_p = full_c / len(df)
        delta_p = sub_p - full_p
        stats["emotion_distribution"][e] = {
            "subsample_count": sub_c,
            "full_count": full_c,
            "subsample_pct": round(sub_p * 100, 2),
            "full_pct": round(full_p * 100, 2),
            "delta_pct": round(delta_p * 100, 2),
        }
        print(f"{e:10s}: {sub_c:3d} ({sub_p*100:5.2f}%) vs Full {full_c:4d} ({full_p*100:5.2f}%) [delta: {delta_p*100:+5.2f}%]")

    print("\n--- Main Speaker Proportions ---")
    for spk in MAIN_SPEAKERS:
        sub_c = int((subsample_df["Speaker"] == spk).sum())
        full_c = int((df["Speaker"] == spk).sum())
        sub_p = sub_c / len(subsample_df)
        full_p = full_c / len(df)
        delta_p = sub_p - full_p
        stats["speaker_distribution"][spk] = {
            "subsample_count": sub_c,
            "full_count": full_c,
            "subsample_pct": round(sub_p * 100, 2),
            "full_pct": round(full_p * 100, 2),
            "delta_pct": round(delta_p * 100, 2),
        }
        print(f"{spk:10s}: {sub_c:3d} ({sub_p*100:5.2f}%) vs Full {full_c:4d} ({full_p*100:5.2f}%) [delta: {delta_p*100:+5.2f}%]")

    # Save output artifacts
    output_csv = DATA_DIR / "meld_test_subsample_700.csv"
    output_dlg_json = DATA_DIR / "subsample_dialogue_ids.json"
    output_utt_json = DATA_DIR / "subsample_utterance_ids.json"
    output_stats_json = DATA_DIR / "subsample_stats.json"

    print("\nSaving deliverables:")
    subsample_df.to_csv(output_csv, index=False)
    print(f"  -> {output_csv} ({len(subsample_df)} rows)")

    with open(output_dlg_json, "w", encoding="utf-8") as f:
        json.dump(selected_dlg_ids, f, indent=2)
    print(f"  -> {output_dlg_json} ({len(selected_dlg_ids)} dialogue IDs)")

    with open(output_utt_json, "w", encoding="utf-8") as f:
        json.dump(utterance_ids, f, indent=2)
    print(f"  -> {output_utt_json} ({len(utterance_ids)} utterance IDs)")

    with open(output_stats_json, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"  -> {output_stats_json}")

    return subsample_df, selected_dlg_ids, utterance_ids, stats


if __name__ == "__main__":
    build_subsample()
