"""Expand emotional_shift_context from 2 to 4 turns in build_agent_context_bundle."""
import json
from pathlib import Path

NB_PATH = Path("notebooks/unsupervised/llama3.1_8b_mosaic_custom_context.ipynb")

with open(NB_PATH, "r", encoding="utf-8") as f:
    nb = json.load(f)

changes_made = []

for cell_idx, cell in enumerate(nb["cells"]):
    if cell["cell_type"] != "code":
        continue
    source = "".join(cell["source"])

    # Expand emotional_shift_context window from 2 to 4 turns
    old = (
        '    speaker_latest_row = speaker_prior_rows.tail(1)\n'
        '    immediate_prior_row = prior_rows.tail(1)\n'
        '    emotional_rows = prior_rows.iloc[0:0].copy()\n'
        '    if not speaker_latest_row.empty:\n'
        '        emotional_rows = pd.concat([emotional_rows, speaker_latest_row])\n'
        '    if not immediate_prior_row.empty and (emotional_rows.empty or immediate_prior_row.index[-1] not in emotional_rows.index):\n'
        '        emotional_rows = pd.concat([emotional_rows, immediate_prior_row])\n'
        '    emotional_rows = emotional_rows.tail(2)\n'
    )
    new = (
        '    # Shift detector: speaker\'s last 2 turns + last 3 conversation turns\n'
        '    # deduplicated + sorted chronologically, capped at 4 rows.\n'
        '    # Wider window lets the detector distinguish sustained emotion\n'
        '    # from genuine one-turn shifts, reducing false surprise predictions.\n'
        '    speaker_last_2 = speaker_prior_rows.tail(2)\n'
        '    conv_last_3 = prior_rows.tail(3)\n'
        '    emotional_combined = pd.concat([speaker_last_2, conv_last_3])\n'
        '    emotional_combined = emotional_combined[\n'
        '        ~emotional_combined.index.duplicated(keep="first")\n'
        '    ].sort_index()\n'
        '    emotional_rows = emotional_combined.tail(4)\n'
    )
    if old in source:
        source = source.replace(old, new)
        changes_made.append(f"Cell {cell_idx}: expanded emotional_shift_context to 4 turns")

    cell["source"] = source.splitlines(keepends=True)

with open(NB_PATH, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print(f"Patched: {NB_PATH}")
for c in changes_made:
    print(f"  + {c}")
if not changes_made:
    print("  WARNING: No match found")
