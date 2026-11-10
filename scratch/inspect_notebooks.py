import os
import json

nb_dir = "notebooks/unsupervised"
files = sorted([f for f in os.listdir(nb_dir) if f.endswith(".ipynb")])

for fname in files:
    path = os.path.join(nb_dir, fname)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    print("=" * 80)
    print("NOTEBOOK:", fname)
    print("Cells count:", len(nb.get("cells", [])))
    
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    markdown_cells = [c for c in nb["cells"] if c["cell_type"] == "markdown"]
    
    print("Markdown highlights:")
    for mc in markdown_cells[:3]:
        text = "".join(mc["source"]).strip()
        if text:
            print("  -", text[:150].replace("\n", " "))
            
    print("Code snippets / imports / system prompts highlights:")
    full_code = "\n".join(["".join(c["source"]) for c in code_cells])
    if "model" in full_code:
        for line in full_code.split("\n"):
            if "model" in line.lower() and ("=" in line or ":" in line) and len(line) < 120:
                print("   [MODEL REF]", line.strip())
            if "system" in line.lower() and len(line) < 120:
                print("   [SYSTEM REF]", line.strip())
            if "agents" in line.lower() or "council" in line.lower() or "aggregator" in line.lower():
                if len(line) < 120 and ("def " in line or "class " in line or "AGENT" in line):
                    print("   [AGENT DEFINITION]", line.strip())
    print("\n")
