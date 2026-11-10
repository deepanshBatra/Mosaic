import json
from pathlib import Path

prompt_dir = Path('src/council_prompts_unsupervised')
prefixes = {
    'character_profiler': 'CHARACTER_PROFILER',
    'relational_graph_manager': 'RELATIONAL_GRAPH',
    'social_dynamics_expert': 'SOCIAL_DYNAMICS',
    'context_manager': 'CONTEXT_MANAGER',
    'emotional_shift_detector': 'EMOTIONAL_SHIFT',
    'empathy_reasoner': 'EMPATHY_REASONER',
    'council_aggregator': 'COUNCIL_AGGREGATOR',
}

print('=== PROMPT LOAD CHECK ===')
for agent, prefix in prefixes.items():
    for f in prompt_dir.glob('*.txt'):
        ns = {}
        try:
            exec(f.read_text(encoding='utf-8'), ns)
        except Exception as e:
            print(f'EXEC ERROR {f.name}: {e}')
            continue
        if prefix + '_SYSTEM' in ns and prefix + '_USER' in ns:
            sys_len = len(ns[prefix + '_SYSTEM'])
            usr_len = len(ns[prefix + '_USER'])
            print(f'OK  {f.name}: SYSTEM={sys_len}chars  USER={usr_len}chars')

print()
print('=== NOTEBOOK CELL 5 WIRING ===')
nb = json.load(open('notebooks/unsupervised/llama3.1_8b_mosaic_custom_context.ipynb', encoding='utf-8'))
cell5 = ''.join(nb['cells'][5]['source'])

# Check social_dynamics_expert gets real context
soc_ok = 'context_manager_context' in cell5 and 'social_dynamics_expert' in cell5
agg_ok = cell5.count('context_manager_context') >= 2  # at least context_manager + council_aggregator
bio_ok = 'bio_card=""  # context_manager template does not use bio_card' in cell5

print('social_dynamics_expert context fixed:', 'OK' if soc_ok else 'MISSING')
print('council_aggregator context fixed:', 'OK' if agg_ok else 'MISSING')
print('context_manager bio_card fixed:', 'OK' if bio_ok else 'MISSING')

# Count empty string context assignments remaining
empty_ctx = cell5.count('context="",')
print(f'Remaining context="" assignments: {empty_ctx} (should be 0)')

print()
print('=== FEAR/DISGUST SIGNAL PRESENCE ===')
for fname in ['context_manager.txt', 'empathy_reasoner.txt', 'emotional_shift_detector.txt', 'relational_graph_manager.txt']:
    text = (prompt_dir / fname).read_text(encoding='utf-8')
    has_fear = 'FEAR' in text and ('threat' in text.lower() or 'avoidant' in text.lower() or 'deflect' in text.lower())
    has_disgust = 'DISGUST' in text and ('dismissive' in text.lower() or 'objectionable' in text.lower())
    print(f'{fname}: FEAR_SIGNAL={has_fear} DISGUST_SIGNAL={has_disgust}')
