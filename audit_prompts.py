from pathlib import Path

prompt_dir = Path('src/council_prompts_unsupervised')

print('=== PROMPT LABEL before {context} vs ACTUAL header in build_turn_context ===')
for f in sorted(prompt_dir.glob('*.txt')):
    ns = {}
    exec(f.read_text(encoding='utf-8'), ns)
    for key in [k for k in ns if k.endswith('_USER')]:
        tmpl = ns[key]
        lines = tmpl.split('\n')
        for i, line in enumerate(lines):
            if '{context}' in line and i > 0:
                label_line = lines[i-1].strip()
                print(f'{f.name}: prompt label = "{label_line}"')

print()
print('=== ACTUAL headers set in build_agent_context_bundle ===')
actual_headers = {
    'character_profiler_context': 'Speaker prior turns (last N):',
    'relational_graph_context': 'Bilateral turns with {addressee} (last N):',
    'context_manager_context': 'Full conversation (last N turns):',
    'emotional_shift_context': 'Shift evidence (max N turns):',
    'empathy_reasoner_context': 'Recent dialogue (last N turns):',
}
for key, header in actual_headers.items():
    print(f'{key}: "{header}"')

print()
print('=== WIRING CHECK: what each agent receives in run_mosaic ===')
wiring = {
    'character_profiler':      ('character_profiler_context', 'bio_card=speaker_bio_card'),
    'relational_graph_manager':('relational_graph_context',   'bio_card=speaker_bio_card'),
    'social_dynamics_expert':  ('context=""  <-- EMPTY',      'bio_card=""  <-- EMPTY'),
    'context_manager':         ('context_manager_context',    'bio_card=speaker_bio_card (passed but not used by template)'),
    'emotional_shift_detector':('emotional_shift_context',    'bio_card=speaker_bio_card'),
    'empathy_reasoner':        ('empathy_reasoner_context',   'bio_card=""  <-- EMPTY'),
    'council_aggregator':      ('context=""  <-- EMPTY',      'bio_card=speaker_bio_card'),
}
for agent, (ctx, bio) in wiring.items():
    print(f'{agent}:')
    print(f'  context -> {ctx}')
    print(f'  bio     -> {bio}')
