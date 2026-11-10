from pathlib import Path

files = [
    Path('notebooks/supervised/qwen3_8b_baseline.ipynb'),
    Path('notebooks/unsupervised/llama3.1_8b_baseline.ipynb'),
    Path('notebooks/unsupervised/llama3.1_8b_baseline_context.ipynb'),
    Path('notebooks/unsupervised/llama3.1_8b_context_bio_cards.ipynb'),
    Path('notebooks/unsupervised/llama3.1_8b_mosaic_council.ipynb'),
    Path('notebooks/unsupervised/llama3.1_8b_mosaic_custom_context.ipynb'),
    Path('notebooks/unsupervised/llama3.1_8b_utterance_bio_cards.ipynb'),
    Path('notebooks/unsupervised/llama3.3_70b_aggregator_mosaic_council.ipynb'),
    Path('src/speaker_bio_cards_generator.ipynb'),
]

for path in files:
    if not path.exists():
        continue
    text = path.read_text(encoding='utf-8')
    original = text
    text = text.replace('from groq import Groq', 'from openrouter import OpenRouter')
    text = text.replace('Groq', 'OpenRouter')
    text = text.replace('GROQ_API_KEY', 'OPENROUTER_API_KEY')
    text = text.replace('client.chat.completions.create(', 'client.chat.send(')
    if text != original:
        path.write_text(text, encoding='utf-8')
        print(f'updated {path}')
    else:
        print(f'no changes {path}')
