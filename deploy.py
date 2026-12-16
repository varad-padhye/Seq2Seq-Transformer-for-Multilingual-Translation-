"""Publish the static showcase to a free Hugging Face Space. Re-run after any change (new checkpoint,
UI edits); the Space updates within a minute.

    hf auth login                      # once, with a *write* token
    python deploy.py                   # -> https://huggingface.co/spaces/<you>/sequence-to-sequence-translator

Free Spaces can't run a PyTorch server any more, so the model runs HERE: every example sentence is
translated locally and the outputs (translation, tokens, attention) are baked into the page.
"""
import json, os, re, shutil, sys
from huggingface_hub import HfApi
import app  # loads checkpoints/best.pt + tokenizer

SPACE = 'sequence-to-sequence-translator'
CONTACT = 'https://formsubmit.co/ajax/varadpadhye21@gmail.com'  # demo-request form -> Gmail
OUT = 'build_space'

html = open('static/index.html', encoding='utf-8').read()
examples = json.loads(re.search(r"\n(\[[^\]]+\])\s*\.forEach", html).group(1).replace("'", '"'))
data = {
    'contact': CONTACT,
    'metrics': app.metrics(),
    'translations': {f'{l}|{t}': app.translate(app.Req(text=t, lang=l)) for t in examples for l in app.LANG_NAMES},
}
for k, v in data['translations'].items():
    print(k, '->', v['translation'])

page = html.replace('<script>', f'<script>window.STATIC_DATA = {json.dumps(data, ensure_ascii=False)};</script>\n<script>', 1)
shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(OUT)
open(f'{OUT}/index.html', 'w', encoding='utf-8').write(page)
open(f'{OUT}/README.md', 'w', encoding='utf-8').write('''---
title: Sequence-to-Sequence Transformer for Multilingual Translation
emoji: 🔤
colorFrom: blue
colorTo: indigo
sdk: static
pinned: false
---
From-scratch PyTorch encoder-decoder Transformer translating English to Hindi and Marathi.
''')

if '--build-only' in sys.argv:
    sys.exit(print(f'built {OUT}/index.html'))
api = HfApi()
repo = f"{api.whoami()['name']}/{SPACE}"
api.create_repo(repo, repo_type='space', space_sdk='static', exist_ok=True)
api.upload_folder(folder_path=OUT, repo_id=repo, repo_type='space', commit_message='Update showcase')
print(f'Deployed: https://huggingface.co/spaces/{repo}')
