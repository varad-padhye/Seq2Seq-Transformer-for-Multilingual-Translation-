"""Demo server.   python -m uvicorn app:app --port 8000   then open http://localhost:8000"""
import json, os
import torch
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from tokenizers import Tokenizer
from transformer import Transformer, get_device

CKPT = 'checkpoints'
PAD, UNK, BOS, EOS = range(4)
LANG_NAMES = {'hi': 'Hindi', 'mr': 'Marathi'}

device = get_device()
tok = Tokenizer.from_file(f'{CKPT}/tokenizer.json')
ck = torch.load(f'{CKPT}/best.pt', map_location=device)
model = Transformer(**ck['cfg']).to(device).eval()
model.load_state_dict(ck['model'])
MAX_SRC = ck['cfg']['max_sequence_length'] - 2

app = FastAPI(title='Sequence-to-Sequence Transformer for Multilingual Translation')


class Req(BaseModel):
    text: str = Field(min_length=1, max_length=400)
    lang: str


def show(t):  # BPE word-start marker -> visible
    return t.replace('▁', '·')


@app.post('/api/translate')
def translate(r: Req):
    if r.lang not in LANG_NAMES:
        raise HTTPException(400, f'lang must be one of {list(LANG_NAMES)}')
    enc = tok.encode(r.text.strip(), add_special_tokens=False)
    ids = [tok.token_to_id(f'<2{r.lang}>')] + enc.ids[:MAX_SRC]  # shortcut: long input is truncated to the trained length
    src = torch.tensor([ids], device=device)
    out = model.beam_decode(src, BOS, EOS, max_len=MAX_SRC + 2, beam=4)[0].tolist()
    gen = out[1:out.index(EOS)] if EOS in out else out[1:]
    # re-run the decoder on the generated prefix to read cross-attention (last layer, mean over heads)
    with torch.no_grad():
        model(src, torch.tensor([out[:len(gen) + 1]], device=device))
    att = model.decoder.layers[-1].encoder_decoder_attention.attention[0].mean(0)
    rows = att[:len(gen) + (EOS in out)].tolist()
    return {
        'translation': tok.decode(gen),
        'src_tokens': [f'<2{r.lang}>'] + [show(t) for t in enc.tokens[:MAX_SRC]],
        'tgt_tokens': [show(tok.id_to_token(i)) for i in gen] + (['[EOS]'] if EOS in out else []),
        'attention': [[round(v, 4) for v in row] for row in rows],
    }


@app.get('/api/metrics')
def metrics():
    load = lambda f: json.load(open(f'{CKPT}/{f}', encoding='utf-8')) if os.path.exists(f'{CKPT}/{f}') else None
    return {'metrics': load('metrics.json'), 'history': load('history.json')}


app.mount('/', StaticFiles(directory='static', html=True), name='static')
