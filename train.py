"""Train the multilingual (EN -> HI / MR) Transformer end-to-end.

    python train.py                  # full run
    python train.py --smoke          # tiny run to check the pipeline
    python train.py --resume         # continue from checkpoints/last.pt
    python train.py --eval-only      # recompute test metrics from checkpoints/best.pt
"""
import argparse, json, math, os, random, time
import torch
import torch.nn.functional as F
from datasets import load_dataset
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, decoders, trainers
from torchmetrics.text import BLEUScore
from transformer import Transformer, get_device

CKPT = 'checkpoints'
SPECIALS = ['[PAD]', '[UNK]', '[BOS]', '[EOS]', '<2hi>', '<2mr>']
PAD, UNK, BOS, EOS = range(4)
LANGS = {'hi': 'en-hi', 'mr': 'en-mr'}

p = argparse.ArgumentParser()
p.add_argument('--epochs', type=int, default=12)
p.add_argument('--n-hi', type=int, default=250_000, help='Hindi training pairs to use (opus-100 has 534k)')
p.add_argument('--mr-upsample', type=int, default=4, help='repeat Marathi pairs so the small language is not drowned out')
p.add_argument('--max-len', type=int, default=64, help='max BPE tokens per side')
p.add_argument('--vocab', type=int, default=16_000)
p.add_argument('--batch-tokens', type=int, default=6000)
p.add_argument('--d-model', type=int, default=512)
p.add_argument('--layers', type=int, default=6)
p.add_argument('--warmup', type=int, default=4000)
p.add_argument('--smoke', action='store_true')
p.add_argument('--resume', action='store_true')
p.add_argument('--eval-only', action='store_true')
p.add_argument('--dropout', type=float, default=0.1)
p.add_argument('--beam', type=int, default=1, help='beam width for BLEU decoding (1 = greedy)')
p.add_argument('--clean', action='store_true', help='drop noisy training pairs (wrong script, length mismatch, junk, duplicates)')
p.add_argument('--init-from', help='warm-start weights/optimizer/LR from this checkpoint, then train a fresh run of --epochs')
args = p.parse_args()
if os.name == 'nt':  # keep Windows from sleeping mid-run (ES_CONTINUOUS | ES_SYSTEM_REQUIRED); lid-close still obeys power settings
    import ctypes; ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
if args.smoke:
    args.epochs, args.n_hi, args.mr_upsample, args.d_model, args.layers, args.warmup = 1, 3000, 1, 128, 2, 100
os.makedirs(CKPT, exist_ok=True)
random.seed(0); torch.manual_seed(0)
device = get_device()


# ---------------- data ----------------
def load_pairs(lang, split, limit=None):
    ds = load_dataset('Helsinki-NLP/opus-100', LANGS[lang], split=split)
    if limit:
        ds = ds.shuffle(seed=0).select(range(min(limit, len(ds))))
    pairs = [(t['en'].strip(), t[lang].strip()) for t in ds['translation']]
    pairs = [(e, x) for e, x in pairs if e and x]
    return clean(pairs, f'{lang}/{split}') if args.clean and split == 'train' else pairs


JUNK = ('%s', '%d', '♪', '{', '}', '<', '>', '\\', 'http', '_')

def is_clean(e, x):
    deva = sum('ऀ' <= c <= 'ॿ' for c in x)
    letters = sum(c.isalpha() for c in x)
    return (letters and deva / letters >= 0.7                       # target really is Devanagari
            and any(c.isalpha() for c in e)                          # source has words, not just symbols
            and max(len(e), len(x)) <= 3 * min(len(e), len(x)) + 10  # lengths roughly match
            and not any(j in e or j in x for j in JUNK))             # subtitle / software-string junk

def clean(pairs, name):
    seen, kept, dropped = set(), [], []
    for e, x in pairs:
        key = (e.lower(), x)
        (kept if key not in seen and is_clean(e, x) else dropped).append((e, x))
        seen.add(key)
    print(f'clean {name}: kept {len(kept)}, dropped {len(dropped)} ({100 * len(dropped) / max(1, len(pairs)):.1f}%)')
    for d in random.Random(1).sample(dropped, min(8, len(dropped))):
        print('   dropped:', d)
    return kept

assert is_clean('How are you?', 'तुम कैसे हो?') and not is_clean('How are you?', 'How are you?') \
    and not is_clean('Save %s', '%s सहेजें') and not is_clean('Hi', 'यह एक बहुत ही लंबा वाक्य है जो स्रोत से मेल नहीं खाता है बिल्कुल भी')

raw = {}
for lang in LANGS:
    raw[lang] = {
        'train': load_pairs(lang, 'train', args.n_hi if lang == 'hi' else (2000 if args.smoke else None)),
        'validation': load_pairs(lang, 'validation', 300 if args.smoke else None),
        'test': load_pairs(lang, 'test', 300 if args.smoke else None),
    }
    print(lang, {k: len(v) for k, v in raw[lang].items()})


# ---------------- tokenizer: one shared BPE vocab for English + Devanagari ----------------
tok_path = f'{CKPT}/tokenizer.json'
if os.path.exists(tok_path) and (args.resume or args.eval_only or args.init_from):
    tok = Tokenizer.from_file(tok_path)
else:
    tok = Tokenizer(models.BPE(unk_token='[UNK]'))
    tok.normalizer = normalizers.NFKC()
    tok.pre_tokenizer = pre_tokenizers.Metaspace()
    tok.decoder = decoders.Metaspace()
    corpus = (s for lang in LANGS for pair in raw[lang]['train'] for s in pair)
    tok.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=args.vocab, min_frequency=2, special_tokens=SPECIALS))
    tok.save(tok_path)
assert [tok.token_to_id(s) for s in SPECIALS[:4]] == [PAD, UNK, BOS, EOS]


def encode(pairs, lang):
    tag = tok.token_to_id(f'<2{lang}>')
    src = tok.encode_batch([e for e, _ in pairs], add_special_tokens=False)
    tgt = tok.encode_batch([x for _, x in pairs], add_special_tokens=False)
    out = []
    for s, t in zip(src, tgt):
        if len(s.ids) <= args.max_len - 1 and len(t.ids) <= args.max_len - 2:  # drop over-long pairs
            out.append(([tag] + s.ids, [BOS] + t.ids + [EOS]))
    return out

data = {split: {lang: encode(raw[lang][split], lang) for lang in LANGS} for split in ['train', 'validation', 'test']}
train = data['train']['hi'] + data['train']['mr'] * args.mr_upsample
print('train pairs after length filter + upsampling:', len(train))


def pad(seqs):
    L = max(map(len, seqs))
    return torch.tensor([s + [PAD] * (L - len(s)) for s in seqs], dtype=torch.long)


def batches(pairs, shuffle):
    "Token-budget batches of similar length, so little compute is wasted on padding."
    idx = list(range(len(pairs)))
    if shuffle:
        random.shuffle(idx)
    out = []
    for i in range(0, len(idx), 100_000):  # sort inside large pools: similar lengths, still random
        pool = sorted(idx[i:i + 100_000], key=lambda j: len(pairs[j][1]))
        cur, cur_max = [], 0
        for j in pool:
            m = max(cur_max, len(pairs[j][0]), len(pairs[j][1]))
            if cur and m * (len(cur) + 1) > args.batch_tokens:
                out.append(cur); cur, m = [], max(len(pairs[j][0]), len(pairs[j][1]))
            cur.append(j); cur_max = m
        if cur:
            out.append(cur)
    if shuffle:
        random.shuffle(out)
    for b in out:
        yield pad([pairs[j][0] for j in b]).to(device), pad([pairs[j][1] for j in b]).to(device)


# ---------------- model ----------------
cfg = dict(vocab_size=tok.get_vocab_size(), d_model=args.d_model, ffn_hidden=4 * args.d_model, num_heads=8,
           drop_prob=args.dropout, num_layers=args.layers, max_sequence_length=args.max_len + 2, pad_id=PAD)
model = Transformer(**cfg).to(device)
for prm in model.parameters():
    if prm.dim() > 1:
        torch.nn.init.xavier_uniform_(prm)
print(f'parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M')
opt = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
# Noam schedule from "Attention Is All You Need": linear warmup, then 1/sqrt(step) decay
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: args.d_model ** -0.5 * min((s + 1) ** -0.5, (s + 1) * args.warmup ** -1.5))
amp = dict(device_type='cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda')


def run_epoch(pairs, train_mode):
    model.train(train_mode)
    tot_loss = tot_correct = tot_tokens = 0
    with torch.set_grad_enabled(train_mode):
        for step, (src, tgt) in enumerate(batches(pairs, shuffle=train_mode)):
            # teacher forcing: feed tgt[:-1], predict tgt[1:]
            dec_in, gold = tgt[:, :-1], tgt[:, 1:]
            with torch.autocast(**amp):
                logits = model(src, dec_in)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), gold.reshape(-1),
                                   ignore_index=PAD, label_smoothing=0.1 if train_mode else 0.0)
            if train_mode:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step()
            keep = gold != PAD
            n = keep.sum().item()
            tot_loss += loss.item() * n
            tot_correct += ((logits.argmax(-1) == gold) & keep).sum().item()
            tot_tokens += n
            if train_mode and step % 200 == 0:
                print(f'  step {step} loss {loss.item():.3f} lr {sched.get_last_lr()[0]:.2e} {time.strftime("%H:%M:%S")}', flush=True)
    return tot_loss / tot_tokens, tot_correct / tot_tokens


def bleu(pairs, bs=64):
    model.eval()
    preds, refs = [], []
    bs = bs if args.beam == 1 else 1  # beam search decodes one sentence at a time
    for i in range(0, len(pairs), bs):
        chunk = pairs[i:i + bs]
        src = pad([s for s, _ in chunk]).to(device)
        with torch.autocast(**amp):
            out = (model.greedy_decode(src, BOS, EOS, max_len=args.max_len) if args.beam == 1
                   else model.beam_decode(src, BOS, EOS, max_len=args.max_len, beam=args.beam))
        for row, (_, t) in zip(out.tolist(), chunk):
            row = row[1:]
            preds.append(tok.decode(row[:row.index(EOS)] if EOS in row else row))
            refs.append([tok.decode(t[1:-1])])
    return BLEUScore()(preds, refs).item() * 100, list(zip(preds[:5], [r[0] for r in refs[:5]]))


def save(path, epoch, best):
    torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(),
                'cfg': cfg, 'epoch': epoch, 'best': best}, path)


start, best = 0, float('inf')
if args.resume or args.eval_only:
    ck = torch.load(f'{CKPT}/{"best" if args.eval_only else "last"}.pt', map_location=device)
    model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched'])
    start, best = ck['epoch'] + 1, ck['best']
elif args.init_from:  # same val set, so keep its best val loss: best.pt is only replaced by a better model
    ck = torch.load(args.init_from, map_location=device)
    model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched'])
    best = ck['best']
    print(f'warm start from {args.init_from} (epoch {ck["epoch"]}, val loss {best:.3f})')

history = []
if not args.eval_only:
    hist_path = f'{CKPT}/history.json'
    if args.resume and os.path.exists(hist_path):
        history = json.load(open(hist_path))
    val = data['validation']['hi'] + data['validation']['mr']
    for epoch in range(start, args.epochs):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(train, True)
        va_loss, va_acc = run_epoch(val, False)
        history.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc, val_loss=va_loss, val_acc=va_acc,
                            minutes=(time.time() - t0) / 60))
        print(history[-1], flush=True)
        json.dump(history, open(hist_path, 'w'), indent=1)
        save(f'{CKPT}/last.pt', epoch, best)
        if va_loss < best:
            best = va_loss
            save(f'{CKPT}/best.pt', epoch, best)
    model.load_state_dict(torch.load(f'{CKPT}/best.pt', map_location=device)['model'])

# ---------------- final test metrics ----------------
metrics = {}
for lang in LANGS:
    loss, acc = run_epoch(data['test'][lang], False)
    b, samples = bleu(data['test'][lang])
    metrics[lang] = dict(token_accuracy=round(acc * 100, 2), bleu=round(b, 2), perplexity=round(math.exp(loss), 2),
                         test_pairs=len(data['test'][lang]), beam=args.beam, samples=samples)
    print(lang, {k: v for k, v in metrics[lang].items() if k != 'samples'})
allp = data['test']['hi'] + data['test']['mr']
metrics['overall_token_accuracy'] = round(run_epoch(allp, False)[1] * 100, 2)
metrics['model'] = {k: v for k, v in cfg.items()} | {'parameters_M': round(sum(p.numel() for p in model.parameters()) / 1e6, 1)}
json.dump(metrics, open(f'{CKPT}/metrics.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('overall test token accuracy:', metrics['overall_token_accuracy'])
