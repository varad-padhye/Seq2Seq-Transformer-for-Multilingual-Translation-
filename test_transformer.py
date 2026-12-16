"Mask self-checks: run `python test_transformer.py`."
import torch
from transformer import Transformer

torch.manual_seed(0)
m = Transformer(vocab_size=50, d_model=32, ffn_hidden=64, num_heads=4, num_layers=2, max_sequence_length=20).eval()
src = torch.randint(4, 50, (2, 7))
tgt = torch.randint(4, 50, (2, 6))

# 1. causal mask: changing a future target token must not change earlier predictions
tgt2 = tgt.clone(); tgt2[:, 4:] = torch.randint(4, 50, (2, 2))
assert torch.allclose(m(src, tgt)[:, :4], m(src, tgt2)[:, :4], atol=1e-5), 'decoder sees the future'

# 2. padding mask: extra [PAD] on the source must not change the output
src_padded = torch.cat([src, torch.zeros(2, 5, dtype=torch.long)], dim=1)
assert torch.allclose(m(src, tgt), m(src_padded, tgt), atol=1e-5), 'padding leaks into attention'

# 3. greedy decode runs and starts with BOS
out = m.greedy_decode(src, bos_id=2, eos_id=3, max_len=5)
assert out[:, 0].eq(2).all() and out.size(1) <= 6

# 4. beam search with beam=1 is exactly greedy search
for i in range(2):
    b = m.beam_decode(src[i:i + 1], bos_id=2, eos_id=3, max_len=5, beam=1)[0].tolist()
    g = m.greedy_decode(src[i:i + 1], bos_id=2, eos_id=3, max_len=5)[0].tolist()
    assert b == g[:len(b)], (b, g)
assert m.beam_decode(src[:1], bos_id=2, eos_id=3, max_len=5, beam=4)[0, 0] == 2
print('all mask checks passed')
