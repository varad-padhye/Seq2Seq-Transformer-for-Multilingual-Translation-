import math
import torch
from torch import nn
import torch.nn.functional as F


def get_device():
    return torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')


def scaled_dot_product(q, k, v, mask=None):
    # q: (B, H, Lq, d)  k, v: (B, H, Lk, d)  mask: bool, True = blocked, broadcastable to (B, H, Lq, Lk)
    d_k = q.size(-1)
    scaled = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(d_k)
    if mask is not None:
        scaled = scaled.masked_fill(mask, float('-inf'))
    attention = F.softmax(scaled, dim=-1)
    return torch.matmul(attention, v), attention


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_sequence_length):
        super().__init__()
        even_i = torch.arange(0, d_model, 2).float()
        denominator = torch.pow(10000, even_i / d_model)
        position = torch.arange(max_sequence_length).reshape(max_sequence_length, 1)
        stacked = torch.stack([torch.sin(position / denominator), torch.cos(position / denominator)], dim=2)
        # buffer: computed once, moves with .to(device), not a trainable weight
        self.register_buffer('PE', torch.flatten(stacked, start_dim=1, end_dim=2), persistent=False)

    def forward(self, seq_len):
        return self.PE[:seq_len]


class SentenceEmbedding(nn.Module):
    "Token ids -> scaled embedding + sinusoidal position, then dropout"
    def __init__(self, vocab_size, d_model, max_sequence_length, drop_prob=0.1):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.position_encoder = PositionalEncoding(d_model, max_sequence_length)
        self.dropout = nn.Dropout(p=drop_prob)

    def forward(self, ids):
        x = self.embedding(ids) * math.sqrt(self.d_model)
        return self.dropout(x + self.position_encoder(ids.size(1)))


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.qkv_layer = nn.Linear(d_model, 3 * d_model)
        self.linear_layer = nn.Linear(d_model, d_model)
        self.attention = None  # last attention map, kept for visualisation

    def forward(self, x, mask):
        B, L, D = x.size()
        qkv = self.qkv_layer(x).reshape(B, L, self.num_heads, 3 * self.head_dim).permute(0, 2, 1, 3)
        q, k, v = qkv.chunk(3, dim=-1)
        values, self.attention = scaled_dot_product(q, k, v, mask)
        return self.linear_layer(values.permute(0, 2, 1, 3).reshape(B, L, D))


class MultiHeadCrossAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.kv_layer = nn.Linear(d_model, 2 * d_model)
        self.q_layer = nn.Linear(d_model, d_model)
        self.linear_layer = nn.Linear(d_model, d_model)
        self.attention = None

    def forward(self, x, y, mask):
        # x: encoder output (B, Ls, D) gives keys/values; y: decoder state (B, Lt, D) gives queries
        B, Ls, D = x.size()
        Lt = y.size(1)
        k, v = self.kv_layer(x).reshape(B, Ls, self.num_heads, 2 * self.head_dim).permute(0, 2, 1, 3).chunk(2, dim=-1)
        q = self.q_layer(y).reshape(B, Lt, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        values, self.attention = scaled_dot_product(q, k, v, mask)
        return self.linear_layer(values.permute(0, 2, 1, 3).reshape(B, Lt, D))


class LayerNormalization(nn.Module):
    def __init__(self, parameters_shape, eps=1e-5):
        super().__init__()
        self.parameters_shape = parameters_shape
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(parameters_shape))
        self.beta = nn.Parameter(torch.zeros(parameters_shape))

    def forward(self, inputs):
        dims = [-(i + 1) for i in range(len(self.parameters_shape))]
        mean = inputs.mean(dim=dims, keepdim=True)
        var = ((inputs - mean) ** 2).mean(dim=dims, keepdim=True)
        return self.gamma * (inputs - mean) / (var + self.eps).sqrt() + self.beta


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, hidden, drop_prob=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, hidden)
        self.linear2 = nn.Linear(hidden, d_model)
        self.dropout = nn.Dropout(p=drop_prob)

    def forward(self, x):
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


class EncoderLayer(nn.Module):
    def __init__(self, d_model, ffn_hidden, num_heads, drop_prob):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, num_heads)
        self.norm1 = LayerNormalization([d_model])
        self.dropout1 = nn.Dropout(p=drop_prob)
        self.ffn = PositionwiseFeedForward(d_model, ffn_hidden, drop_prob)
        self.norm2 = LayerNormalization([d_model])
        self.dropout2 = nn.Dropout(p=drop_prob)

    def forward(self, x, self_attention_mask):
        x = self.norm1(x + self.dropout1(self.attention(x, self_attention_mask)))
        return self.norm2(x + self.dropout2(self.ffn(x)))


class DecoderLayer(nn.Module):
    def __init__(self, d_model, ffn_hidden, num_heads, drop_prob):
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, num_heads)
        self.layer_norm1 = LayerNormalization([d_model])
        self.dropout1 = nn.Dropout(p=drop_prob)
        self.encoder_decoder_attention = MultiHeadCrossAttention(d_model, num_heads)
        self.layer_norm2 = LayerNormalization([d_model])
        self.dropout2 = nn.Dropout(p=drop_prob)
        self.ffn = PositionwiseFeedForward(d_model, ffn_hidden, drop_prob)
        self.layer_norm3 = LayerNormalization([d_model])
        self.dropout3 = nn.Dropout(p=drop_prob)

    def forward(self, x, y, self_attention_mask, cross_attention_mask):
        y = self.layer_norm1(y + self.dropout1(self.self_attention(y, self_attention_mask)))
        y = self.layer_norm2(y + self.dropout2(self.encoder_decoder_attention(x, y, cross_attention_mask)))
        return self.layer_norm3(y + self.dropout3(self.ffn(y)))


class Encoder(nn.Module):
    def __init__(self, vocab_size, d_model, ffn_hidden, num_heads, drop_prob, num_layers, max_sequence_length):
        super().__init__()
        self.sentence_embedding = SentenceEmbedding(vocab_size, d_model, max_sequence_length, drop_prob)
        self.layers = nn.ModuleList([EncoderLayer(d_model, ffn_hidden, num_heads, drop_prob) for _ in range(num_layers)])

    def forward(self, ids, mask):
        x = self.sentence_embedding(ids)
        for layer in self.layers:
            x = layer(x, mask)
        return x


class Decoder(nn.Module):
    def __init__(self, vocab_size, d_model, ffn_hidden, num_heads, drop_prob, num_layers, max_sequence_length):
        super().__init__()
        self.sentence_embedding = SentenceEmbedding(vocab_size, d_model, max_sequence_length, drop_prob)
        self.layers = nn.ModuleList([DecoderLayer(d_model, ffn_hidden, num_heads, drop_prob) for _ in range(num_layers)])

    def forward(self, x, ids, self_attention_mask, cross_attention_mask):
        y = self.sentence_embedding(ids)
        for layer in self.layers:
            y = layer(x, y, self_attention_mask, cross_attention_mask)
        return y


class Transformer(nn.Module):
    """Encoder-decoder over one shared BPE vocabulary.
    Source = [<2xx> lang tag] + English tokens; target = [BOS] + tokens + [EOS]."""
    def __init__(self, vocab_size, d_model=512, ffn_hidden=2048, num_heads=8, drop_prob=0.1,
                 num_layers=6, max_sequence_length=128, pad_id=0):
        super().__init__()
        self.pad_id = pad_id
        self.encoder = Encoder(vocab_size, d_model, ffn_hidden, num_heads, drop_prob, num_layers, max_sequence_length)
        self.decoder = Decoder(vocab_size, d_model, ffn_hidden, num_heads, drop_prob, num_layers, max_sequence_length)
        self.linear = nn.Linear(d_model, vocab_size)

    def encode(self, src):
        # padding mask (B,1,1,Ls): no query ever attends to a [PAD] key
        src_mask = (src == self.pad_id)[:, None, None, :]
        return self.encoder(src, src_mask), src_mask

    def decode(self, memory, src_mask, tgt):
        # look-ahead mask: position i may not see positions > i; plus target padding keys
        Lt = tgt.size(1)
        causal = torch.triu(torch.ones(Lt, Lt, dtype=torch.bool, device=tgt.device), diagonal=1)
        tgt_mask = causal[None, None] | (tgt == self.pad_id)[:, None, None, :]
        return self.linear(self.decoder(memory, tgt, tgt_mask, src_mask))

    def forward(self, src, tgt):
        memory, src_mask = self.encode(src)
        return self.decode(memory, src_mask, tgt)

    @torch.no_grad()
    def greedy_decode(self, src, bos_id, eos_id, max_len=100):
        "Autoregressive decoding for a batch; stops when every row has produced EOS."
        memory, src_mask = self.encode(src)
        ys = torch.full((src.size(0), 1), bos_id, dtype=torch.long, device=src.device)
        done = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
        for _ in range(max_len):
            nxt = self.decode(memory, src_mask, ys)[:, -1].argmax(-1)
            nxt = nxt.masked_fill(done, self.pad_id)
            ys = torch.cat([ys, nxt[:, None]], dim=1)
            done |= nxt == eos_id
            if done.all():
                break
        return ys

    @torch.no_grad()
    def beam_decode(self, src, bos_id, eos_id, max_len=100, beam=4, alpha=0.6):
        """Beam search for one sentence (src: (1, Ls)); returns (1, L) like greedy_decode.
        Keeps the `beam` best partial translations each step; final pick is length-normalised (score / len^alpha)."""
        memory, src_mask = self.encode(src)
        alive, finished = [([bos_id], 0.0)], []
        for _ in range(max_len):
            ys = torch.tensor([seq for seq, _ in alive], device=src.device)
            n = len(alive)
            logp = self.decode(memory.expand(n, -1, -1), src_mask.expand(n, -1, -1, -1), ys)[:, -1].float().log_softmax(-1)
            top = logp.topk(beam, dim=-1)
            cand = sorted(((seq + [t], s + v) for (seq, s), vs, ts in zip(alive, top.values.tolist(), top.indices.tolist())
                           for v, t in zip(vs, ts)), key=lambda c: -c[1])
            alive = []
            for seq, s in cand:
                (finished if seq[-1] == eos_id else alive).append((seq, s))
                if len(alive) == beam:
                    break
            if len(finished) >= beam or not alive:
                break
        best = max(finished + alive, key=lambda c: c[1] / len(c[0]) ** alpha)
        return torch.tensor([best[0]], device=src.device)
