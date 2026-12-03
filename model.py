import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root-mean-square norm: normalizes by RMS only (no mean subtraction, no bias).
    Cheaper and more stable than LayerNorm for LLMs (Zhang & Sennrich, 2019)."""

    def __init__(self, hidden_dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_dim))

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        norm = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (norm * self.weight.float()).to(dtype)


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class RotaryEmbedding(nn.Module):
    """RoPE (Su et al., 2021): rotates q/k by an angle proportional to their absolute
    position, so attention scores depend on *relative* distance instead of a learned/
    sinusoidal lookup table added to embeddings."""

    def __init__(self, head_dim: int, max_seq_len: int, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        positions = torch.arange(max_seq_len).float()
        freqs = torch.outer(positions, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, x, offset: int = 0):
        seq_len = x.shape[2]
        cos = self.cos_cached[offset : offset + seq_len].to(x.dtype)[None, None, :, :]
        sin = self.sin_cached[offset : offset + seq_len].to(x.dtype)[None, None, :, :]
        return x * cos + rotate_half(x) * sin


class Attention(nn.Module):
    """Multi-head self-attention with GQA: fewer kv-heads than query-heads share one
    kv cache (Ainslie et al., 2023). Uses fused SDPA; causal masking comes free from
    is_causal=True during training/prefill, and incremental decoding needs no mask
    because new tokens always attend over strictly earlier cached tokens."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        dropout: float,
        max_seq_len: int,
        rope_base: float,
    ):
        super().__init__()
        assert n_heads % n_kv_heads == 0
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.n_rep = n_heads // n_kv_heads
        self.dropout = dropout

        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=False)

        self.rope = RotaryEmbedding(self.head_dim, max_seq_len, rope_base)

    def forward(self, x, past_kv=None):
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)

        offset = 0 if past_kv is None else past_kv[0].shape[2]
        q = self.rope(q, offset)
        k = self.rope(k, offset)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        new_kv = (k, v)

        k_exp = k.repeat_interleave(self.n_rep, dim=1)
        v_exp = v.repeat_interleave(self.n_rep, dim=1)

        dropout_p = self.dropout if self.training else 0.0
        if past_kv is None and t > 1:
            out = F.scaled_dot_product_attention(
                q, k_exp, v_exp, dropout_p=dropout_p, is_causal=True
            )
        elif past_kv is not None and t > 1:
            q_pos = torch.arange(offset, offset + t, device=x.device)
            k_pos = torch.arange(offset + t, device=x.device)
            attn_mask = q_pos[:, None] >= k_pos[None, :]
            out = F.scaled_dot_product_attention(
                q, k_exp, v_exp, attn_mask=attn_mask, dropout_p=dropout_p
            )
        else:
            out = F.scaled_dot_product_attention(
                q, k_exp, v_exp, dropout_p=dropout_p
            )
        out = out.transpose(1, 2).contiguous().view(b, t, self.n_heads * self.head_dim)
        return self.o_proj(out), new_kv


class MLP(nn.Module):
    """SwiGLU FFN (Shazeer, 2020): replaces ReLU(x)W with down(silu(gate(x)) * up(x));
    the gated product carries more signal per parameter, which is why d_ff is smaller
    (~8/3 * d_model instead of 4x) for the same quality."""

    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class DecoderBlock(nn.Module):
    """Pre-norm residual block: x = x + attn(norm(x)); x = x + mlp(norm(x)).
    Pre-norm (vs the old post-norm) keeps gradients flowing in deep stacks."""

    def __init__(self, config: dict):
        super().__init__()
        self.attn_norm = RMSNorm(config["d_model"])
        self.attention = Attention(
            config["d_model"],
            config["n_heads"],
            config["n_kv_heads"],
            config["dropout"],
            config["max_seq_len"],
            config["rope_base"],
        )
        self.mlp_norm = RMSNorm(config["d_model"])
        self.mlp = MLP(config["d_model"], config["d_ff"], config["dropout"])

    def forward(self, x, past_kv=None):
        h, new_kv = self.attention(self.attn_norm(x), past_kv)
        x = x + h
        x = x + self.mlp(self.mlp_norm(x))
        return x, new_kv


class SmolLM(nn.Module):
    """Decoder-only causal LM. Input token ids -> logits over the vocabulary.
    Input/output embeddings are tied (weight sharing) to cut params by ~28M at 49k vocab."""

    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config["vocab_size"], config["d_model"])
        self.dropout = nn.Dropout(config["dropout"])
        self.blocks = nn.ModuleList(
            [DecoderBlock(config) for _ in range(config["n_layers"])]
        )
        self.norm = RMSNorm(config["d_model"])
        self.lm_head = nn.Linear(config["d_model"], config["vocab_size"], bias=False)

        self.apply(self._init_weights)
        self.lm_head.weight = self.tok_emb.weight

        for block in self.blocks:
            scale = 1.0 / math.sqrt(2 * config["n_layers"])
            block.attention.o_proj.weight.data.mul_(scale)
            block.mlp.down_proj.weight.data.mul_(scale)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, past_key_values=None):
        x = self.tok_emb(idx)
        x = self.dropout(x)
        new_kvs = []
        pasts = past_key_values if past_key_values is not None else [None] * len(self.blocks)
        for block, past in zip(self.blocks, pasts):
            x, new_kv = block(x, past)
            new_kvs.append(new_kv)
        x = self.norm(x)
        logits = self.lm_head(x)
        return logits, new_kvs

    def num_params(self, non_embedding: bool = True) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding and self.lm_head.weight is self.tok_emb.weight:
            n -= self.tok_emb.weight.numel()
        return n


def create_model(config: dict) -> SmolLM:
    return SmolLM(config)
