import torch
import torch.nn as nn
import math


class Inputembeddings(nn.Module):
    def __init__(self, d_model: int, vocab_size: int):
        super().__init__()
        self.d_model = d_model  # dimension of the model
        self.vocab_size = vocab_size  # size of the vocabulary
        self.embedding = nn.Embedding(vocab_size, d_model)  # embedding layer

    def forward(self, x):
        return self.embedding(x) * math.sqrt(self.d_model)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, seq_length: int, dropout: float):
        super().__init__()
        self.d_model = d_model
        self.seq_length = seq_length  # maximum length of the sequence
        self.dropout = nn.Dropout(dropout)  # dropout layer

        pe = torch.zeros(seq_length, d_model)  # positional encoding matrix
        pos = torch.arange(0, seq_length, dtype=torch.float).unsqueeze(
            1
        )  # adding a dimension along column
        # arrange is used to create a sequence of numbers
        div = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)  # Only the even indices are assigned the sine values
        pe[:, 1::2] = torch.cos(pos * div)  # Only the odd indices are assigned the cosine values
        pe = pe.unsqueeze(0)
        self.register_buffer(
            "pe", pe
        )  # registering the positional encoding matrix as a buffer so that it is not considered a model parameter

    def forward(self, x):
        x = x + (self.pe[:, : x.shape[1], :]).requires_grad_(False)
        return self.dropout(x)


"""class LayerNorm(nn.Module):
    def __init__(self,eps:float=1e-6):
        super().__init__()
        self.eps = eps
        self.alpha = nn.Parameter(torch.ones(1))
        self.bias = nn.Parameter(torch.zeros(1))
        
    def forward(self,x):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return self.alpha * (x - mean) / (std + self.eps) + self.bias"""


class LayerNorm(nn.Module):
    def __init__(self, hidden_dim: int, eps: float = 1e-6):
        super().__init__()
        # this creates per-feature gamma (weight) and beta (bias)
        self.norm = nn.LayerNorm(hidden_dim, eps)

    def forward(self, x):
        return self.norm(x)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        self.linear_1 = nn.Linear(d_model, d_ff)
        self.linear_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.linear_2(self.dropout(torch.relu(self.linear_1(x))))


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, h: int, dropout: float):
        super().__init__()
        self.d_model = d_model
        self.h = h
        assert d_model % h == 0

        self.d_k = d_model // h
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def atten(query, key, value, mask, dropout: nn.Dropout):
        if mask is not None and mask.dtype != torch.bool:
            mask = mask.bool()
        dropout_p = dropout.p if dropout is not None else 0.0
        out = torch.nn.functional.scaled_dot_product_attention(
            query, key, value, attn_mask=mask, dropout_p=dropout_p, is_causal=False
        )
        return out, None

    def forward(self, Q, K, V, mask):
        query = self.w_q(Q)
        key = self.w_k(K)
        value = self.w_v(V)

        query = query.view(query.shape[0], query.shape[1], self.h, self.d_k).transpose(1, 2)
        key = key.view(key.shape[0], key.shape[1], self.h, self.d_k).transpose(1, 2)
        value = value.view(value.shape[0], value.shape[1], self.h, self.d_k).transpose(1, 2)
        x, self.attention_score = MultiHeadAttention.atten(query, key, value, mask, self.dropout)

        # Concatenate heads: (batch, h, seq_len, d_k) -> (batch, seq_len, h, d_k) -> (batch, seq_len, d_model)
        x = x.transpose(1, 2).contiguous().view(x.shape[0], -1, self.h * self.d_k)

        return self.w_o(x)


class ResidualConnection(nn.Module):
    def __init__(self, d_model: int, dropout: float) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = LayerNorm(d_model)

    def forward(self, x, sublayer):
        return x + self.dropout(sublayer(self.norm(x)))


class DecoderBlock(nn.Module):
    def __init__(
        self,
        AttentionBlock: MultiHeadAttention,
        feed_forward_block: FeedForward,
        d_model: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.AttentionBlock = AttentionBlock
        self.feed_forward_block = feed_forward_block
        self.ResidualConnection = nn.ModuleList(
            [ResidualConnection(d_model, dropout) for _ in range(2)]
        )

    def forward(self, x, tgt_mask):
        x = self.ResidualConnection[0](x, lambda x: self.AttentionBlock(x, x, x, tgt_mask))
        x = self.ResidualConnection[1](x, self.feed_forward_block)
        return x


class Decoder(nn.Module):
    def __init__(self, layers: nn.ModuleList, d_model: int) -> None:
        super().__init__()
        self.layers = layers
        self.norm = LayerNorm(d_model)

    def forward(self, x, tgt_mask):
        for layer in self.layers:
            x = layer(x, tgt_mask)
        return self.norm(x)


class ProjectionLayer(nn.Module):
    def __init__(self, d_model, vocab_size) -> None:
        super().__init__()
        self.proj = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        return self.proj(x)


class Transformer(nn.Module):
    def __init__(
        self,
        decoder: Decoder,
        embedding: Inputembeddings,
        position: PositionalEncoding,
        proj_layer: ProjectionLayer,
    ) -> None:
        super().__init__()
        self.decoder = decoder
        self.embedding = embedding
        self.position = position
        self.proj_layer = proj_layer

    def forward(self, x, mask):
        x = self.embedding(x)
        x = self.position(x)
        return self.decoder(x, mask)

    def project(self, x):
        return self.proj_layer(x)


def transformer_work(
    vocab_size: int,
    seq_len: int,
    d_model: int ,
    N: int ,
    h: int ,
    dropout: float ,
    d_ff: int ,
) -> Transformer:
    embed = Inputembeddings(d_model, vocab_size)
    pos = PositionalEncoding(d_model, seq_len, dropout)

    decoder_blocks = []
    for _ in range(N):
        decoder_block_attention = MultiHeadAttention(d_model, h, dropout)
        feed_forward_block = FeedForward(d_model, d_ff, dropout)
        decoder_block = DecoderBlock(
            decoder_block_attention,
            feed_forward_block,
            d_model,
            dropout,
        )
        decoder_blocks.append(decoder_block)

    decoder = Decoder(nn.ModuleList(decoder_blocks), d_model)

    projection_layer = ProjectionLayer(d_model, vocab_size)
    Transformers = Transformer(decoder, embed, pos, projection_layer)

    for p in Transformers.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)

    return Transformers
