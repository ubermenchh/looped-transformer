from contextlib import nullcontext
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

@dataclass
class Config:
    vocab_size: int = 32000
    d_model: int = 512
    n_heads: int = 8
    d_ff: int = 1408   # ~8/3 * d_model
    n_prelude: int = 1 # unique layers before the loop
    n_core: int = 2    # layers inside the loop
    n_coda: int = 1    # unique layers after the loop
    max_loops: int = 8 # upper bound on loop iterations
    max_seq_len: int = 1024
    rope_theta: float = 10000.0
    tie_embeddings: bool = True
    dropout: float = 0.0


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        x_f = x.float()
        x_f = x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x_f * self.weight).type_as(x)

def build_rope_cache(seq_len: int, head_dim: int, theta: float, device=None):
    """Precompute cos/sin tables of shape (seq_len, head_dim)."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(t, inv_freq)                 # (T, head_dim/2)
    emb = torch.cat([freqs, freqs], dim=-1)          # (T, head_dim)
    return emb.cos(), emb.sin()


def rotate_half(x):
    # Split the last dim in two halves and rotate: (x1, x2) -> (-x2, x1)
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(q, k, cos, sin):
    # q, k: (B, H, T, D); cos, sin: (T, D) -> broadcast over B and H
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin

class Attention(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.resid_drop = nn.Dropout(cfg.dropout)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = (t.view(B, T, self.n_heads, self.head_dim).transpose(1, 2) for t in (q, k, v))
        q, k = apply_rope(q, k, cos[:T], sin[:T])
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))

class SwiGLU(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model)
        self.attn = Attention(cfg)
        self.mlp_norm = RMSNorm(cfg.d_model)
        self.mlp = SwiGLU(cfg)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.attn_norm(x), cos, sin)
        x = x + self.mlp(self.mlp_norm(x))
        return x

class LoopedTransformer(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)

        self.prelude = nn.ModuleList([Block(cfg) for _ in range(cfg.n_prelude)])
        self.core    = nn.ModuleList([Block(cfg) for _ in range(cfg.n_core)]) # shared across loops
        self.coda    = nn.ModuleList([Block(cfg) for _ in range(cfg.n_coda)])

        # Input injection: concat [state, embedded input] -> d_model
        # W/O this, the loop can forget the prompt as iterations accumulate
        self.adapter = nn.Linear(2 * cfg.d_model, cfg.d_model, bias=False)
        self.loop_norm = RMSNorm(cfg.d_model) # keeps the recurrent state bounded

        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed.weight

        cos, sin = build_rope_cache(cfg.max_seq_len, cfg.d_model // cfg.n_heads, cfg.rope_theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, n_loops: int | None = None, bptt_loops: int | None = None):
        """
        idx: (B, T) token ids
        n_loops: how many times to apply the core (default, max_loops)
        bptt_loops: if set, only the last `bptt_loops` iterations carry gradient
        """
        n_loops = n_loops or self.cfg.max_loops
        e = self.embed(idx) # (B, T, C)

        # Prelude: map tokens into the latent space the loop operates in
        x = e
        for blk in self.prelude:
            x = blk(x, self.cos, self.sin)
        inp = x # injected at every iteration

        # Initial recurrent state: small noise (Huggin-style)
        h = torch.randn_like(inp) * 0.02

        # Core loop with shared weights
        n_nograd = 0 if bptt_loops is None else max(0, n_loops - bptt_loops)
        for i in range(n_loops):
            ctx = torch.no_grad() if i < n_nograd else nullcontext()
            with ctx:
                h = self.adapter(torch.cat([h, inp], dim=-1))
                for blk in self.core:
                    h = blk(h, self.cos, self.sin)
                h = self.loop_norm(h)

        # Coda: decode the final latent state
        for blk in self.coda:
            h = blk(h, self.cos, self.sin)
        return self.lm_head(self.final_norm(h)) # (B, T, vocab)
