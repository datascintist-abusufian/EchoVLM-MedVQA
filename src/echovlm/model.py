"""EchoVLM decoder: a four-layer, eight-head pre-norm autoregressive transformer
conditioned on a single visual prefix token.

The block design is adapted from the MIT-licensed echovlm repository by
Milos Vukadinovic (https://github.com/vukadinovic936/echovlm) and follows the
component sources listed in Section 4.4.5 of the manuscript:

* pre-normalised residual placement              (Xiong et al., 2020)
* RMSNorm without learned gain                   (Zhang and Sennrich, 2019)
* scaled dot-product multi-head causal attention (Vaswani et al., 2017)
* rotary position embedding, QK-norm after RoPE  (Su et al., 2024)
* grouped-query attention, supported, inactive   (Ainslie et al., 2023)
* squared ReLU feed-forward, 4x expansion        (So et al., 2021)
* tanh logit softcap = 15                        (Gemma Team, 2024)

Visual conditioning (Section 4.4.6): the 768-d pooled CLIP embedding is
concatenated at sequence position 0, the sequence is normalised, and after the
final block the prefix position is discarded before the output head, so the
returned logits correspond one-to-one with the input tokens.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

IGNORE_INDEX = -1


@dataclass
class GPTConfig:
    sequence_len: int = 64
    vocab_size: int = 50257
    n_layer: int = 4
    n_head: int = 8
    n_kv_head: int = 8
    n_embd: int = 768
    logit_softcap: float = 15.0

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head


def rms_norm(x: torch.Tensor) -> torch.Tensor:
    """RMSNorm with no learnable gain."""
    return F.rms_norm(x, (x.size(-1),))


def precompute_rotary(seq_len: int, head_dim: int, base: float = 10000.0, device=None):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(t, inv_freq)  # (T, head_dim/2)
    return freqs.cos()[None, :, None, :], freqs.sin()[None, :, None, :]  # (1, T, 1, D/2)


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    y1 = x1 * cos + x2 * sin
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat([y1, y2], dim=-1).to(x.dtype)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0 and cfg.n_head % cfg.n_kv_head == 0
        self.n_head, self.n_kv_head, self.head_dim = cfg.n_head, cfg.n_kv_head, cfg.head_dim
        self.c_q = nn.Linear(cfg.n_embd, cfg.n_head * self.head_dim, bias=False)
        self.c_k = nn.Linear(cfg.n_embd, cfg.n_kv_head * self.head_dim, bias=False)
        self.c_v = nn.Linear(cfg.n_embd, cfg.n_kv_head * self.head_dim, bias=False)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)

    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
        k = self.c_k(x).view(B, T, self.n_kv_head, self.head_dim)
        v = self.c_v(x).view(B, T, self.n_kv_head, self.head_dim)
        q, k = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)
        q, k = rms_norm(q), rms_norm(k)  # QK-norm after rotation
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))  # (B, H, T, D)
        if self.n_kv_head != self.n_head:  # grouped-query attention
            rep = self.n_head // self.n_kv_head
            k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, -1)
        return self.c_proj(y)


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=False)
        self.c_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=False)

    def forward(self, x):
        return self.c_proj(F.relu(self.c_fc(x)).square())


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.attn = CausalSelfAttention(cfg)
        self.mlp = MLP(cfg)

    def forward(self, x, cos, sin):
        x = x + self.attn(rms_norm(x), cos, sin)  # Eq. (4)
        x = x + self.mlp(rms_norm(x))  # Eq. (5)
        return x


class EchoVLMDecoder(nn.Module):
    """Trainable component of EchoVLM: 105,506,304 parameters at the default config."""

    def __init__(self, cfg: GPTConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or GPTConfig()
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)  # untied
        # +1 position for the visual prefix, generous headroom for generation.
        cos, sin = precompute_rotary(2 * cfg.sequence_len + 1, cfg.head_dim)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init_weights)
        for blk in self.blocks:  # zero-init residual projections
            nn.init.zeros_(blk.attn.c_proj.weight)
            nn.init.zeros_(blk.mlp.c_proj.weight)
        nn.init.zeros_(self.lm_head.weight)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):  # as in upstream echovlm (arXiv:2310.17813)
            fan_out, fan_in = m.weight.shape
            std = 1.0 / math.sqrt(fan_in) * min(1.0, math.sqrt(fan_out / fan_in))
            nn.init.normal_(m.weight, mean=0.0, std=std)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=1.0)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx: torch.Tensor, z: torch.Tensor, targets: torch.Tensor | None = None):
        """
        idx:     (B, T) token ids
        z:       (B, 768) pooled image embedding (zeros / shuffled for ablations)
        targets: (B, T) next-token labels, IGNORE_INDEX where unsupervised
        """
        B, T = idx.shape
        tok = self.wte(idx)
        x = torch.cat([z.to(tok.dtype).unsqueeze(1), tok], dim=1)  # prefix at position 0
        x = rms_norm(x)
        cos, sin = self.cos[:, : T + 1], self.sin[:, : T + 1]
        for blk in self.blocks:
            x = blk(x, cos, sin)
        x = rms_norm(x)[:, 1:]  # discard the visual prefix position
        logits = self.lm_head(x).float()
        c = self.cfg.logit_softcap
        logits = c * torch.tanh(logits / c)
        if targets is None:
            return logits
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=IGNORE_INDEX
        )
        return logits, loss


def parameter_budget(decoder: EchoVLMDecoder, encoder_params: int = 87_456_000) -> dict:
    """Both readings of the parameter count (Table S4)."""
    attn = sum(p.numel() for b in decoder.blocks for p in b.attn.parameters())
    mlp = sum(p.numel() for b in decoder.blocks for p in b.mlp.parameters())
    dec = decoder.num_parameters()
    return {
        "token_embedding": decoder.wte.weight.numel(),
        "output_head": decoder.lm_head.weight.numel(),
        "attention": attn,
        "feed_forward": mlp,
        "decoder_trainable": dec,
        "clip_encoder_frozen": encoder_params,
        "end_to_end": dec + encoder_params,
    }
