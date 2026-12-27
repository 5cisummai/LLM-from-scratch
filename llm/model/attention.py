import torch
from torch import nn
from torch.nn import functional as F

from .normalization import RMSNorm
from .cache import AttentionState
from .rope import Rotary


class GatedGQA(nn.Module):
    def __init__(self, config):
        super().__init__()
        a = config.attention
        self.dim = a.head_dim
        width = a.n_heads * self.dim
        kv = a.n_kv_heads * self.dim
        self.sizes = (width, kv, kv)
        self.qkv = nn.Linear(config.d_model, sum(self.sizes), bias=False)
        self.gate = nn.Linear(config.d_model, width, bias=False) if a.output_gate else None
        self.out = nn.Linear(width, config.d_model, bias=False)
        self.q_norm = RMSNorm(self.dim, eps=config.norm_eps) if a.qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.dim, eps=config.norm_eps) if a.qk_norm else nn.Identity()
        self.rope = Rotary(self.dim, config.rope_theta) if a.position_encoding == "rope" else None

    def forward(self, x, state, offset, use_cache, shared_kv=None):
        if shared_kv is None:
            q, k, v = (t.unflatten(-1, (-1, self.dim))
                       for t in self.qkv(x).split(self.sizes, -1))
            q, k = self.q_norm(q), self.k_norm(k)
            if self.rope:
                q, k = self.rope(q, k, offset)
            q, k, v = (t.transpose(1, 2) for t in (q, k, v))
            if state is not None:
                k = torch.cat((state.keys, k), 2)
                v = torch.cat((state.values, v), 2)
        else:
            q = F.linear(x, self.qkv.weight[:self.sizes[0]])
            q = self.q_norm(q.unflatten(-1, (-1, self.dim)))
            if self.rope:
                q, _ = self.rope(q, None, offset)
            q = q.transpose(1, 2)
            k, v = shared_kv.keys, shared_kv.values
        mask = None
        # SDPA aligns causal masks to the upper left, so include the prefix explicitly.
        if offset and x.size(1) > 1:
            pos = torch.arange(k.size(2), device=x.device)
            mask = pos[None, :] <= pos[offset:, None]
        cache = AttentionState(k.contiguous(), v.contiguous()) if use_cache and shared_kv is None else None
        groups = q.size(1) // k.size(1)
        if q.device.type != "cuda" and groups > 1:
            k, v = (t.repeat_interleave(groups, dim=1) for t in (k, v))
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=offset == 0,
            enable_gqa=q.size(1) != k.size(1),
        ).transpose(1, 2).flatten(2)
        if self.gate is not None:
            y = y * self.gate(x).sigmoid()
        return self.out(y), cache
