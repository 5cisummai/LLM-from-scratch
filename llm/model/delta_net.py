"""Gated delta rule (Yang et al., arXiv:2412.06464), time-major within each batch."""
import torch
from torch import nn
from torch.nn import functional as F

from .normalization import RMSNorm
from .cache import DeltaState
from .convolution import CausalConv
from .rope import Rotary


def delta_rule(q, k, v, g, beta, initial_state=None):
    """Reference recurrence. State maps each head's key space to its value space."""
    batch, length, heads, dim = q.shape
    memory = initial_state
    if memory is None:
        memory = q.new_zeros(batch, heads, dim, v.size(-1), dtype=torch.float32)
    outputs = []
    with torch.autocast(q.device.type, enabled=False):
        for t in range(length):
            key = k[:, t].float().unsqueeze(-2)
            query = q[:, t].float().unsqueeze(-2) * dim**-0.5
            memory = memory * g[:, t, :, None, None].float().exp()
            # Erase the old association at this key, then write its replacement.
            error = v[:, t].float() - (key @ memory).squeeze(-2)
            update = error * beta[:, t, :, None].float()
            memory = memory + key.transpose(-1, -2) * update.unsqueeze(-2)
            outputs.append((query @ memory).squeeze(-2))
    return torch.stack(outputs, dim=1).to(v.dtype), memory


class GatedDeltaNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.delta_net
        self.heads = d.n_heads
        self.backend = config.backend
        width = d.head_dim * d.n_heads
        values = d.value_dim * d.n_heads
        self.sizes = (width, width, values)
        self.qkv = nn.Linear(config.d_model, sum(self.sizes), bias=False)
        self.conv = CausalConv(sum(self.sizes), d.conv_kernel_size, use_fla=self.backend == "fla")
        self.controls = nn.Linear(config.d_model, 2 * d.n_heads, bias=False)
        # Start with a range of memory timescales. Invert softplus for the step bias.
        self.log_rate = nn.Parameter(torch.empty(d.n_heads).uniform_(1, 16).log())
        dt = torch.empty(d.n_heads).uniform_(-6.9, -2.3).exp()
        self.step_bias = nn.Parameter(dt.expm1().log())
        self.rope = Rotary(d.head_dim, config.rope_theta) if d.position_encoding == "rope" else None
        self.norm = RMSNorm(d.value_dim, eps=config.norm_eps)
        self.gate = nn.Linear(config.d_model, values, bias=False) if d.output_gate else None
        self.out = nn.Linear(values, config.d_model, bias=False)

    def forward(self, x, state, offset, use_cache):
        history = state.history if state is not None else None
        memory = state.memory if state is not None else None
        mixed, tail = self.conv(self.qkv(x), history, use_cache)
        q, k, v = (t.unflatten(-1, (self.heads, -1)) for t in mixed.split(self.sizes, -1))
        q, k = (F.normalize(t.float(), dim=-1).to(v.dtype) for t in (q, k))
        if self.rope:
            q, k = self.rope(q, k, offset)
        step, write = self.controls(x).float().chunk(2, dim=-1)
        g = -self.log_rate.float().exp() * F.softplus(step + self.step_bias.float())
        beta = write.sigmoid()
        if self.backend == "fla":
            if not q.is_cuda or q.dtype not in (torch.float16, torch.bfloat16):
                raise ValueError("FLA requires CUDA with fp16 or bf16 projections")
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule

            y, memory = chunk_gated_delta_rule(
                q.contiguous(), k.contiguous(), v.contiguous(), g=g, beta=beta,
                initial_state=memory, output_final_state=use_cache,
                scale=q.size(-1)**-0.5,
            )
        else:
            y, memory = delta_rule(q, k, v, g, beta, memory)
        y = self.norm(y).flatten(2)
        if self.gate is not None:
            y = y * F.silu(self.gate(x))
        return self.out(y), DeltaState(memory, tail) if use_cache else None
