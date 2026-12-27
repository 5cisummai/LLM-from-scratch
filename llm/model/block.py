from torch import nn
from torch.nn import functional as F

from .normalization import RMSNorm
from .attention import GatedGQA
from .delta_net import GatedDeltaNet


class SwiGLU(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.up_gate = nn.Linear(width, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x):
        up, gate = self.up_gate(x).chunk(2, dim=-1)
        return self.down(up * F.silu(gate))


class DecoderBlock(nn.Module):
    def __init__(self, config, kind):
        super().__init__()
        self.mixer_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.mixer = GatedGQA(config) if kind == "attention" else GatedDeltaNet(config)
        self.mlp_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.mlp = SwiGLU(config.d_model, config.d_ff)

    def forward(self, x, state, offset, use_cache, shared_kv=None):
        args = (self.mixer_norm(x), state, offset, use_cache)
        if shared_kv is None:
            mixed, cache = self.mixer(*args)
        else:
            mixed, cache = self.mixer(*args, shared_kv=shared_kv)
        x = x + mixed
        return x + self.mlp(self.mlp_norm(x)), cache
