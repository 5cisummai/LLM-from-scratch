import torch
from torch import nn
from torch.nn import functional as F


class CausalConv(nn.Module):
    """Depthwise convolution with the last kernel_size - 1 inputs as history."""

    def __init__(self, channels, kernel_size):
        super().__init__()
        self.keep = kernel_size - 1
        self.conv = nn.Conv1d(channels, channels, kernel_size, groups=channels, bias=False)

    def forward(self, x, history, use_cache):
        x = x.transpose(1, 2)
        if history is None:
            x = F.pad(x, (self.keep, 0))
        else:
            x = torch.cat((history, x), -1)
        tail = x[..., x.size(-1) - self.keep:].clone() if use_cache else None
        return F.silu(self.conv(x).transpose(1, 2)), tail
