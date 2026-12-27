import torch
from torch import nn
from torch.nn import functional as F


class CausalConv(nn.Module):
    """Depthwise convolution with the last kernel_size - 1 inputs as history."""

    def __init__(self, channels, kernel_size, *, use_fla=False):
        super().__init__()
        self.use_fla = use_fla and kernel_size == 4
        self.keep = kernel_size - 1
        self.conv = nn.Conv1d(channels, channels, kernel_size, groups=channels, bias=False)

    def forward(self, x, history, use_cache):
        if (self.use_fla and self.training and history is None and not use_cache
                and x.is_cuda and x.dtype == torch.bfloat16):
            from fla.modules.conv.causal_conv1d import causal_conv1d

            weight = self.conv.weight.squeeze(1).to(x.dtype)
            y, _ = causal_conv1d(x, weight, activation=None, backend="triton")
            # Preserve the BF16 rounding boundary before the activation.
            return F.silu(y), None
        x = x.transpose(1, 2)
        if history is None:
            x = F.pad(x, (self.keep, 0))
        else:
            x = torch.cat((history, x), -1)
        tail = x[..., x.size(-1) - self.keep:].clone() if use_cache else None
        return F.silu(self.conv(x).transpose(1, 2)), tail
