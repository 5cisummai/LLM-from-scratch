from torch import nn


class RMSNorm(nn.RMSNorm):
    """Keep fp32 norm weights under autocast and return the activation dtype."""

    def forward(self, x):
        return super().forward(x.to(self.weight.dtype)).to(x.dtype)
