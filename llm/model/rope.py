import torch
from torch import nn


class Rotary(nn.Module):
    def __init__(self, dim, theta):
        super().__init__()
        self.dim = dim
        self.theta = theta

    def forward(self, q, k, offset):
        # [batch, time, heads, dim]. Compute phases in fp32 even under autocast.
        freq = torch.arange(0, self.dim, 2, device=q.device).float() / self.dim
        positions = torch.arange(offset, offset + q.size(1), device=q.device)
        angles = positions[:, None] * self.theta ** (-freq)
        cos, sin = angles.cos()[:, None], angles.sin()[:, None]

        def rotate(x):
            a, b = x.float().chunk(2, dim=-1)
            return torch.cat((a * cos - b * sin, b * cos + a * sin), -1).to(x.dtype)

        return rotate(q), rotate(k) if k is not None else None
