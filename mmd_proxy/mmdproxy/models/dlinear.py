"""DLinear — a deliberately small second backbone.

Its job here is not to be competitive but to keep the rest of the package
honest: every conclusion about MMD selection being a proxy for gradient
selection should be checked against a model whose gradients look nothing like
CATS's. It is also what a run uses when someone wants the whole pipeline to
finish on a laptop.

Channel-independent, instance-normalised per window (which is what puts it in
the same `revin` world every other model here lives in), and a trend/seasonal
decomposition whose two halves are each one linear map from `seq_len` to
`pred_len`.
"""

import torch
import torch.nn as nn


class MovingAvg(nn.Module):
    """Moving average with the ends padded by repetition, over the time axis."""

    def __init__(self, kernel_size):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x):                       # x: [B, T, C]
        front = x[:, :1].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:].repeat(1, self.kernel_size // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        return self.avg(x.permute(0, 2, 1)).permute(0, 2, 1)


class Model(nn.Module):
    def __init__(self, seq_len, pred_len, enc_in, kernel_size=25,
                 individual=False):
        super().__init__()
        self.seq_len, self.pred_len = seq_len, pred_len
        self.decomp = MovingAvg(kernel_size)
        self.individual = individual
        n = enc_in if individual else 1
        self.trend = nn.ModuleList([nn.Linear(seq_len, pred_len) for _ in range(n)])
        self.seasonal = nn.ModuleList([nn.Linear(seq_len, pred_len) for _ in range(n)])

    def forward(self, x):                       # x: [B, seq_len, C]
        # Instance normalisation, so this model sees windows the same way every
        # other one in the registry does — and the same way `rep_revin` does.
        mean = x.mean(1, keepdim=True)
        std = torch.sqrt(x.var(1, keepdim=True, unbiased=False) + 1e-5)
        x = (x - mean) / std

        trend = self.decomp(x)
        seasonal = x - trend
        t = trend.permute(0, 2, 1)              # [B, C, seq_len]
        s = seasonal.permute(0, 2, 1)
        if self.individual:
            t = torch.stack([m(t[:, i]) for i, m in enumerate(self.trend)], dim=1)
            s = torch.stack([m(s[:, i]) for i, m in enumerate(self.seasonal)], dim=1)
        else:
            t, s = self.trend[0](t), self.seasonal[0](s)
        out = (t + s).permute(0, 2, 1)          # [B, pred_len, C]
        return out * std + mean


DEFAULTS = dict(kernel_size=25, individual=False)


def build(spec, enc_in, seq_len, pred_len, device=None):
    cfg = dict(DEFAULTS)
    cfg.update({k: v for k, v in spec.items() if k in DEFAULTS})
    return Model(seq_len, pred_len, enc_in, **cfg)
