# models\convtasnet_tiny.py

import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthBlock(nn.Module):
    def __init__(self, channels, hidden, kernel=3, dilation=1):
        super().__init__()

        pad = dilation * (kernel - 1)

        self.in_conv = nn.Conv1d(channels, hidden, 1)
        self.dw = nn.Conv1d(
            hidden,
            hidden,
            kernel,
            padding=pad,
            dilation=dilation,
            groups=hidden,
        )

        self.out_conv = nn.Conv1d(hidden, channels, 1)
        self.prelu = nn.PReLU()
        self.norm = nn.GroupNorm(1, hidden)

    def forward(self, x):
        y = self.in_conv(x)
        y = self.dw(y)
        y = y[:, :, :x.shape[-1]]
        y = self.prelu(y)
        y = self.norm(y)
        y = self.out_conv(y)
        return x + y


class TinyConvTasNet(nn.Module):
    def __init__(self, n_src=2):
        super().__init__()

        N = 64
        L = 16

        self.encoder = nn.Conv1d(1, N, L, stride=L // 2, bias=False)

        self.separator = nn.Sequential(
            DepthBlock(N, 128, dilation=1),
            DepthBlock(N, 128, dilation=2),
            DepthBlock(N, 128, dilation=4),
            DepthBlock(N, 128, dilation=8),
        )

        self.mask = nn.Conv1d(N, n_src * N, 1)

        self.decoder = nn.ConvTranspose1d(
            N, 1, L, stride=L // 2, bias=False
        )

        self.n_src = n_src
        self.N = N

    def forward(self, x):
        # x = [B,1,T]

        enc = self.encoder(x)

        z = self.separator(enc)

        masks = torch.sigmoid(self.mask(z))
        B, _, T = masks.shape

        masks = masks.view(B, self.n_src, self.N, T)

        masked = enc.unsqueeze(1) * masks

        outs = []
        for i in range(self.n_src):
            y = self.decoder(masked[:, i])
            outs.append(y)

        out = torch.cat(outs, dim=1)  # [B,2,T]

        return out