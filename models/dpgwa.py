"""Section V-C: Defect-Prior Gated Window Attention (DPGWA).

Operates per token on 2D feature maps at stride 8 (C=192, 80x80) and stride 16 (C=384, 40x40):
  F_loc   = ReLU(W_loc(F_s))
  F_ctx   = ReLU(W_ctx(Pool_w(F_s)))
  alpha   = sigmoid(W_a([F_loc; F_ctx]))
  F_DPGWA = alpha * F_loc + (1 - alpha) * F_ctx
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DPGWA(nn.Module):
    """Defect-Prior Gated Window Attention operating on 2D feature maps (B, C, H, W)."""

    def __init__(self, channels: int, window_size: int = 7) -> None:
        super().__init__()
        if channels <= 0:
            raise ValueError(f"channels must be positive, got {channels}")
        if window_size <= 0:
            raise ValueError(f"window_size must be positive, got {window_size}")

        self.channels = channels
        self.window_size = window_size

        # Per-token 1x1 linear projections W_loc, W_ctx, and gate W_a
        self.w_loc = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        self.w_ctx = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        self.w_a = nn.Conv2d(channels * 2, channels, kernel_size=1, bias=True)

    def window_pool(self, x: torch.Tensor) -> torch.Tensor:
        """Partition 2D map into w x w windows, average each window, and broadcast back."""
        bsz, ch, height, width = x.shape
        ws = self.window_size
        pad_h = (ws - height % ws) % ws
        pad_w = (ws - width % ws) % ws

        if pad_h > 0 or pad_w > 0:
            x_pad = F.pad(x, (0, pad_w, 0, pad_h), mode="constant", value=0.0)
        else:
            x_pad = x

        _, _, h_pad, w_pad = x_pad.shape
        nh = h_pad // ws
        nw = w_pad // ws

        # (B, C, nh, ws, nw, ws) -> mean over each ws x ws window -> broadcast back to tokens
        windows = x_pad.view(bsz, ch, nh, ws, nw, ws)
        pooled = windows.mean(dim=(3, 5), keepdim=True).expand(bsz, ch, nh, ws, nw, ws)
        broadcast = pooled.reshape(bsz, ch, h_pad, w_pad)
        return broadcast[:, :, :height, :width]

    def forward(self, f_s: torch.Tensor) -> torch.Tensor:
        """Apply DPGWA gating between local token features and 7x7 window-pooled context."""
        f_loc = F.relu(self.w_loc(f_s))
        f_ctx = F.relu(self.w_ctx(self.window_pool(f_s)))
        alpha = torch.sigmoid(self.w_a(torch.cat([f_loc, f_ctx], dim=1)))
        return alpha * f_loc + (1.0 - alpha) * f_ctx
