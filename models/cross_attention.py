"""Section V-D: Multi-Head Cross-Attention Fusion & 1x1 Conv + BN Adapter.

Implements:
  - Cross-attention (Q = T_A W_Q, K = T_B W_K, V = T_B W_V) via PyTorch SDPA
    so 80x80 (6400-token) P3 maps do not materialize an O(N^2) attention matrix.
  - Residual + LayerNorm: Z = LayerNorm(T_A + MHA(Q, K, V)).
  - Concatenation ablation mode via 1x1 Conv.
  - 1x1 Conv + BatchNorm adapter projecting fused tokens to YOLOv10 P3/P4 channels.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class MultiHeadCrossAttention2D(nn.Module):
    """SDPA-backed Multi-Head Cross-Attention over 2D feature maps (B, C, H, W)."""

    def __init__(self, embed_dim: int, num_heads: int = 8, dropout: float = 0.0) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads}).")

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.dropout_p = dropout

        self.w_q = nn.Linear(embed_dim, embed_dim, bias=True)
        self.w_k = nn.Linear(embed_dim, embed_dim, bias=True)
        self.w_v = nn.Linear(embed_dim, embed_dim, bias=True)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, f_a: torch.Tensor, f_b: torch.Tensor) -> torch.Tensor:
        """Compute Z = LayerNorm(T_A + MHA(Q=T_A, K=T_B, V=T_B)) on (B, C, H, W) maps."""
        bsz, ch, height, width = f_a.shape
        if f_b.shape != f_a.shape:
            raise ValueError(f"Stream shape mismatch: f_a={f_a.shape} vs f_b={f_b.shape}")

        num_tokens = height * width
        t_a = f_a.flatten(2).transpose(1, 2)  # (B, N, C)
        t_b = f_b.flatten(2).transpose(1, 2)  # (B, N, C)

        q = self.w_q(t_a).view(bsz, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(t_b).view(bsz, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(t_b).view(bsz, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)

        # Memory-efficient SDPA avoids materializing a 6400x6400 attention matrix on CUDA.
        # On MPS, PyTorch's SDPA materializes the full (B, H, N, N) FP32 matrix, which
        # exceeds INT_MAX and 24 GB RAM at P3 (N=6400, B=8). Checkpointing batch=1 SDPA
        # slices keeps peak MPS memory ~1.3 GB with exact mathematical equivalence.
        attn_elems = bsz * self.num_heads * num_tokens * num_tokens
        if q.device.type == "mps" and attn_elems > 500_000_000:
            drop_p = self.dropout_p if self.training else 0.0

            def _sdpa_slice(qi: torch.Tensor, ki: torch.Tensor, vi: torch.Tensor) -> torch.Tensor:
                return F.scaled_dot_product_attention(qi, ki, vi, dropout_p=drop_p, is_causal=False)

            if self.training and torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad):
                attn_chunks = [
                    checkpoint(_sdpa_slice, q[i : i + 1], k[i : i + 1], v[i : i + 1], use_reentrant=False)
                    for i in range(bsz)
                ]
            else:
                attn_chunks = [_sdpa_slice(q[i : i + 1], k[i : i + 1], v[i : i + 1]) for i in range(bsz)]
            attn = torch.cat(attn_chunks, dim=0)
        else:
            attn = F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=self.dropout_p if self.training else 0.0,
                is_causal=False,
            )
        attn = attn.transpose(1, 2).contiguous().view(bsz, num_tokens, ch)
        z = self.norm(t_a + self.dropout(self.out_proj(attn)))
        return z.transpose(1, 2).contiguous().view(bsz, ch, height, width)


class CrossAttentionFusion(nn.Module):
    """Fuses Swin features via cross-attention or 1x1 concat and adapts to YOLO channels."""

    def __init__(
        self,
        swin_dim: int,
        yolo_dim: int,
        fusion_mode: str = "cross_attn",
        num_heads: int = 8,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if fusion_mode not in {"cross_attn", "concat"}:
            raise ValueError(f"Unsupported fusion_mode {fusion_mode!r}; expected 'cross_attn' or 'concat'.")

        self.fusion_mode = fusion_mode
        if fusion_mode == "cross_attn":
            self.cross_attn = MultiHeadCrossAttention2D(
                embed_dim=swin_dim,
                num_heads=num_heads,
                dropout=dropout,
            )
            self.concat_proj: nn.Module | None = None
        else:
            self.cross_attn = None  # type: ignore[assignment]
            self.concat_proj = nn.Sequential(
                nn.Conv2d(swin_dim * 2, swin_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(swin_dim),
                nn.ReLU(inplace=True),
            )

        # 1x1 Conv + BatchNorm adapter mapping fused Swin tokens into YOLOv10 P3/P4
        self.adapter = nn.Sequential(
            nn.Conv2d(swin_dim, yolo_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(yolo_dim),
        )

    def forward(self, f_a: torch.Tensor, f_b: torch.Tensor | None = None) -> torch.Tensor:
        """Fuse two streams (or project single stream when f_b is None) to (B, yolo_dim, H, W)."""
        if f_b is None:
            fused = f_a
        elif self.fusion_mode == "cross_attn":
            fused = self.cross_attn(f_a, f_b)
        else:
            assert self.concat_proj is not None
            fused = self.concat_proj(torch.cat([f_a, f_b], dim=1))
        return self.adapter(fused)
