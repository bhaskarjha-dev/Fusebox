"""Eager PyTorch and ATen vendor library baselines for the profiled RMSNorm hotspot."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def rmsnorm_eager(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Unfused eager PyTorch RMSNorm with fp32 variance accumulation."""
    x_fp32 = x.float()
    inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x_fp32 * inv_rms).to(x.dtype) * weight


def rmsnorm_library(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Vendor ATen fused RMSNorm library call."""
    return F.rms_norm(x, (x.shape[-1],), weight=weight, eps=eps)
