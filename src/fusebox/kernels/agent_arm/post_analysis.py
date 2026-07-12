"""Post-roofline-analysis coding-agent RMSNorm kernel fixing generated_v0.py defects."""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl


@triton.jit
def _agent_post_analysis_rmsnorm_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    stride_x,
    stride_y,
    n_cols,
    eps: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Fixes applied over agent_v0:
    1. Use triton.next_power_of_2(C) with column mask instead of invalid runtime tl.arange(0, C).
    2. Use actual row stride stride_x for non-contiguous views rather than assuming C.
    3. Cast x to tl.float32 BEFORE squaring and summing (prevents fp16 overflow & bf16 loss).
    4. Keep row values live in registers for a single global read pass instead of 2 passes.
    5. Pass runtime eps and replace nonexistent tl.pow/tl.cast calls.
    """
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_C)
    mask = cols < n_cols

    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=1.0).to(tl.float32)
    sq_sum = tl.sum(x * x, axis=0)  # pyrefly: ignore
    inv_rms = tl.rsqrt(sq_sum / n_cols + eps)
    normed = (x * inv_rms).to(y_ptr.dtype.element_ty)
    out = normed * w.to(y_ptr.dtype.element_ty)
    tl.store(y_ptr + row * stride_y + cols, out, mask=mask)


_AGENT_POST_KERNEL: Any = _agent_post_analysis_rmsnorm_kernel


def kernel_entry(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Post-analysis corrected Triton RMSNorm matching dual-oracle bounds across all dtypes."""
    if x.ndim != 2 or weight.ndim != 1 or x.shape[1] != weight.shape[0]:
        raise ValueError(f"Incompatible shapes: x={tuple(x.shape)}, weight={tuple(weight.shape)}")
    x_in = x if x.stride(1) == 1 else x.contiguous()
    n_rows, n_cols = x_in.shape
    y = torch.empty((n_rows, n_cols), device=x_in.device, dtype=x_in.dtype)
    if n_rows == 0 or n_cols == 0:
        return y
    block_c = triton.next_power_of_2(max(1, n_cols))
    num_warps = 4 if block_c <= 1024 else 8
    _AGENT_POST_KERNEL[(n_rows,)](
        x_in,
        weight,
        y,
        x_in.stride(0),
        y.stride(0),
        n_cols,
        eps=eps,
        BLOCK_C=block_c,
        num_warps=num_warps,
    )
    return y
