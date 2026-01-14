"""Triton RMSNorm kernels: pre-optimization 2-pass baseline and single-pass register-cached kernel."""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_pre_pass1_inv_rms_kernel(
    x_ptr,
    rstd_ptr,
    stride_x,
    n_cols,
    eps: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Pre-optimization pass 1: read X to compute inv_rms and write it to global memory."""
    row = tl.program_id(0)
    x_row = x_ptr + row * stride_x
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols

    x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
    sq_sum = tl.sum(x * x, axis=0)  # pyrefly: ignore
    inv_rms = tl.rsqrt(sq_sum / n_cols + eps)
    tl.store(rstd_ptr + row, inv_rms)


@triton.jit
def _rmsnorm_pre_pass2_scale_kernel(
    x_ptr,
    rstd_ptr,
    y_ptr,
    w_ptr,
    stride_x,
    stride_y,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    """Pre-optimization pass 2: reload X and inv_rms from global memory to scale and store Y."""
    row = tl.program_id(0)
    x_row = x_ptr + row * stride_x
    y_row = y_ptr + row * stride_y
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols

    x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=1.0).to(tl.float32)
    inv_rms = tl.load(rstd_ptr + row)
    out = (x * inv_rms).to(y_ptr.dtype.element_ty) * w.to(y_ptr.dtype.element_ty)
    tl.store(y_row + cols, out, mask=mask)


@triton.jit
def _rmsnorm_pre_two_pass_kernel(
    x_ptr,
    y_ptr,
    w_ptr,
    stride_x,
    stride_y,
    n_cols,
    eps: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Wide-row chunked two-pass fallback when n_cols exceeds single-block limit."""
    row = tl.program_id(0)
    x_row = x_ptr + row * stride_x
    y_row = y_ptr + row * stride_y
    cols = tl.arange(0, BLOCK_SIZE)

    acc = tl.zeros((), dtype=tl.float32)
    for start in range(0, n_cols, BLOCK_SIZE):
        offs = start + cols
        mask = offs < n_cols
        x_chunk = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
        chunk_sq = tl.sum(x_chunk * x_chunk, axis=0)  # pyrefly: ignore
        acc += chunk_sq

    inv_rms = tl.rsqrt(acc / n_cols + eps)

    # Second global read pass over X
    for start in range(0, n_cols, BLOCK_SIZE):
        offs = start + cols
        mask = offs < n_cols
        x_chunk = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
        w_chunk = tl.load(w_ptr + offs, mask=mask, other=1.0).to(tl.float32)
        out = (x_chunk * inv_rms).to(y_ptr.dtype.element_ty) * w_chunk.to(y_ptr.dtype.element_ty)
        tl.store(y_row + offs, out, mask=mask)


@triton.jit
def _rmsnorm_post_single_pass_kernel(
    x_ptr,
    y_ptr,
    w_ptr,
    stride_x,
    stride_y,
    n_cols,
    eps: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Post-optimization kernel: single global read keeping row values live in registers."""
    row = tl.program_id(0)
    x_row = x_ptr + row * stride_x
    y_row = y_ptr + row * stride_y
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols

    x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=1.0).to(tl.float32)
    sq_sum = tl.sum(x * x, axis=0)  # pyrefly: ignore
    inv_rms = tl.rsqrt(sq_sum / n_cols + eps)
    # Match PyTorch rmsnorm_ref rounding: (x_fp32 * inv_rms).to(dtype) * weight
    normed = (x * inv_rms).to(y_ptr.dtype.element_ty)
    out = normed * w.to(y_ptr.dtype.element_ty)
    tl.store(y_row + cols, out, mask=mask)


_RMSNORM_PRE_PASS1_KERNEL: Any = _rmsnorm_pre_pass1_inv_rms_kernel
_RMSNORM_PRE_PASS2_KERNEL: Any = _rmsnorm_pre_pass2_scale_kernel
_RMSNORM_PRE_KERNEL: Any = _rmsnorm_pre_two_pass_kernel
_RMSNORM_POST_KERNEL: Any = _rmsnorm_post_single_pass_kernel


def rmsnorm_triton_pre(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Pre-optimization split two-pass Triton RMSNorm before single-pass register fusion."""
    if x.ndim != 2:
        raise ValueError(f"Expected 2D input tensor, got {tuple(x.shape)}")
    x_in = x if x.is_contiguous() else x.contiguous()
    n_rows, n_cols = x_in.shape
    y = torch.empty_like(x_in)
    if n_rows == 0 or n_cols == 0:
        return y
    block_size = triton.next_power_of_2(max(1, n_cols))
    if block_size <= 8192:
        num_warps = 4 if block_size <= 1024 else 8
        rstd = torch.empty((n_rows,), device=x_in.device, dtype=torch.float32)
        _RMSNORM_PRE_PASS1_KERNEL[(n_rows,)](
            x_in,
            rstd,
            x_in.stride(0),
            n_cols,
            eps=eps,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
        )
        _RMSNORM_PRE_PASS2_KERNEL[(n_rows,)](
            x_in,
            rstd,
            y,
            weight,
            x_in.stride(0),
            y.stride(0),
            n_cols,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
        )
        return y
    _RMSNORM_PRE_KERNEL[(n_rows,)](
        x_in,
        y,
        weight,
        x_in.stride(0),
        y.stride(0),
        n_cols,
        eps=eps,
        BLOCK_SIZE=1024,
        num_warps=8,
    )
    return y


def rmsnorm_triton(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Single-pass register-cached Triton RMSNorm kernel across arbitrary 2D views."""
    if x.ndim != 2:
        raise ValueError(f"Expected 2D input tensor, got {tuple(x.shape)}")
    x_in = x if x.is_contiguous() else x.contiguous()
    n_rows, n_cols = x_in.shape
    y = torch.empty_like(x_in)
    if n_rows == 0 or n_cols == 0:
        return y

    block_size = triton.next_power_of_2(max(1, n_cols))
    if block_size <= 8192:
        num_warps = 4 if block_size <= 1024 else 8
        _RMSNORM_POST_KERNEL[(n_rows,)](
            x_in,
            y,
            weight,
            x_in.stride(0),
            y.stride(0),
            n_cols,
            eps=eps,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
        )
        return y

    # Wide-row fallback
    _RMSNORM_PRE_KERNEL[(n_rows,)](
        x_in,
        y,
        weight,
        x_in.stride(0),
        y.stride(0),
        n_cols,
        eps=eps,
        BLOCK_SIZE=1024,
        num_warps=8,
    )
    return y
