"""Stage 1 standalone Triton microbenchmarks: matmul, softmax, and LayerNorm/RMSNorm."""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl

from fusebox.kernels.calibration_triton import softmax_triton


@triton.jit
def _matmul_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_am = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    offs_bn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_rem = K - k * BLOCK_K
        a = tl.load(a_ptrs, mask=offs_k[None, :] < k_rem, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < k_rem, other=0.0)
        acc = tl.dot(a, b, acc=acc, input_precision=INPUT_PRECISION)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=c_mask)


_MATMUL_KERNEL: Any = _matmul_kernel


def matmul_triton(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compute C = A @ B using a tiled L2-swizzled Triton kernel with IEEE fp32 support."""
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError(f"Incompatible matmul shapes: {tuple(a.shape)} and {tuple(b.shape)}")
    a_in = a if a.is_contiguous() else a.contiguous()
    b_in = b if b.is_contiguous() else b.contiguous()
    m, k = a_in.shape
    _, n = b_in.shape
    c = torch.empty((m, n), device=a_in.device, dtype=a_in.dtype)

    block_m = 64 if m >= 64 else 16
    block_n = 64 if n >= 64 else 16
    block_k = 32
    input_precision = "ieee" if a_in.dtype == torch.float32 else "tf32"
    grid = (triton.cdiv(m, block_m) * triton.cdiv(n, block_n),)
    _MATMUL_KERNEL[grid](
        a_in,
        b_in,
        c,
        m,
        n,
        k,
        a_in.stride(0),
        a_in.stride(1),
        b_in.stride(0),
        b_in.stride(1),
        c.stride(0),
        c.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        GROUP_M=8,
        INPUT_PRECISION=input_precision,
        num_warps=4,
    )
    return c


@triton.jit
def _layernorm_kernel(
    x_ptr,
    y_ptr,
    w_ptr,
    b_ptr,
    stride,
    n_cols,
    eps: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    x_row = x_ptr + row * stride
    y_row = y_ptr + row * stride
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols

    x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / n_cols  # pyrefly: ignore
    centered = tl.where(mask, x - mean, 0.0)
    var = tl.sum(centered * centered, axis=0) / n_cols  # pyrefly: ignore
    rstd = tl.rsqrt(var + eps)

    w = tl.load(w_ptr + cols, mask=mask, other=1.0).to(tl.float32)
    out = centered * rstd * w
    if HAS_BIAS:
        b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        out = out + b
    tl.store(y_row + cols, out.to(y_ptr.dtype.element_ty), mask=mask)


_LAYERNORM_KERNEL: Any = _layernorm_kernel


def layernorm_triton(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute fused row-wise LayerNorm in Triton with fp32 accumulation."""
    if x.ndim != 2:
        raise ValueError(f"Expected 2D tensor, got {tuple(x.shape)}")
    x_in = x if x.is_contiguous() else x.contiguous()
    n_rows, n_cols = x_in.shape
    y = torch.empty_like(x_in)
    if n_rows == 0 or n_cols == 0:
        return y
    block_size = triton.next_power_of_2(max(1, n_cols))
    if block_size > 8192:
        raise ValueError(f"layernorm_triton supports cols <= 8192, got {n_cols}")
    num_warps = 4 if block_size <= 1024 else 8
    has_bias = bias is not None
    b_ptr = bias if bias is not None else weight
    _LAYERNORM_KERNEL[(n_rows,)](
        x_in,
        y,
        weight,
        b_ptr,
        x_in.stride(0),
        n_cols,
        eps=eps,
        HAS_BIAS=has_bias,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )
    return y


__all__ = ["layernorm_triton", "matmul_triton", "softmax_triton"]
