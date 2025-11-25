"""Calibration tutorial kernel: numerically stable Triton row softmax."""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(
    output_ptr,
    input_ptr,
    input_row_stride,
    output_row_stride,
    n_rows,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    row_start = tl.program_id(0)
    row_step = tl.num_programs(0)
    for row_idx in tl.range(row_start, n_rows, row_step):
        row_in_ptr = input_ptr + row_idx * input_row_stride
        row_out_ptr = output_ptr + row_idx * output_row_stride
        col_offsets = tl.arange(0, BLOCK_SIZE)
        mask = col_offsets < n_cols

        # Single-tile path when row fits inside BLOCK_SIZE
        if n_cols <= BLOCK_SIZE:
            row = tl.load(row_in_ptr + col_offsets, mask=mask, other=float("-inf")).to(tl.float32)
            row_max = tl.max(row, axis=0)
            numerator = tl.exp(row - row_max)
            denominator = tl.sum(numerator, axis=0)
            out = numerator / denominator
            tl.store(row_out_ptr + col_offsets, out.to(output_ptr.dtype.element_ty), mask=mask)
        else:
            # Multi-tile online-safe 2-pass path for arbitrarily wide rows (e.g. vocab=32768)
            row_max = tl.full([], float("-inf"), dtype=tl.float32)
            for start in range(0, n_cols, BLOCK_SIZE):
                cols = start + col_offsets
                m = cols < n_cols
                vals = tl.load(row_in_ptr + cols, mask=m, other=float("-inf")).to(tl.float32)
                row_max = tl.maximum(row_max, tl.max(vals, axis=0))

            denom = tl.full([], 0.0, dtype=tl.float32)
            for start in range(0, n_cols, BLOCK_SIZE):
                cols = start + col_offsets
                m = cols < n_cols
                vals = tl.load(row_in_ptr + cols, mask=m, other=float("-inf")).to(tl.float32)
                denom += tl.sum(tl.where(m, tl.exp(vals - row_max), 0.0), axis=0)

            for start in range(0, n_cols, BLOCK_SIZE):
                cols = start + col_offsets
                m = cols < n_cols
                vals = tl.load(row_in_ptr + cols, mask=m, other=float("-inf")).to(tl.float32)
                out = tl.exp(vals - row_max) / denom
                tl.store(row_out_ptr + cols, out.to(output_ptr.dtype.element_ty), mask=m)


_SOFTMAX_KERNEL: Any = _softmax_kernel


def softmax_triton(x: torch.Tensor) -> torch.Tensor:
    """Compute numerically stable row-wise softmax in Triton across 2D tensors."""
    if x.ndim != 2:
        raise ValueError(f"Expected 2D input tensor, got shape {tuple(x.shape)}")
    n_rows, n_cols = x.shape
    x_in = x if x.is_contiguous() else x.contiguous()
    y = torch.empty_like(x_in)
    if n_rows == 0 or n_cols == 0:
        return y

    block_size = min(4096, triton.next_power_of_2(max(1, n_cols)))
    num_warps = 4 if block_size <= 512 else (8 if block_size <= 2048 else 16)
    grid = (min(n_rows, 256),)
    _SOFTMAX_KERNEL[grid](
        y,
        x_in,
        x_in.stride(0),
        y.stride(0),
        n_rows,
        n_cols,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )
    return y
