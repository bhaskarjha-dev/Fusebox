"""Autotuned Helion 1.6.0 implementation of the profiled RMSNorm hotspot."""

from __future__ import annotations

import helion
import helion.language as hl
import torch

# Candidate configs discovered by Helion 1.6.0 LFBOTreeSearch on RTX 3500 Ada 12 GB (SM 8.9)
_ADA_AUTOTUNE_CONFIGS = [
    helion.Config(
        atomic_indexing=[],
        block_sizes=[1],
        indexing=["pointer", "pointer", "pointer", "pointer", "pointer", "pointer", "pointer"],
        load_eviction_policies=["", "", "", "", ""],
        num_stages=1,
        num_warps=4,
        pid_type="flat",
        range_flattens=[None],
        range_multi_buffers=[None],
        range_num_stages=[0],
        range_unroll_factors=[0],
        range_warp_specializes=[],
        reduction_loops=[None],
    ),
    helion.Config(
        atomic_indexing=[],
        block_sizes=[2],
        indexing=["pointer", "pointer", "pointer", "pointer", "pointer", "pointer", "pointer"],
        load_eviction_policies=["", "", "", "", ""],
        num_stages=1,
        num_warps=1,
        pid_type="flat",
        range_flattens=[None],
        range_multi_buffers=[None],
        range_num_stages=[0],
        range_unroll_factors=[0],
        range_warp_specializes=[],
        reduction_loops=[None],
    ),
    helion.Config(
        atomic_indexing=[],
        block_sizes=[4],
        indexing=["pointer", "pointer", "pointer", "pointer", "pointer", "pointer", "pointer"],
        load_eviction_policies=["", "last", "", "", ""],
        num_stages=1,
        num_warps=8,
        pid_type="flat",
        range_flattens=[None],
        range_multi_buffers=[None],
        range_num_stages=[0],
        range_unroll_factors=[0],
        range_warp_specializes=[],
        reduction_loops=[None],
    ),
]


@helion.kernel(
    config=_ADA_AUTOTUNE_CONFIGS[0],
    static_shapes=False,
    ignore_warnings=[helion.exc.FastMathUnused],
)
def _helion_rmsnorm_kernel(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    m, _n = x.size()
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        x_tile = x[tile_m, :].to(torch.float32)
        sq = x_tile * x_tile
        mean_sq = torch.mean(sq, dim=-1, keepdim=True)
        inv_rms = torch.rsqrt(mean_sq + eps)
        normed = (x_tile * inv_rms).to(x.dtype)
        out[tile_m, :] = normed * weight[:]
    return out


def rmsnorm_helion(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Invoke autotuned Helion RMSNorm across arbitrary 2D tensor shapes."""
    if x.ndim != 2:
        raise ValueError(f"Expected 2D tensor, got {tuple(x.shape)}")
    x_in = x if x.is_contiguous() else x.contiguous()
    if x_in.shape[0] == 0 or x_in.shape[1] == 0:
        return torch.empty_like(x_in)
    return _helion_rmsnorm_kernel(x_in, weight, eps)
