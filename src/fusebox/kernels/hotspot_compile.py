"""torch.compile (Inductor) baseline for the profiled RMSNorm hotspot."""

from __future__ import annotations

from collections.abc import Callable

import torch

from fusebox.kernels.hotspot_eager import rmsnorm_eager


def _build_compiled_rmsnorm() -> Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor]:
    try:
        torch._dynamo.config.cache_size_limit = max(128, torch._dynamo.config.cache_size_limit)
        return torch.compile(rmsnorm_eager, fullgraph=True)
    except Exception:
        return rmsnorm_eager


_COMPILED_RMSNORM = _build_compiled_rmsnorm()


def rmsnorm_compile(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Inductor-compiled RMSNorm baseline."""
    return _COMPILED_RMSNORM(x, weight, eps)
