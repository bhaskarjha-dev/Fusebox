"""Local CUDA C++ calibration softmax loader using torch.utils.cpp_extension.load_inline."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from torch.utils.cpp_extension import load_inline


@lru_cache(maxsize=1)
def _load_cuda_softmax_ext() -> Any:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required to compile calibration_cuda.cu")
    cu_path = Path(__file__).with_name("calibration_cuda.cu")
    cuda_source = cu_path.read_text(encoding="utf-8")
    cpp_source = "torch::Tensor softmax_cuda_forward(torch::Tensor x);"
    return load_inline(
        name="fusebox_calibration_cuda_softmax",
        cpp_sources=cpp_source,
        cuda_sources=cuda_source,
        functions=["softmax_cuda_forward"],
        extra_cuda_cflags=["-O3"],
        verbose=False,
    )


def softmax_cuda_cal(x: torch.Tensor) -> torch.Tensor:
    """Invoke the local CUDA C++ calibration softmax kernel."""
    ext = _load_cuda_softmax_ext()
    return ext.softmax_cuda_forward(x)
