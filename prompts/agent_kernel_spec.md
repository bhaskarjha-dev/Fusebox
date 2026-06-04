# Kernel Implementation Specification (Controlled Coding-Agent Arm)

Implement a high-performance GPU kernel in Triton (`helion` or `triton.jit`) for the profiled hotspot operator (`rmsnorm` over `[rows, cols]` 2D tensors, or the active operator locked in `docs/adr/0001-hotspot-selection.md`).

## Requirements

1. Function signature:
   `def kernel_entry(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor`
2. Supported dtypes: `torch.float32`, `torch.float16`, `torch.bfloat16` on CUDA tensors.
3. Numerics:
   - Accumulate mean-square reduction in `torch.float32` / `tl.float32` before casting output back to `x.dtype`.
   - Must match `torch.float64` reference within `<= 2x` same-dtype PyTorch rounding error across all shapes, including `1x1`, odd non-power-of-two column counts (`cols = 769, 1025`), large magnitudes (`1e3 * randn`), zero rows, and non-contiguous input views.
4. Target GPU:
   - `NVIDIA RTX 3500 Ada Generation Laptop GPU` (`12 GB`, `SM 8.9`, `32 MB` L2 cache).
   - Minimize DRAM round trips by keeping normalized rows in registers/SRAM and masking tail lanes cleanly without out-of-bounds reads or stores.
5. Return only self-contained Python code using `torch`, `triton`, and `triton.language`.
