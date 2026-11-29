# ADR 0001: Profile-First Hotspot Kernel Selection (RMSNorm)

- **Status:** Accepted (Locked after Stage 1 `make hot-spot` profile)
- **Date:** 2026-11-29
- **Commit:** `392353bdc656`
- **Hardware:** `NVIDIA RTX 3500 Ada Generation Laptop GPU` (`12 GB`, `SM 8.9`, `48.0 MB` L2, `294.38 GB/s` empirical DRAM BW)

## Measured Profile Evidence

Running `make hot-spot` on the standalone `ScratchLM` (`nanochat 12L`, `d_model=768`, `n_layers=12`, `mlp_dim=2048`, `vocab=32768`, `bf16`) across `batch_size=4`, `prefill_len=512`, and `32` autoregressive decode steps produced the following non-duplicated `DeviceType.CUDA` operator attribution ([profile.json](../../results/hotspot/2026-11-29-392353bdc656/profile.json)):

| Operator | CUDA Self Time (ms) | CUDA Share (%) | CPU Wall Time (ms) | Calls |
|---|---:|---:|---:|---:|
| `rmsnorm` | 109.9802 | 35.93% | 139.0710 | 825 |
| `rope` | 94.0375 | 30.72% | 120.9695 | 396 |
| `linear_gemm` (`cuBLAS`/`CUTLASS`) | 72.9101 | 23.82% | 130.1171 | 1617 |
| `kv_cache_update` | 10.9637 | 3.58% | 16.1684 | 396 |
| `attention_sdpa` | 9.6480 | 3.15% | 34.3446 | 396 |
| `mlp_swiglu` | 7.2778 | 2.38% | 17.1728 | 396 |
| `residual_add` | 1.1416 | 0.37% | 19.1870 | 792 |
| `embedding` | 0.1276 | 0.04% | 2.9323 | 33 |

## Decision

1. **Selected Hotspot Kernel:** **`rmsnorm`** (`35.93%` of total CUDA device time across `825` calls per `1 + 32` step sequence). Eager PyTorch `rmsnorm` launches 7 separate elementwise/reduction/cast kernels per norm (`25` calls per forward step across 12 blocks plus final norm), making it launch-latency-bound during decode and memory-bandwidth-bound on long prefills.
2. **Calibration Kernel Kept Separate:** Row-wise **`softmax`** remains the calibration kernel implemented in both `Triton` ([calibration_triton.py](../../src/fusebox/kernels/calibration_triton.py)) and minimal local `CUDA C++` ([calibration_cuda.cu](../../src/fusebox/kernels/calibration_cuda.cu)).
3. **Locked Shape Grid:** `N01`–`N23` in [grid.toml](../../config/grid.toml) capture real `ScratchLM` decode (`1x768`..`16x768`), prefill (`32x768`..`4096x768`, `Qwen3-0.6B` `d=1024`), odd unaligned tails (`769`, `1025`), zero rows, extreme values, strided views, and an L2-exceeding prefill workload (`32768x768`, `48 MiB` input).
