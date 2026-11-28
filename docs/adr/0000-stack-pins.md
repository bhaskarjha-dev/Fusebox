# ADR 0000: Stack Pins and Local Execution Architecture

- **Status:** Accepted
- **Date:** 2026-11-28

## Context

Fusebox benchmarks PyTorch, `torch.compile`, Triton, Helion, and a minimal local CUDA C++ calibration kernel on a single `NVIDIA RTX 3500 Ada Generation Laptop GPU` (`12 GB`, `SM 8.9`), while keeping CI fast and GPU-free via `TRITON_INTERPRET=1`.

## Decision

1. **Runtime & Python:** Pin Python `3.14` (`>=3.14,<3.15`) managed with `uv`, formatted and linted with `ruff` (`0.17.x`), type-checked with `pyrefly`, and tested with `pytest` + `hypothesis`.
2. **Deep Learning & Kernel Stack:** Pin `torch==2.15.0` (bundling `triton~=3.9.0` on Linux x86_64) and `helion==1.6.0` at kickoff in `pyproject.toml` and `uv.lock`.
3. **Local CUDA & Profiler Toolchain:** Execute GPU benchmarks, `load_inline` CUDA C++ compilation (`nvcc 13.0`), and hardware counter capture (`ncu 2025.3.1`) inside local WSL2 `Ubuntu-24.04` against `RTX 3500 Ada 12 GB`. Keep `.ncu-rep`, `.cubin`, `.ptx`, and shared binaries out of git.
4. **Precision Discipline:** Explicitly set `torch.backends.cuda.matmul.allow_tf32 = False` during `fp32` IEEE verification and use `input_precision="ieee"` inside Triton `tl.dot` for `fp32` so TF32 never silently masks `fp32` numerical accuracy.

## Consequences

- `uv.lock` resolves deterministically across Windows and Linux x86_64 (`tool.uv.environments`), while Linux CI executes `TRITON_INTERPRET=1` and WSL2 executes native CUDA 13 + `ncu`.
- Revisit trigger: if `helion==1.6.0` exhibits an incompatible Python 3.14 AST edge case during GPU autotuning, log an addendum ADR and switch `.python-version` to `3.13`.
