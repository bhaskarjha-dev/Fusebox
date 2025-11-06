# Fusebox

Profile-guided GPU kernel analysis comparing eager PyTorch, `torch.compile`, Triton, and Helion on `NVIDIA RTX 3500 Ada 12 GB` (SM 8.9).

## Engineering Rules

- Package layout uses `src/fusebox/` with `uv_build`, `ruff`, `pyrefly`, `pytest`, and `hypothesis`.
- Correctness across `fp32`, `fp16`, and `bf16` gates all latency runs.
- Keep `.venv/`, `.ncu-rep`, `.cubin`, `.ptx`, `.so`, `.pyd`, and weights out of git.
