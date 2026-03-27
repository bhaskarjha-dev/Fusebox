# Engineering Process

Fusebox follows specification-first, ADR-documented, and correctness-gated GPU kernel engineering.

## Methodology

1. **Profile First:** Run PyTorch Profiler on the `ScratchLM` architecture fixture before optimizing any kernel.
2. **Dual-Oracle Correctness Gates Benchmarking:** Validate `fp32` (`allow_tf32=False`), `fp16`, and `bf16` across same-dtype and `fp64` references.
