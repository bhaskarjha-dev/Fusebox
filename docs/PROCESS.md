# Engineering Process

Fusebox follows specification-first, ADR-documented, and correctness-gated GPU kernel engineering.

## Methodology

1. **Profile First (`docs/adr/0001-hotspot-selection.md`):**
   - Run PyTorch Profiler on the `ScratchLM` architecture fixture (`nanochat 12L` / `Qwen3-0.6B` shapes) on the target `NVIDIA RTX 3500 Ada 12 GB` GPU before optimizing any kernel.
   - Keep row-wise `softmax` as the calibration kernel (implemented in both Triton and minimal local CUDA C++ for hardware parity) while focusing 4-way kernel engineering on the highest-leverage profiled non-cuBLAS operator.

2. **Dual-Oracle Correctness Gates Benchmarking:**
   - Every implementation (`eager`, `torch.compile`, Triton, Helion, local CUDA C++ calibration, and the coding-agent arm) must pass all shapes across `fp32` (with `allow_tf32=False` and `input_precision="ieee"`), `fp16`, and `bf16` against both same-dtype PyTorch and an `fp64` reference oracle (`<= 2x` PyTorch rounding error).
   - Three planted-bug regression tests in `tests/unit/test_dual_oracle_and_planted_bugs.py` verify that missing max-subtraction, `bf16` sum accumulation, and off-by-one odd-tail masks fail CI deterministically.

3. **Controlled Coding-Agent Arm:**
   - The controlled coding-agent arm (`src/fusebox/kernels/agent_arm/`) feeds a frozen specification (`prompts/agent_kernel_spec.md`) to a local model (`ollama`), evaluates raw output (`agent_v0`) on the exact dual-oracle and benchmark harness, and compares it against a roofline-diagnosed revision (`agent_post_analysis`).

4. **Measurement and Hygiene Verification:**
   - Benchmarks run `100` repetitions across `3` interleaved sessions with explicit `>= 2x L2` cache eviction, `p20`/`p50`/`p80` quantiles, `CV <= 5%` stability checks, and `10,000`-resample bootstrap 95% CIs paired strictly against `torch.compile` and vendor library calls.
   - `scripts/check_hygiene.py` enforces exclusion rules, `<= 200 KB` per-file size caps, `< 2 MB` repository caps, and clean binary exclusions (no `.ncu-rep`, `.cubin`, `.ptx`, `.so`, or weights in git).
