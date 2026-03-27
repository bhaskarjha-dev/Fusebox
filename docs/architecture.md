# Fusebox Architecture

Fusebox is a local GPU kernel evaluation and roofline system targeting `NVIDIA RTX 3500 Ada Generation Laptop GPU` (`12 GB`, `SM 8.9`).

## System Flow

```mermaid
flowchart LR
  LM["ScratchLM Fixture (nanochat 12L / Qwen3-0.6B)"] --> PROF["PyTorch Profiler (make hot-spot)"]
  PROF --> ADR["ADR 0001: Locked Hotspot + Calibration Softmax"]
  ADR --> CHECK["Dual-Oracle Gate (fp64 <= 2x error + same dtype)"]
  IMPLS["Eager / torch.compile / Triton / Helion / CUDA C++ Cal / Agent Arm"] --> CHECK
  CHECK --> BENCH["L2-Flushed Interleaved Runner (100 reps x 3 sessions p20/p50/p80)"]
  BENCH --> ROOF["Local ncu Delta & Log-Log Roofline Plots"]
  BENCH --> E2E["End-to-End ScratchLM tok/s + Amdahl Check"]
  ROOF --> EV["evidence.json & README.md (make evidence)"]
  E2E --> EV
```

## Module Map

- `src/fusebox/models/`: Standalone `ScratchLM` architecture fixture (`nanochat 12L` and `Qwen3-0.6B` profiles) with `SCRATCHLM_REPO` hook.
- `src/fusebox/profile/`: PyTorch CUDA Profiler trace analyzer ranking operators by self-CUDA time.
- `src/fusebox/kernels/`:
  - `stage1_microbenchmarks.py`: Standalone `matmul`, `softmax`, and `layernorm` Triton kernels.
  - `calibration_triton.py` and `calibration_cuda.cu`: Row softmax calibration pair (`Triton` + local `CUDA C++` via `load_inline`).
  - `hotspot_*.py`: Four-way hot-spot implementations (`eager`, `torch.compile`, `Triton`, autotuned `Helion`) plus `agent_arm/` variants.
- `src/fusebox/check/`: Dual-oracle (`fp64` + same-dtype PyTorch) validator, deterministic `>=30`-shape grids, and planted-bug gates.
- `src/fusebox/bench/`: L2-flushed interleaved benchmark harness (`100` reps x `3` sessions), quantile bands (`p20`/`p50`/`p80`), CV instability guards, and `10,000`-resample bootstrap CIs.
- `src/fusebox/roofline/`: Empirical `RTX 3500 Ada` bandwidth/FLOP calibration, `ncu` CSV counter parser, analytical byte/FLOP cross-checks, and `< 200 KB` matplotlib log-log plots.
- `src/fusebox/e2e/`: End-to-end `ScratchLM` prefill and decode `tok/s` comparison reconciled against Amdahl's Law.
- `src/fusebox/evidence/`: Schema-validated `evidence.json` compiler and `README.md` table renderer.
