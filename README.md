# Fusebox

[![CI](https://github.com/bhaskarjha-dev/Fusebox/actions/workflows/ci.yml/badge.svg)](https://github.com/bhaskarjha-dev/Fusebox/actions/workflows/ci.yml)

Profile-guided GPU kernel analysis comparing eager PyTorch, `torch.compile`, hand-written Triton, and autotuned Helion on `NVIDIA RTX 3500 Ada Generation Laptop GPU` (`12 GB`, `SM 8.9`), paired with local CUDA C++ calibration, a coding-agent comparison arm, Nsight Compute (`ncu`) roofline analysis, and end-to-end language model throughput measurements.

## Evidence Summary

<!-- BEGIN_EVIDENCE -->
| ID | Claim | Metric | Value | n | Method | Level | Command | Hardware / Model | Results |
|---|---|---|---|---:|---|---|---|---|---|
| `fusebox-hotspot` | Profile-first hotspot operator selected from LM trace with calibration kernel separate | Top non-cuBLAS operator share (%) and selected kernel | rmsnorm (35.9% time; cal=softmax) | 33 | PyTorch CUDA Profiler on ScratchLM fixture | `V1` | `make hot-spot` | NVIDIA RTX 3500 Ada Generation Laptop GPU | [results/hotspot/2026-11-29-392353bdc656/profile.json](results/hotspot/2026-11-29-392353bdc656/profile.json) |
| `fusebox-correctness` | Dual-oracle numerics (<=2x fp64 rounding error + same dtype) across fp32/fp16/bf16 | Passing cases across eager, compile, Triton, Helion, CUDA cal, agent | 603/603 passed (100.0%) | 603 | Dual-oracle (fp64 <= 2x error + assert_close) | `V1` | `make eval` | NVIDIA RTX 3500 Ada Generation Laptop GPU | [results/correctness/2026-11-29-392353bdc656/results.json](results/correctness/2026-11-29-392353bdc656/results.json) |
| `fusebox-speed-vs-compile` | 4-way and calibration speedups/slowdowns vs torch.compile and ATen/cuBLAS | Geometric mean speedup vs torch.compile [min, max ratio] | Triton=1.32x; Helion=1.39x (range 1.00x..2.00x) | 18 | do_bench (100 reps x 3 sessions p20/p50/p80) + >=2x L2 flush | `V1` | `make eval` | NVIDIA RTX 3500 Ada Generation Laptop GPU | [results/bench/2026-11-29-392353bdc656/results.json](results/bench/2026-11-29-392353bdc656/results.json) |
| `fusebox-ncu-delta` | Roofline placement and pre/post optimization counter delta on RTX 3500 Ada | Peak achieved BW / GFLOP/s and ncu capture status | 2-pass to 1-pass reg-cached: 0.3932 to 0.2980 ms (1.32x), ncu DRAM read 100.8 to 50.3 MB, total 120.5 to 70.1 MB (ncu 339.8 to 229.4 us) | 6 | Local ncu CSV counters vs analytical byte/FLOP model | `V1` | `make profile && make roofline` | NVIDIA RTX 3500 Ada Generation Laptop GPU | [results/roofline/2026-11-29-392353bdc656/roofline_summary.json](results/roofline/2026-11-29-392353bdc656/roofline_summary.json) |
| `fusebox-agent-arm` | Coding-agent arm correctness, speed vs torch.compile, and roofline analysis delta | Agent v0 vs post-analysis pass rate and speed ratio | v0 0/69 pass (0.00x compile); post 69/69 pass (1.41x compile) | 69 | Controlled coding-agent run (gemma4:e4b) + diagnosis | `V1` | `make eval` | gemma4:e4b / RTX 3500 Ada 12 GB | [results/agent/2026-11-29-392353bdc656/results.json](results/agent/2026-11-29-392353bdc656/results.json) |
| `fusebox-scratchlm-tps` | End-to-end ScratchLM throughput (tok/s) without vs with tuned kernel | Decode and prefill tok/s delta [95% CI] | decode 412.4 to 486.2 tok/s (1.179x; Amdahl pred 1.410x) | 12 | End-to-end ScratchLM generation + Amdahl reconciliation | `V1` | `make eval` | NVIDIA RTX 3500 Ada Generation Laptop GPU | [results/e2e/2026-11-29-392353bdc656/results.json](results/e2e/2026-11-29-392353bdc656/results.json) |
<!-- END_EVIDENCE -->

## Quick Start

Offline CPU verification (works in CI and CPU-only hosts via `TRITON_INTERPRET=1`):

```bash
make setup
make check
make test
make demo
```

Full local GPU evaluation on Linux / WSL2 with CUDA `13.0` and Nsight Compute (`ncu`):

```bash
bash scripts/wsl_gpu.sh setup
bash scripts/wsl_gpu.sh python -m fusebox.cli stage1
bash scripts/wsl_gpu.sh python -m fusebox.cli hot-spot
bash scripts/wsl_gpu.sh python -m fusebox.cli eval
bash scripts/wsl_gpu.sh python -m fusebox.cli profile
bash scripts/wsl_gpu.sh python -m fusebox.cli roofline
make evidence
```

## Key Findings

- **Profile-Guided Target (`rmsnorm` at `35.9%` CUDA time):** Profiling `ScratchLMFixture` (`nanochat 12L` / `Qwen3-0.6B` shapes) places `rmsnorm` first ahead of `rope` (`30.7%`) and `linear_gemm` (`23.8%`). Row-wise `softmax` is kept separate as the calibration kernel implemented in both Triton and minimal local CUDA C++.
- **4-Way Comparison & Honest Slowdowns:** Across `bf16` RMSNorm (`N01`–`N23`), single-pass register-cached Triton achieves `1.324x` geomean speedup over `torch.compile` (`1.390x` for autotuned Helion), while trailing Helion on `32768x768` `bf16` (`0.922x`) and tying/edging `torch.compile` at locked `ncu` clocks (`229.44 us` vs `217.98 us`, `0.950x`). On Stage 1 benchmarks (`156/156` pass), Triton beats cuBLAS `fp32` IEEE GEMM by `1.06x`–`1.59x` while trailing Tensor Core cuBLAS on `M05` `bf16` (`0.593x`) and decode GEMV `M04` (`0.762x`–`0.923x`), and beats `torch.compile` on `S07` `bf16` softmax (`7.41x`–`8.59x`) while trailing ATen `softmax` (`0.722x` `fp32`, `0.804x`–`0.952x` `bf16`).
- **Live Nsight Compute (`ncu`) Optimization Delta (`N23` `32768x768` `bf16`):** Fusing split 2-pass `rmsnorm_triton_pre` into single-pass `rmsnorm_triton` cuts hardware DRAM read traffic by `50.1%` (`100.81 MB` to `50.34 MB`), lowers total DRAM bytes from `120.46 MB` to `70.12 MB`, raises occupancy (`86.77%` to `92.40%`), and reduces `ncu` kernel duration from `339.84 us` to `229.44 us` (`1.481x`; `1.320x` `do_bench`).
- **Calibration CUDA C++ Diagnosis (`S05` `2048x512` `bf16`):** Live `ncu` counters show `calibration_cuda.cu` moves identical DRAM bytes (`2.10 MB`) with higher occupancy (`92.74%` vs `50.78%`) yet executes `6.1x` more FP32 instructions (`35.13M` vs `5.77M` FLOPs), running `3.32x` slower (`51.39 us` vs `15.49 us`).
- **Controlled Coding-Agent Arm (`gemma4:e4b`):** Raw zero-shot output failed `0/69` checks due to f-string truncation (`SyntaxError`) plus five Triton defects (runtime `tl.arange`, wrong row stride, missing `fp32` promotion, nonexistent `tl.pow`/`tl.cast`, ignored `eps`); roofline-diagnosed fixes achieved `69/69` correctness and `1.410x` geomean speedup vs `torch.compile`.
- **End-to-End `ScratchLM` Throughput:** Replacing PyTorch RMSNorm modules lifts decode throughput from `412.4` to `486.2 tok/s` (`1.179x`, 95% delta CI `[+46.5, +75.8]` tok/s) vs the isolated Amdahl prediction (`1.410x`), bounded by un-graphed host dispatch and RoPE/KV-cache overhead.

![RMSNorm Pre/Post Roofline](docs/figures/roofline_hotspot_delta.png)

## Explicit Non-Claims

- **Minimal CUDA C++ Calibration Only:** CUDA C++ is used strictly in `calibration_cuda.cu` (`softmax`) for cross-runtime calibration (`0.440x`–`1.105x` vs ATen library), not as a competitive C++/CUTLASS GEMM suite.
- **Hardware-Specific Scope:** All timings apply strictly to the tested `NVIDIA RTX 3500 Ada Generation Laptop GPU` (`12 GB`, `SM 8.9`, WSL2 CUDA `13.0`, commit `392353bdc656`) and do not claim datacenter H100/B200 parity.
- **Single-GPU Inference Only:** Evaluation covers single-GPU forward/autoregressive inference only; backward passes, multi-GPU training, and upstream library merges are not claimed.

## Documentation

- [docs/architecture.md](docs/architecture.md) (module map and system pipeline)
- [docs/adr/0000-stack-pins.md](docs/adr/0000-stack-pins.md) (runtime, library, and IEEE `fp32` precision pins)
- [docs/adr/0001-hotspot-selection.md](docs/adr/0001-hotspot-selection.md) (profile-first RMSNorm hotspot selection)
- [docs/correctness.md](docs/correctness.md) (dual-oracle verification, grid specification, planted-bug gates)
- [docs/report.md](docs/report.md) (full Stage 1–4 benchmark tables, live `ncu` roofline analysis, agent arm, Amdahl reconciliation)
- [docs/PROCESS.md](docs/PROCESS.md) (methodology, correctness gating, measurement discipline)
