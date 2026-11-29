# Fusebox Benchmark and Roofline Report

## 1. Executive Summary (Commit `392353bdc656`)

- **Target Hardware:** `NVIDIA RTX 3500 Ada Generation Laptop GPU` (`12 GB`, `SM 8.9`, `40` SMs, `48.0 MB` L2 cache), 100% local execution via WSL2 CUDA `13.0` (`nvcc 13.0.88`, `ncu 2025.3.1`, zero cloud VMs, `0.0 INR` cash spent).
- **Empirical Hardware Ceilings ([ceilings.toml](../config/ceilings.toml)):** `294.38 GB/s` DRAM bandwidth (`384.0 GB/s` datasheet), `14.77 TFLOPS` IEEE `fp32` (`allow_tf32=False`), `35.16 TFLOPS` TF32, `86.01 TFLOPS` `fp16`, and `70.20 TFLOPS` `bf16` (`238.5 FLOP/B` BF16 ridge point).
- **Profile-Guided Target Selection ([ADR 0001](adr/0001-hotspot-selection.md)):** Profiling `ScratchLMFixture` (`nanochat 12L`, `bf16`, `batch=4`, `prefill=512`, `32` decode steps) identified **`rmsnorm`** as the top non-cuBLAS operator at **`35.93%` of CUDA device time** (`109.9802 ms` across `825` calls).
- **4-Way Kernel Comparison (`bf16` RMSNorm):** Single-pass register-cached Triton (`rmsnorm_triton`) achieved **`1.324x`** geometric mean speedup vs `torch.compile` (`95%` bootstrap CI `[1.200x, 1.600x]`, range `1.000x` to `1.714x`), and autotuned Helion (`rmsnorm_helion`) achieved **`1.390x`** (`[1.247x, 1.546x]`, up to `2.000x` on `N10`).
- **Live Nsight Compute (`ncu`) Optimization Delta (`32768x768` `bf16`, exceeding `48 MB` L2):** Eliminating the split two-pass DRAM reload (`rmsnorm_triton_pre` to `rmsnorm_triton`) cut **hardware `ncu` DRAM read traffic by `50.1%` (`100.81 MB` to `50.34 MB`)**, lowered total DRAM traffic from `120.46 MB` to `70.12 MB`, increased achieved occupancy (`86.77%` to `92.40%`), and reduced locked-clock `ncu` kernel duration from **`339.84 us` to `229.44 us` (`1.481x`)**, matching `1.320x` (`0.3932` to `0.2980 ms`) in `do_bench`.
- **Controlled Coding-Agent Arm (`gemma4:e4b`):** Raw zero-shot output failed `0/69` checks (`SyntaxError` line 162 truncation plus five Triton semantic/precision defects); roofline-guided post-analysis fixed all defects (`69/69` pass, `1.410x` geomean vs `torch.compile`).
- **End-to-End `ScratchLM` Throughput:** Decode throughput improved from `412.36` (`[377.42, 440.93]`) to `486.19 tok/s` (`[412.25, 505.56]`, **`1.179x`**, delta `+73.84 tok/s`, 95% CI `[+46.47, +75.84]`), vs Amdahl upper bound `1.410x`.

## 2. Stage 1 Microbenchmarks and Calibration Breakdown

![Stage 1 Empirical Roofline](figures/roofline_stage1_microbenchmarks.png)

Across `M01`–`M05` (`matmul`), `S01`–`S10` (`softmax`), and `L01`–`L06` (`layernorm`) in [microbenchmarks.json](../results/stage1/2026-11-29-392353bdc656/microbenchmarks.json) (`156/156` dual-oracle pass, all `4` `ncu_probes` status `"ok"`):

- **`matmul` Wins and Honest Slowdowns:**
  - In `fp32` (`allow_tf32=False`, `input_precision="ieee"`), tiled Triton outperformed cuBLAS and `torch.compile` on `M01` (`1.561x`), `M02` (`1.590x`, `14.17 TFLOPS`), `M03` (`1.056x`), and `M05` (`1.259x`), and beat `torch.compile` on `M01`/`M02` `bf16` (`1.200x`/`1.110x`).
  - **Honest Slowdowns:** On `M05` `bf16` (`384x3072x768`), Tensor Core cuBLAS/`torch.compile` decisively beat Triton (`0.593x` vs `compile`, `0.611x` vs `library`); Triton also trailed `torch.compile` on decode GEMV `M04` (`0.923x` `bf16`, `0.762x` `fp32`) and `M03` `bf16` (`0.991x`).
- **Calibration `softmax` `ncu` Root-Cause Diagnosis (`2048x512` `bf16`, `S05`):**
  - Hardware `ncu` captures reveal why the unoptimized CUDA C++ calibration kernel ([calibration_cuda.cu](../src/fusebox/kernels/calibration_cuda.cu)) trails Triton (`calibration_triton.py`): both move almost identical DRAM read traffic (`2,104,192 B` Triton vs `2,103,680 B` CUDA cal, identical ~`50.5%` L2 hit rate), yet `calibration_cuda.cu` executes **`6.1x` more FP32 instructions (`35.13M` vs `5.77M` FLOPs)** and runs **`3.32x` slower (`51.39 us` vs `15.49 us`)** despite higher occupancy (`92.74%` vs `50.78%`).
  - On `S07` (`256x32768`), Triton outperforms `torch.compile` (`7.41x` Stage 1, `8.59x` `eval` `bf16`, `3.09x` `fp32`) where Inductor falls back to slower multi-pass reduction, while honestly trailing hand-tuned ATen softmax (`0.804x`/`0.952x` `bf16`, `0.722x` `fp32`).

## 3. Four-Way RMSNorm Results (`N01`–`N23`)

Selected rows from [bench/results.json](../results/bench/2026-11-29-392353bdc656/results.json) (`100` reps x `3` interleaved sessions via `triton.testing.do_bench` with `256 MB` internal L2 eviction):

| Shape | Context | `dtype` | `eager` (ms) | `library` (ms) | `torch.compile` (ms) | `triton_pre` (ms) | `triton` (ms) | `helion` (ms) | Triton vs `compile` | Triton vs `library` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `N01` (`1x768`) | Decode `B=1` | `bf16` | 0.02147 | 0.00512 | 0.00512 | 0.00614 | 0.00410 | 0.00410 | `1.250x` (`cg=0.99 us`) | `1.250x` |
| `N02` (`4x768`) | Decode `B=4` | `bf16` | 0.02150 | 0.00512 | 0.00512 | 0.00614 | 0.00410 | 0.00410 | `1.250x` (`cg=1.20 us`) | `1.250x` |
| `N09` (`512x768`) | Prefill `T=512` | `bf16` | 0.03277 | 0.00614 | 0.00819 | 0.00819 | 0.00512 | 0.00512 | `1.600x` | `1.200x` |
| `N10` (`1024x768`) | Prefill `T=1024` | `bf16` | 0.04403 | 0.00819 | 0.01229 | 0.01024 | 0.00717 | 0.00614 | `1.714x` (Helion `2.000x`) | `1.143x` |
| `N12` (`4096x768`) | Prefill `B=2,T=2048` | `bf16` | 0.12800 | 0.02150 | 0.02970 | 0.02355 | 0.01741 | 0.01741 | `1.706x` | `1.235x` |
| `N17` (`127x1025`) | Odd Qwen tail | `bf16` | 0.02560 | 0.01331 | 0.00614 | 0.00819 | 0.00512 | 0.00512 | `1.200x` | `2.600x` |
| `N23` (`32768x768`) | Exceeds `48 MB` L2 | `bf16` | 2.36237 | 0.26214 | 0.30003 | 0.37274 | 0.26112 | 0.24064 | `1.149x` (vs Helion `0.922x`) | `1.004x` |
| `N23` (`32768x768`) | Exceeds `48 MB` L2 | `fp32` | 1.78586 | 0.56320 | 0.59490 | 0.80077 | 0.51507 | 0.51510 | `1.155x` | `1.093x` |

**Note on Tail Variance and Honest Slowdowns:** Under WSL2 `/dev/dxg` WDDM GPU paravirtualization, occasional host scheduler preemptions push raw sample `cv` (`std / mean`) above `0.05` on microsecond kernels (`0.068` to `0.216` across most Triton rows), triggering our automated `verdict = "unstable"` guard without masking distribution tails. Meanwhile on `N23` `bf16`, hand-written Triton (`0.2611 ms`) ties ATen `library` (`1.004x`) and trails autotuned Helion (`0.2406 ms`, `0.922x`), and on wide `S07` softmax Triton trails ATen (`0.952x` `bf16`, `0.722x` `fp32`).

## 4. Hardware `ncu` Roofline Analysis and Pre/Post Optimization Delta

![RMSNorm Pre/Post Optimization Roofline](figures/roofline_hotspot_delta.png)

Using `ncu --profile-from-start off` around isolated `cudaProfilerStart()` / `cudaProfilerStop()` launches on `N23` (`32768x768` `bf16`, `48 MiB` input + `48 MiB` output > `48 MB` Ada L2 cache) after warm-up and `128 MB` L2 eviction ([roofline_summary.json](../results/roofline/2026-11-29-392353bdc656/roofline_summary.json), [ncu_delta.csv](../results/roofline/2026-11-29-392353bdc656/ncu_delta.csv)):

| Variant | `do_bench` `p50` (ms) | Analytical Bytes | `ncu` DRAM Read (MB) | `ncu` DRAM Write (MB) | `ncu` Total DRAM (MB) | `ncu` L2 Hit (%) | `ncu` Occupancy (%) | `ncu` Duration (us) | Analytical Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pre_change_2pass` (Pass 1 + Pass 2) | 0.39322 | 151,258,624 | 100.81 | 19.65 | 120.46 | 27.69% | 86.77% | 339.84 | `0.80x` (`ok=True`) |
| `post_change_1pass` (`rmsnorm_triton`) | 0.29798 | 100,664,832 | 50.34 | 19.78 | 70.12 | 50.12% | 92.40% | 229.44 | `0.70x` (`ok=True`) |
| `torch.compile` (`Inductor`) | 0.29696 | 100,664,832 | 50.34 | 17.57 | 67.91 | 50.23% | 47.83% | 217.98 | `n/a` |
| `helion` | 0.29798 | 100,664,832 | 50.34 | 20.62 | 70.96 | 50.11% | 92.14% | 231.81 | `n/a` |
| `library` (`F.rms_norm`) | 0.29901 | 100,664,832 | 50.36 | 24.26 | 74.62 | 58.36% | 89.48% | 259.78 | `n/a` |
| `eager` | 2.61368 | 100,664,832 | `n/a` | `n/a` | `n/a` | `n/a` | `n/a` | `n/a` | `n/a` |

**Counter Interpretation:**
- Fusing the split two-pass kernel (`Pass 1`: `50.34 MB` read, `2.13%` L2 hit, `159.90 us`; `Pass 2`: `50.47 MB` read, `50.40%` L2 hit, `179.94 us`) into single-pass register-cached `rmsnorm_triton` cuts DRAM reads from **`100.81 MB` to `50.34 MB` (`-50.06%`)**, raises achieved occupancy (`86.77%` to `92.40%`), and reduces `ncu` kernel duration by **`1.481x`** (`339.84 us` to `229.44 us`).
- Write traffic measures `~17.6` to `24.3 MB` rather than `50.3 MB` during a single `ncu` window because the `48 MiB` Ada write-back L2 cache retains ~`30 MB` of output lines before writeback eviction, giving `0.70x`–`0.80x` total DRAM vs analytical lower bound (`<= 2.0x` threshold).
- At locked `ncu` clocks, `torch.compile` (`217.98 us`, `106.95M` FLOPs) slightly outperforms `post_change_1pass` (`229.44 us`, `134.22M` FLOPs, `0.950x`) despite lower occupancy (`47.83%` vs `92.40%`), while both beat ATen `library` (`259.78 us`).

## 5. Controlled Coding-Agent Arm Analysis

Evaluating local Ollama `gemma4:e4b` against frozen specification [agent_kernel_spec.md](../prompts/agent_kernel_spec.md) ([results.json](../results/agent/2026-11-29-392353bdc656/results.json)):

- **Zero-Shot (`generated_v0.py`):** **`0/69` passing** (`0.00x`). Truncated mid-f-string at line 162 (`SyntaxError`), plus five structural Triton defects: dynamic `tl.arange(0, C)` with missing column masks, hardcoded contiguous `start_row * C` offsets failing on `N21` views, non-existent `tl.pow`/`tl.cast`, missing `tl.float32` promotion prior to squaring (`bf16`/`fp16` precision collapse), and ignored `eps` parameter.
- **Post-Roofline Analysis (`post_analysis.py`):** Fixing block power-of-2 tiling, explicit `stride_x`, `tl.float32` register caching, single-pass `tl.rsqrt`, and runtime `eps` yields **`69/69` passing** and **`1.410x`** geometric mean speedup over `torch.compile` on `N06`/`N09`/`N11`/`N12`/`N15` `bf16`.

## 6. End-to-End `ScratchLM` Throughput & Amdahl Reconciliation

In [e2e/results.json](../results/e2e/2026-11-29-392353bdc656/results.json) (`batch_size=4`, `prefill_len=512`, `64` decode tokens, `bf16`, `12` repeats):

- **Decode `tok/s`:** `412.36 tok/s` (`[377.42, 440.93]`) to `486.19 tok/s` (`[412.25, 505.56]`, observed **`1.179x`**, delta `+73.84 tok/s`, 95% CI `[+46.47, +75.84]`).
- **Prefill `tok/s`:** `131,519.3` to `143,265.2 tok/s` (`1.089x`).
- **Amdahl Reconciliation:** With `p_rmsnorm = 0.3593` (`make hot-spot`) and decode kernel speedup `s = 5.244x` (`eager 21.50 us` vs `triton 4.10 us` on `N02` `4x768`), ideal kernel-only Amdahl predicts `1 / ((1 - 0.3593) + 0.3593 / 5.244) = 1.410x`. Achieving `1.179x` (`83.6%` of isolated prediction) reflects fixed Python `nn.Module` dispatch overhead (`139.07 ms` CPU wall time across 33 steps), RoPE/KV-cache `cat` allocations, and WDDM launch latency between un-graphed eager transformer blocks.

## 7. Explicit Non-Claims

1. Local `CUDA C++` (`calibration_cuda.cu`) is strictly a calibration softmax kernel for cross-runtime latency parity (`0.440x`–`1.105x` vs ATen library); no production C++/CUTLASS GEMM claims are made.
2. Measurements apply solely to the fingerprinted `NVIDIA RTX 3500 Ada Generation Laptop GPU` (`12 GB`, `SM 8.9`, WSL2 CUDA `13.0`, commit `392353bdc656`) and do not claim datacenter H100/B200 performance.
3. Slowdowns beside speedups (`M05` `bf16` matmul vs cuBLAS, `S07` softmax vs ATen, `post_change_1pass` vs `torch.compile` at locked `ncu` clocks and vs Helion at `N23` `bf16`) are reported explicitly.
4. All evaluations cover single-GPU forward/autoregressive inference; multi-GPU collectives, distributed training, backward passes, and unmerged upstream library PRs are excluded from all claims.
