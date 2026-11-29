# Correctness Specification and Dual-Oracle Validation

Every kernel in Fusebox must pass dual-oracle numerical validation across `fp32`, `fp16`, and `bf16` before any latency or speedup measurement runs (`eval_runner.py` aborts prior to timing if any core case fails).

## 1. Dual-Oracle Criterion

Configured in [tolerances.toml](../config/tolerances.toml) and implemented in [oracle.py](../src/fusebox/check/oracle.py):

1. **Same-Dtype Reference Parity:** Output must match same-dtype PyTorch via `torch.testing.assert_close(..., equal_nan=True)`:
   - `fp32`: `rtol = 1e-5`, `atol = 1e-6`, `torch.backends.cuda.matmul.allow_tf32 = False` (`input_precision = "ieee"` inside Triton `tl.dot`)
   - `fp16`: `rtol = 1e-2`, `atol = 1e-3`
   - `bf16`: `rtol = 2e-2`, `atol = 1e-2`
2. **High-Precision `fp64` Oracle Bound:** Against an `fp64` reference evaluated on CPU/CUDA, maximum finite error `max_cand_err` must satisfy:
   `max_cand_err <= max(fp64_multiplier * max_torch_err, abs_floor + rtol * max_abs_oracle)`
   with `fp64_multiplier = 2.0`. Scaling `abs_floor` with `rtol * max_abs_oracle` keeps IEEE `fp32` ULP growth proportional on large `25M`-element tensors (`N23`, `|y| ~ 6`) where `F.rms_norm` (`library`), `torch.compile`, and Triton all exhibit ~`1.27e-6` (`~2.5 ULPs`).
3. **NaN / Inf Sign Parity:** Exact element-wise equality of `isnan`, `isinf`, and infinite sign bits (tested directly via `S08` extreme-scale and `S09` causal all-`-inf` softmax rows).

## 2. Deterministic Shape & Edge Grids

Defined in [grid.toml](../config/grid.toml) and constructed deterministically via CRC32 seeds (`_stable_seed` in [cases.py](../src/fusebox/check/cases.py)):

- **RMSNorm Hotspot (`N01`–`N23`, 23 shapes x 3 dtypes = 69 cases/impl):** Decode batches (`1x768` to `16x768`), prefill sequences (`32x768` to `4096x768` and `Qwen3-0.6B` `d=1024`), non-power-of-two odd tails (`33x769`, `127x1025`, `257x768`), zero rows (`N19`), `1e3`-scaled inputs (`N20`), strided non-contiguous slices (`N21`), and an L2-exceeding `50.3 MB` tensor (`N23`, `32768x768`).
- **Stage 1 Calibration & Microbenchmarks (`30+` standalone cases):** `M01`–`M05` (`matmul`, including `1x768x768` decode GEMV and `384x3072x768` odd MLP), `S01`–`S10` (`softmax` covering scalar `1x1`, odd tails `7x13`, `128x257`, `1024x4099`, `256x32768` vocab softmax, `1e4` magnitude scaling, causal all-`-inf` rows, and strided views), and `L01`–`L06` (`layernorm`).

## 3. Latest Verification Results (`603/603` Passing Core + Post-Analysis Cases, Commit `392353bdc656`)

From [results.json](../results/correctness/2026-11-29-392353bdc656/results.json):

| Scope | Implementations Checked | Cases Passed | Worst FP64 Error (`fp32`) | Worst FP64 Error (`bf16`) | Log Artifact |
|---|---|---:|---:|---:|---|
| Core RMSNorm (`N01`–`N23` x 3 dtypes) | `eager`, `library`, `torch.compile`, `triton_pre`, `triton`, `helion` | `414/414` | `1.275e-6` (`library`), `1.272e-6` (`triton`/`helion`/`compile`) | `0.03227` (`triton`/`helion`/`eager`) | [samples_rmsnorm.jsonl](../results/correctness/2026-11-29-392353bdc656/samples_rmsnorm.jsonl) |
| Calibration Softmax (`S01`–`S10` x 3 dtypes) | `softmax_eager`, `softmax_compile`, `softmax_triton`, `softmax_cuda_cal` | `120/120` | `4.438e-8` | `0.001754` | [samples_softmax.jsonl](../results/correctness/2026-11-29-392353bdc656/samples_softmax.jsonl) |
| Agent Post-Analysis (`N01`–`N23` x 3 dtypes) | `agent_post_analysis` | `69/69` | `1.272e-6` | `0.03227` | [samples_rmsnorm.jsonl](../results/correctness/2026-11-29-392353bdc656/samples_rmsnorm.jsonl) |
| Agent Zero-Shot (`agent_v0`) | `generated_v0.py` (`gemma4:e4b`) | `0/69` (reported separately) | `inf` (`SyntaxError` line 162) | `inf` | [agent/results.json](../results/agent/2026-11-29-392353bdc656/results.json) |

## 4. Planted-Bug and Property Regression Gates

- **Three Planted-Bug Gates ([test_dual_oracle_and_planted_bugs.py](../tests/unit/test_dual_oracle_and_planted_bugs.py)):**
  1. Softmax without row-max subtraction (`exp` overflow at `x * 100`).
  2. `bf16` intermediate sum accumulation in RMSNorm (precision collapse beyond `acc >= 256`).
  3. Off-by-one column mask dropping the final column of odd-width rows (`257`).
- **Hypothesis Property Tests ([test_kernel_invariants.py](../tests/property/test_kernel_invariants.py)):** Random odd widths (`[1, 513]`), arbitrary stride slices, negative-scaling invariance, translation equivariance of softmax (`softmax(x + c) == softmax(x)`), and positive scaling invariance of RMSNorm (`RMSNorm(c * x) == sign(c) * RMSNorm(x)`).
