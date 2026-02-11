"""Empirical RTX 3500 Ada memory bandwidth and GEMM compute ceiling calibration."""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import torch


@dataclass(frozen=True)
class MeasuredCeilings:
    """Empirically measured GPU bandwidth and compute ceilings."""

    gpu_name: str
    compute_capability: str
    l2_cache_mb: float
    dram_bw_gb_s: float
    fp32_ieee_tflops: float
    tf32_tflops: float
    fp16_tflops: float
    bf16_tflops: float
    measured_at: str


def _bench_cuda_ms(fn: object, *, warmup: int = 10, rep: int = 50) -> float:
    assert callable(fn)
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_ms: list[float] = []
    for _ in range(rep):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times_ms.append(float(start.elapsed_time(end)))
    return float(statistics.median(times_ms))


def measure_empirical_ceilings() -> MeasuredCeilings:
    """Run D2D copy and GEMM microbenchmarks on local CUDA GPU."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required to measure hardware ceilings.")

    props = torch.cuda.get_device_properties(0)
    l2_bytes = int(getattr(props, "L2_cache_size", 32 * 1024 * 1024))
    l2_mb = l2_bytes / (1024.0 * 1024.0)

    # Device-to-device copy >> L2 size (256 MiB read + 256 MiB write = 512 MiB moved)
    n_elems = 64 * 1024 * 1024  # 256 MiB in fp32
    src = torch.empty(n_elems, dtype=torch.float32, device="cuda")
    dst = torch.empty(n_elems, dtype=torch.float32, device="cuda")
    src.fill_(1.0)
    copy_ms = _bench_cuda_ms(lambda: dst.copy_(src), warmup=10, rep=40)
    dram_bw_gb_s = (2.0 * n_elems * 4.0) / (copy_ms * 1e-3) / 1e9

    # GEMM throughput across precision modes (4096x4096x4096 -> 2*N^3 FLOPs)
    m = n = k = 4096
    flops = 2.0 * m * n * k

    def _gemm_tflops(dtype: torch.dtype, allow_tf32: bool) -> float:
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        a = torch.randn((m, k), dtype=dtype, device="cuda")
        b = torch.randn((k, n), dtype=dtype, device="cuda")
        out = torch.empty((m, n), dtype=dtype, device="cuda")
        ms = _bench_cuda_ms(lambda: torch.mm(a, b, out=out), warmup=8, rep=30)
        return (flops / (ms * 1e-3)) / 1e12

    fp32_ieee = _gemm_tflops(torch.float32, False)
    tf32 = _gemm_tflops(torch.float32, True)
    fp16 = _gemm_tflops(torch.float16, False)
    bf16 = _gemm_tflops(torch.bfloat16, False)
    torch.backends.cuda.matmul.allow_tf32 = False

    return MeasuredCeilings(
        gpu_name=props.name,
        compute_capability=f"{props.major}.{props.minor}",
        l2_cache_mb=round(l2_mb, 2),
        dram_bw_gb_s=round(dram_bw_gb_s, 2),
        fp32_ieee_tflops=round(fp32_ieee, 2),
        tf32_tflops=round(tf32, 2),
        fp16_tflops=round(fp16, 2),
        bf16_tflops=round(bf16, 2),
        measured_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )


def update_ceilings_toml(ceilings: MeasuredCeilings, repo_root: Path = Path(".")) -> Path:
    """Persist empirical ceilings cleanly to config/ceilings.toml."""
    path = repo_root / "config" / "ceilings.toml"
    today = time.strftime("%Y-%m-%d", time.gmtime())
    content = f'''schema_version = "1.0.0"
as_of_date = "{today}"

[gpu]
name = "{ceilings.gpu_name}"
architecture = "Ada Lovelace"
compute_capability = "{ceilings.compute_capability}"
vram_gb = 12
l2_cache_mb = {ceilings.l2_cache_mb}
sm_count = 40

[datasheet]
dram_bw_gb_s = 384.0
fp32_tflops = 23.0
fp16_tensor_tflops = 92.0
bf16_tensor_tflops = 92.0
note = "Laptop GPU boost clocks and TGP vary thermally; empirical ceilings supersede datasheet numbers for roofline ridge points."

[empirical]
status = "measured"
dram_bw_gb_s = {ceilings.dram_bw_gb_s}
fp32_ieee_tflops = {ceilings.fp32_ieee_tflops}
tf32_tflops = {ceilings.tf32_tflops}
fp16_tflops = {ceilings.fp16_tflops}
bf16_tflops = {ceilings.bf16_tflops}
measured_at = "{ceilings.measured_at}"
'''
    path.write_text(content, encoding="utf-8")
    return path
