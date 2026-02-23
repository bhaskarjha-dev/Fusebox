"""Interleaved L2-flushed benchmark runner using Triton do_bench and CUDA events."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
import triton.testing

from fusebox.bench.stats import (
    RatioComparison,
    TimingSummary,
    compare_against_baseline,
    summarize_timings,
)
from fusebox.check.oracle import enforce_ieee_fp32


@dataclass(frozen=True)
class ShapeBenchmarkRow:
    """Benchmark measurements for one implementation on one shape and dtype."""

    shape_id: str
    op_name: str
    impl_name: str
    dtype_name: str
    summary: TimingSummary
    cudagraph_p50_ms: float | None
    vs_compile: RatioComparison | None
    vs_library: RatioComparison | None


def allocate_l2_flush_buffer(multiplier: float = 2.5) -> torch.Tensor | None:
    """Allocate a device buffer >= 2x L2 cache size for explicit cache eviction."""
    if not torch.cuda.is_available():
        return None
    props = torch.cuda.get_device_properties(0)
    l2_bytes = int(getattr(props, "L2_cache_size", 32 * 1024 * 1024))
    target_bytes = int(max(64 * 1024 * 1024, l2_bytes * multiplier))
    return torch.empty(target_bytes // 4, dtype=torch.int32, device="cuda")


def _time_single_session_cuda(
    fn: Callable[[], object],
    *,
    l2_buf: torch.Tensor | None,
    reps: int,
    warmup: int = 25,
) -> list[float]:
    del l2_buf  # triton.testing.do_bench handles 256 MB L2 eviction internally per rep
    raw = triton.testing.do_bench(fn, warmup=warmup, rep=reps, return_mode="all")
    if isinstance(raw, list):
        return [float(x) for x in raw]
    if isinstance(raw, (int, float)):
        return [float(raw)]
    raise RuntimeError(f"Unexpected do_bench return value: {raw!r}")


def _time_cudagraph_median_ms(fn: Callable[[], object]) -> float | None:
    if not torch.cuda.is_available():
        return None
    try:
        res = triton.testing.do_bench_cudagraph(fn, rep=100, return_mode="median")
        return float(res) if isinstance(res, (int, float)) else None
    except Exception:
        return None


def benchmark_interleaved_cuda(
    callables: dict[str, Callable[[], object]],
    *,
    reps_per_session: int = 100,
    sessions: int = 3,
    include_cudagraph: bool = False,
) -> tuple[dict[str, list[float]], dict[str, float | None]]:
    """Run 3 interleaved benchmark sessions rotating implementation order."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for benchmark_interleaved_cuda.")
    enforce_ieee_fp32()
    l2_buf = allocate_l2_flush_buffer(2.5)
    names = list(callables.keys())
    collected: dict[str, list[float]] = {name: [] for name in names}
    cg_medians: dict[str, float | None] = {name: None for name in names}

    for sess in range(sessions):
        rotated = names[sess % len(names) :] + names[: sess % len(names)]
        for name in rotated:
            samples = _time_single_session_cuda(
                callables[name], l2_buf=l2_buf, reps=reps_per_session, warmup=25
            )
            collected[name].extend(samples)

    if include_cudagraph:
        for name in names:
            if "compile" in name:
                continue
            cg_medians[name] = _time_cudagraph_median_ms(callables[name])

    return collected, cg_medians


def build_shape_comparisons(
    *,
    shape_id: str,
    op_name: str,
    dtype_name: str,
    samples_by_impl: dict[str, list[float]],
    cudagraph_by_impl: dict[str, float | None],
    compile_baseline: str = "torch.compile",
    library_baseline: str = "eager",
    reps_per_session: int = 100,
    sessions: int = 3,
) -> list[ShapeBenchmarkRow]:
    """Summarize raw samples and pair every candidate against torch.compile and library calls."""
    rows: list[ShapeBenchmarkRow] = []
    compile_samples = samples_by_impl.get(compile_baseline)
    lib_samples = samples_by_impl.get(library_baseline)

    for impl_name, samples in samples_by_impl.items():
        summary = summarize_timings(samples, reps_per_session=reps_per_session, sessions=sessions)
        vs_compile = (
            compare_against_baseline(
                samples,
                compile_samples,
                candidate_name=impl_name,
                baseline_name=compile_baseline,
            )
            if compile_samples is not None and impl_name != compile_baseline
            else None
        )
        vs_lib = (
            compare_against_baseline(
                samples,
                lib_samples,
                candidate_name=impl_name,
                baseline_name=library_baseline,
            )
            if lib_samples is not None and impl_name != library_baseline
            else None
        )
        rows.append(
            ShapeBenchmarkRow(
                shape_id=shape_id,
                op_name=op_name,
                impl_name=impl_name,
                dtype_name=dtype_name,
                summary=summary,
                cudagraph_p50_ms=cudagraph_by_impl.get(impl_name),
                vs_compile=vs_compile,
                vs_library=vs_lib,
            )
        )
    return rows
