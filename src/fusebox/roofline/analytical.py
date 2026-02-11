"""Analytical byte, FLOP, and arithmetic intensity models for kernel roofline checks."""

from __future__ import annotations

from dataclasses import dataclass

DTYPE_BYTES: dict[str, int] = {
    "fp32": 4,
    "fp16": 2,
    "bf16": 2,
}


@dataclass(frozen=True)
class AnalyticalWork:
    """Theoretical minimum DRAM traffic, FLOPs, and ridge arithmetic intensity."""

    op_name: str
    shape_id: str
    dtype_name: str
    analytical_bytes: int
    analytical_flops: int

    @property
    def arithmetic_intensity(self) -> float:
        """FLOPs per byte."""
        return float(self.analytical_flops) / max(1.0, float(self.analytical_bytes))


def analytical_matmul(shape_id: str, m: int, n: int, k: int, dtype_name: str) -> AnalyticalWork:
    """Analytical work for C = A @ B: reads A(M,K)+B(K,N), writes C(M,N), 2*M*N*K FLOPs."""
    elem = DTYPE_BYTES[dtype_name]
    total_bytes = (m * k + k * n + m * n) * elem
    flops = 2 * m * n * k
    return AnalyticalWork("matmul", shape_id, dtype_name, total_bytes, flops)


def analytical_softmax(shape_id: str, rows: int, cols: int, dtype_name: str) -> AnalyticalWork:
    """Analytical work for row softmax: 1 read + 1 write per element, ~5 ops/element."""
    elem = DTYPE_BYTES[dtype_name]
    total_bytes = 2 * rows * cols * elem
    # max reduce (1) + sub (1) + exp (1) + sum reduce (1) + div (1) = 5 FLOPs/elem
    flops = 5 * rows * cols
    return AnalyticalWork("softmax", shape_id, dtype_name, total_bytes, flops)


def analytical_layernorm(shape_id: str, rows: int, cols: int, dtype_name: str) -> AnalyticalWork:
    """Analytical work for LayerNorm: read X, gamma, beta; write Y; ~8 ops/element."""
    elem = DTYPE_BYTES[dtype_name]
    total_bytes = (2 * rows * cols + 2 * cols) * elem
    flops = 8 * rows * cols
    return AnalyticalWork("layernorm", shape_id, dtype_name, total_bytes, flops)


def analytical_rmsnorm(shape_id: str, rows: int, cols: int, dtype_name: str) -> AnalyticalWork:
    """Analytical work for RMSNorm: read X and weight, write Y; ~5 ops/element."""
    elem = DTYPE_BYTES[dtype_name]
    total_bytes = (2 * rows * cols + cols) * elem
    flops = 5 * rows * cols
    return AnalyticalWork("rmsnorm", shape_id, dtype_name, total_bytes, flops)


def classify_bottleneck(
    arithmetic_intensity: float,
    ridge_point: float,
    achieved_bw_pct: float,
    achieved_flops_pct: float,
) -> str:
    """Classify kernel regime relative to GPU roofline ridge point."""
    if arithmetic_intensity < ridge_point * 0.85:
        if achieved_bw_pct < 35.0:
            return "latency_or_launch_bound"
        return "memory_bandwidth_bound"
    if arithmetic_intensity > ridge_point * 1.15:
        if achieved_flops_pct < 30.0:
            return "latency_or_stall_bound"
        return "compute_bound"
    return "ridge_balanced"
