"""Unit tests for ncu CSV parsing, analytical roofline math, and PNG rendering."""

from __future__ import annotations

from pathlib import Path

from fusebox.roofline.analytical import (
    analytical_matmul,
    analytical_rmsnorm,
    analytical_softmax,
    classify_bottleneck,
)
from fusebox.roofline.ncu import (
    NcKernelMetrics,
    aggregate_ncu_metrics,
    cross_check_analytical,
    parse_ncu_csv,
)
from fusebox.roofline.plotter import RooflinePoint, plot_roofline

SAMPLE_NCU_CSV = """==PROF== Connected to process 1234
"ID","Process ID","Process Name","Host Name","Kernel Name","Context","Stream","Metric Name","Metric Unit","Metric Value"
"0","1234","python3","localhost","_rmsnorm_kernel","1","7","dram__bytes_read.sum","byte","1,575,936"
"0","1234","python3","localhost","_rmsnorm_kernel","1","7","dram__bytes_write.sum","byte","1,572,864"
"0","1234","python3","localhost","_rmsnorm_kernel","1","7","lts__t_sector_hit_rate.pct","%","64.5"
"0","1234","python3","localhost","_rmsnorm_kernel","1","7","sm__warps_active.avg.pct_of_peak_sustained_active","%","72.1"
"0","1234","python3","localhost","_rmsnorm_kernel","1","7","smsp__sass_thread_inst_executed_op_fadd_pred_on.sum","inst","786432"
"0","1234","python3","localhost","_rmsnorm_kernel","1","7","smsp__sass_thread_inst_executed_op_fmul_pred_on.sum","inst","1572864"
"0","1234","python3","localhost","_rmsnorm_kernel","1","7","smsp__sass_thread_inst_executed_op_ffma_pred_on.sum","inst","786432"
"0","1234","python3","localhost","_rmsnorm_kernel","1","7","gpu__time_duration.sum","us","14.2"
"""


def test_parse_ncu_csv_and_cross_check() -> None:
    """Verify ncu CSV parsing scales units properly and validates analytical DRAM bytes."""
    kernels = parse_ncu_csv(SAMPLE_NCU_CSV)
    assert len(kernels) == 1
    k = kernels[0]
    assert k.kernel_name == "_rmsnorm_kernel"
    assert abs(k.total_dram_bytes - 3148800.0) < 1e-3
    assert abs(k.duration_ns - 14200.0) < 1e-3
    assert abs(k.achieved_bw_gb_s - (3148800.0 / 14200.0)) < 1e-2

    theory = analytical_rmsnorm("N10", rows=1024, cols=768, dtype_name="bf16")
    ok, ratio, _ = cross_check_analytical(k, theory, max_ratio=2.0)
    assert ok
    assert 0.9 <= ratio <= 1.1


def test_analytical_models_and_bottleneck_classifier() -> None:
    """Verify arithmetic intensity separation between GEMM and memory-bound norm/softmax."""
    mm = analytical_matmul("M02", m=1024, n=2048, k=768, dtype_name="bf16")
    sm = analytical_softmax("S05", rows=2048, cols=512, dtype_name="bf16")
    assert mm.arithmetic_intensity > 250.0
    assert sm.arithmetic_intensity < 5.0
    assert (
        classify_bottleneck(sm.arithmetic_intensity, 180.0, 82.0, 2.0) == "memory_bandwidth_bound"
    )
    assert classify_bottleneck(mm.arithmetic_intensity, 180.0, 50.0, 78.0) == "compute_bound"


def test_roofline_plot_size_under_200kb(tmp_path: Path) -> None:
    """Generated log-log roofline PNG stays strictly <= 200 KB."""
    out = tmp_path / "roofline_test.png"
    points = [
        RooflinePoint("pre_change", 1.25, 220.0, "pre_change", arrow_to=(1.25, 360.0)),
        RooflinePoint("post_change", 1.25, 360.0, "post_change"),
        RooflinePoint("torch.compile", 1.25, 330.0, "torch.compile"),
    ]
    plot_roofline(
        out_path=out,
        title="RTX 3500 Ada Test Roofline",
        peak_bw_gb_s=285.0,
        peak_tflops=56.0,
        points=points,
    )
    assert out.exists()
    assert out.stat().st_size <= 200 * 1024


def test_aggregate_multi_kernel_ncu_metrics() -> None:
    """Verify multi-pass ncu summation and duration-weighted occupancy/L2 rates."""
    p1 = NcKernelMetrics("pass1", 50_000_000.0, 1_000_000.0, 2.0, 90.0, 100.0, 100_000.0)
    p2 = NcKernelMetrics("pass2", 50_000_000.0, 20_000_000.0, 50.0, 80.0, 40.0, 300_000.0)
    agg = aggregate_ncu_metrics([p1, p2], name="pre_2pass")
    assert agg.dram_bytes_read == 100_000_000.0
    assert agg.dram_bytes_write == 21_000_000.0
    assert agg.duration_ns == 400_000.0
    assert agg.flops_f32 == 140.0
    assert abs(agg.l2_hit_rate_pct - 38.0) < 1e-6
    assert abs(agg.achieved_occupancy_pct - 82.5) < 1e-6
