"""Local Nsight Compute (ncu) CSV capture, counter parser, and analytical cross-check."""

from __future__ import annotations

import csv
import io
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from fusebox.roofline.analytical import AnalyticalWork

DEFAULT_NCU_METRICS = [
    "dram__bytes_read.sum",
    "dram__bytes_write.sum",
    "lts__t_sector_hit_rate.pct",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "smsp__sass_thread_inst_executed_op_fadd_pred_on.sum",
    "smsp__sass_thread_inst_executed_op_fmul_pred_on.sum",
    "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum",
    "gpu__time_duration.sum",
]


@dataclass(frozen=True)
class NcKernelMetrics:
    """Parsed hardware metrics for one kernel launch from Nsight Compute CSV."""

    kernel_name: str
    dram_bytes_read: float
    dram_bytes_write: float
    l2_hit_rate_pct: float
    achieved_occupancy_pct: float
    flops_f32: float
    duration_ns: float

    @property
    def total_dram_bytes(self) -> float:
        return self.dram_bytes_read + self.dram_bytes_write

    @property
    def achieved_bw_gb_s(self) -> float:
        if self.duration_ns <= 0:
            return 0.0
        return self.total_dram_bytes / self.duration_ns  # bytes / ns == GB/s

    @property
    def achieved_gflops(self) -> float:
        if self.duration_ns <= 0:
            return 0.0
        return self.flops_f32 / self.duration_ns  # FLOPs / ns == GFLOP/s


@dataclass(frozen=True)
class NcCaptureOutcome:
    """Result of executing local ncu against a command."""

    ok: bool
    status: str
    raw_csv: str
    kernels: list[NcKernelMetrics]
    error_message: str = ""


def find_ncu_binary() -> str | None:
    """Locate local ncu executable if installed."""
    for candidate in (
        shutil.which("ncu"),
        "/opt/nvidia/nsight-compute/2025.3.1/ncu",
        "/usr/local/cuda-13.0/bin/ncu",
        "/usr/local/cuda/bin/ncu",
    ):
        if candidate and Path(candidate).exists():
            return candidate
    return None


def _parse_metric_float(raw_value: str) -> float:
    cleaned = raw_value.replace(",", "").strip()
    if not cleaned:
        return 0.0
    try:
        return float(cleaned)
    except ValueError:
        return 0.0


def _unit_scale(metric_name: str, unit: str) -> float:
    u = unit.strip().lower()
    if "duration" in metric_name:
        if u in {"ns", "nsecond"}:
            return 1.0
        if u in {"us", "usecond"}:
            return 1e3
        if u in {"ms", "msecond"}:
            return 1e6
        if u in {"s", "second"}:
            return 1e9
    if "bytes" in metric_name:
        if u == "byte":
            return 1.0
        if u in {"kbyte", "kb"}:
            return 1e3
        if u in {"mbyte", "mb"}:
            return 1e6
        if u in {"gbyte", "gb"}:
            return 1e9
    return 1.0


def parse_ncu_csv(csv_text: str) -> list[NcKernelMetrics]:
    """Parse `ncu --csv` output rows into structured per-kernel metrics."""
    lines = [
        line
        for line in csv_text.splitlines()
        if line.strip() and not line.startswith("==") and not line.startswith("Prof")
    ]
    if not lines:
        return []

    # Locate the actual CSV header row
    header_idx = -1
    for idx, line in enumerate(lines):
        if '"ID"' in line or line.startswith("ID,") or '"Kernel Name"' in line:
            header_idx = idx
            break
    if header_idx < 0:
        return []

    reader = csv.DictReader(io.StringIO("\n".join(lines[header_idx:])))
    per_launch: dict[tuple[str, str], dict[str, float]] = {}
    for row in reader:
        launch_id = str(row.get("ID", "0")).strip()
        kname = str(row.get("Kernel Name", "unknown")).strip()
        mname = str(row.get("Metric Name", "")).strip()
        munit = str(row.get("Metric Unit", "")).strip()
        mval = _parse_metric_float(str(row.get("Metric Value", "0"))) * _unit_scale(mname, munit)
        if not mname:
            continue
        bucket = per_launch.setdefault((launch_id, kname), {})
        bucket[mname] = mval

    results: list[NcKernelMetrics] = []
    for (_, kname), metrics in per_launch.items():
        fadd = metrics.get("smsp__sass_thread_inst_executed_op_fadd_pred_on.sum", 0.0)
        fmul = metrics.get("smsp__sass_thread_inst_executed_op_fmul_pred_on.sum", 0.0)
        ffma = metrics.get("smsp__sass_thread_inst_executed_op_ffma_pred_on.sum", 0.0)
        flops = fadd + fmul + 2.0 * ffma
        results.append(
            NcKernelMetrics(
                kernel_name=kname,
                dram_bytes_read=metrics.get("dram__bytes_read.sum", 0.0),
                dram_bytes_write=metrics.get("dram__bytes_write.sum", 0.0),
                l2_hit_rate_pct=metrics.get("lts__t_sector_hit_rate.pct", 0.0),
                achieved_occupancy_pct=metrics.get(
                    "sm__warps_active.avg.pct_of_peak_sustained_active", 0.0
                ),
                flops_f32=flops,
                duration_ns=metrics.get("gpu__time_duration.sum", 0.0),
            )
        )
    return results


def aggregate_ncu_metrics(
    kernels: list[NcKernelMetrics], name: str = "combined"
) -> NcKernelMetrics:
    """Aggregate multiple launched kernels (e.g. multi-pass ops) into one summary record."""
    if not kernels:
        return NcKernelMetrics(name, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    if len(kernels) == 1:
        return kernels[0]
    total_dur = sum(k.duration_ns for k in kernels)
    if total_dur > 0:
        w_l2 = sum(k.l2_hit_rate_pct * k.duration_ns for k in kernels) / total_dur
        w_occ = sum(k.achieved_occupancy_pct * k.duration_ns for k in kernels) / total_dur
    else:
        w_l2 = sum(k.l2_hit_rate_pct for k in kernels) / len(kernels)
        w_occ = sum(k.achieved_occupancy_pct for k in kernels) / len(kernels)
    return NcKernelMetrics(
        kernel_name=name,
        dram_bytes_read=sum(k.dram_bytes_read for k in kernels),
        dram_bytes_write=sum(k.dram_bytes_write for k in kernels),
        l2_hit_rate_pct=round(w_l2, 2),
        achieved_occupancy_pct=round(w_occ, 2),
        flops_f32=sum(k.flops_f32 for k in kernels),
        duration_ns=total_dur,
    )


def cross_check_analytical(
    measured: NcKernelMetrics, work: AnalyticalWork, max_ratio: float = 2.0
) -> tuple[bool, float, str]:
    """Verify measured DRAM bytes are plausible relative to analytical traffic."""
    if measured.total_dram_bytes <= 0 or work.analytical_bytes <= 0:
        return False, 0.0, "Zero bytes measured or analytical bytes invalid"
    ratio = measured.total_dram_bytes / float(work.analytical_bytes)
    # Ratios below ~0.5 indicate L2 caching / uncounted paths; > max_ratio indicates excess reloads/spills
    ok = ratio <= max_ratio
    note = (
        f"DRAM traffic ratio={ratio:.2f}x vs analytical minimum "
        f"({measured.total_dram_bytes:.0f} B measured vs {work.analytical_bytes} B theory)"
    )
    return ok, ratio, note


def run_ncu_csv(
    target_cmd: list[str],
    *,
    kernel_regex: str | None = None,
    metrics: list[str] | None = None,
    launch_count: int | None = 1,
    profile_from_start: bool = True,
    timeout_s: int = 120,
) -> NcCaptureOutcome:
    """Invoke local ncu CLI in CSV mode without bypassing permissions."""
    ncu_bin = find_ncu_binary()
    if ncu_bin is None:
        return NcCaptureOutcome(
            ok=False,
            status="ncu_not_found",
            raw_csv="",
            kernels=[],
            error_message="ncu executable not found on PATH or standard CUDA directories.",
        )

    cmd = [
        ncu_bin,
        "--csv",
        "--target-processes",
        "all",
        "--metrics",
        ",".join(metrics or DEFAULT_NCU_METRICS),
    ]
    if not profile_from_start:
        cmd.extend(["--profile-from-start", "off"])
    if launch_count is not None:
        cmd.extend(["--launch-count", str(launch_count)])
    if kernel_regex:
        cmd.extend(["--kernel-name", f"regex:{kernel_regex}"])
    cmd.extend(target_cmd)

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if "ERR_NVGPUCTRPERM" in combined:
        return NcCaptureOutcome(
            ok=False,
            status="blocked_ERR_NVGPUCTRPERM",
            raw_csv=combined,
            kernels=[],
            error_message=(
                "ERR_NVGPUCTRPERM: Enable NVIDIA Control Panel developer GPU performance "
                "counters for all users on Windows host."
            ),
        )
    if proc.returncode != 0:
        return NcCaptureOutcome(
            ok=False,
            status=f"ncu_exit_{proc.returncode}",
            raw_csv=combined,
            kernels=[],
            error_message=combined.strip()[:400],
        )

    kernels = parse_ncu_csv(proc.stdout)
    return NcCaptureOutcome(
        ok=len(kernels) > 0,
        status="ok" if kernels else "no_kernels_captured",
        raw_csv=proc.stdout,
        kernels=kernels,
        error_message="" if kernels else "ncu completed but matched zero kernel launches.",
    )
