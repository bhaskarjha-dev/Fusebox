"""Nsight Compute pre/post optimization profiling and roofline figure compilation."""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from fusebox.bench.runner import benchmark_interleaved_cuda
from fusebox.bench.stats import summarize_timings
from fusebox.config import load_ceilings
from fusebox.evidence.compiler import current_git_sha
from fusebox.kernels.hotspot_compile import rmsnorm_compile
from fusebox.kernels.hotspot_eager import rmsnorm_eager, rmsnorm_library
from fusebox.kernels.hotspot_helion import rmsnorm_helion
from fusebox.kernels.hotspot_triton import rmsnorm_triton, rmsnorm_triton_pre
from fusebox.roofline.analytical import AnalyticalWork, analytical_rmsnorm, classify_bottleneck
from fusebox.roofline.ncu import (
    NcCaptureOutcome,
    aggregate_ncu_metrics,
    cross_check_analytical,
    run_ncu_csv,
)
from fusebox.roofline.plotter import RooflinePoint, plot_roofline


def _isolated_ncu_snippet(
    import_stmt: str, call_expr: str, rows: int, cols: int, dtype_name: str
) -> str:
    torch_dt = dtype_name.replace("bf16", "bfloat16").replace("fp32", "float32")
    return (
        f"import torch; {import_stmt}; "
        f"x=torch.randn({rows},{cols},device='cuda',dtype=torch.{torch_dt}); "
        f"w=torch.ones({cols},device='cuda',dtype=x.dtype); "
        f"l2=torch.empty(128*1024*1024//4,dtype=torch.int32,device='cuda'); "
        f"[({call_expr}) for _ in range(3)]; l2.zero_(); torch.cuda.synchronize(); "
        f"torch.cuda.cudart().cudaProfilerStart(); {call_expr}; torch.cuda.synchronize(); "
        f"torch.cuda.cudart().cudaProfilerStop()"
    )


def run_profile_delta(
    *,
    repo_root: Path = Path("."),
    rows: int = 32768,
    cols: int = 768,
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, Any]:
    """Capture pre-change vs post-change ncu counters (or record honest permission block) + timings."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for `make profile`.")

    t0 = time.perf_counter()
    ceilings = load_ceilings(repo_root)
    sha = current_git_sha(repo_root)
    today = datetime.now(UTC).strftime("%Y-%m-%d")
    gpu_name = torch.cuda.get_device_name(0)
    dname = "bf16" if dtype == torch.bfloat16 else "fp32"

    # Measure empirical timing across pre_change (2-pass) vs post_change (1-pass register-cached)
    x = torch.randn((rows, cols), device="cuda", dtype=dtype)
    w = torch.ones((cols,), device="cuda", dtype=dtype)
    samples, _ = benchmark_interleaved_cuda(
        {
            "pre_change_2pass": lambda: rmsnorm_triton_pre(x, w, 1e-6),
            "post_change_1pass": lambda: rmsnorm_triton(x, w, 1e-6),
            "torch.compile": lambda: rmsnorm_compile(x, w, 1e-6),
            "library": lambda: rmsnorm_library(x, w, 1e-6),
            "helion": lambda: rmsnorm_helion(x, w, 1e-6),
            "eager": lambda: rmsnorm_eager(x, w, 1e-6),
        },
        reps_per_session=100,
        sessions=3,
    )

    probe_specs: dict[str, tuple[str, str]] = {
        "pre_change_2pass": (
            "from fusebox.kernels.hotspot_triton import rmsnorm_triton_pre",
            "rmsnorm_triton_pre(x,w,1e-6)",
        ),
        "post_change_1pass": (
            "from fusebox.kernels.hotspot_triton import rmsnorm_triton",
            "rmsnorm_triton(x,w,1e-6)",
        ),
        "torch.compile": (
            "from fusebox.kernels.hotspot_compile import rmsnorm_compile",
            "rmsnorm_compile(x,w,1e-6)",
        ),
        "library": (
            "from fusebox.kernels.hotspot_eager import rmsnorm_library",
            "rmsnorm_library(x,w,1e-6)",
        ),
        "helion": (
            "from fusebox.kernels.hotspot_helion import rmsnorm_helion",
            "rmsnorm_helion(x,w,1e-6)",
        ),
    }
    ncu_outcomes: dict[str, NcCaptureOutcome] = {}
    for label, (imp, call) in probe_specs.items():
        snippet = _isolated_ncu_snippet(imp, call, rows, cols, dname)
        outcome = run_ncu_csv(
            [sys.executable, "-c", snippet],
            kernel_regex=None,
            launch_count=None,
            profile_from_start=False,
        )
        ncu_outcomes[label] = outcome
        if not outcome.ok and outcome.status == "blocked_ERR_NVGPUCTRPERM":
            for rem in set(probe_specs) - set(ncu_outcomes):
                ncu_outcomes[rem] = outcome
            break

    ncu_pre = ncu_outcomes["pre_change_2pass"]
    ncu_post = ncu_outcomes["post_change_1pass"]

    theory_post = analytical_rmsnorm("N23", rows=rows, cols=cols, dtype_name=dname)
    # Pre-change split 2-pass reads X twice, writes/reads rstd fp32, writes Y once
    elem_bytes = 2 if dtype in (torch.bfloat16, torch.float16) else 4
    pre_analytical_bytes = (3 * rows * cols + cols) * elem_bytes + 8 * rows
    theory_pre = AnalyticalWork(
        op_name="rmsnorm_pre",
        shape_id="N23_pre",
        dtype_name=dname,
        analytical_bytes=pre_analytical_bytes,
        analytical_flops=theory_post.analytical_flops,
    )

    summaries = {k: summarize_timings(v) for k, v in samples.items()}
    pre_ms = summaries["pre_change_2pass"].p50_ms
    post_ms = summaries["post_change_1pass"].p50_ms
    speedup = pre_ms / max(1e-9, post_ms)

    peak_bw = ceilings.empirical.dram_bw_gb_s or ceilings.datasheet.dram_bw_gb_s
    peak_tf = ceilings.empirical.bf16_tflops or ceilings.datasheet.bf16_tensor_tflops
    ridge_ai = (peak_tf * 1000.0) / max(1e-6, peak_bw)

    ncu_captured = bool(ncu_pre.ok and ncu_post.ok and ncu_pre.kernels and ncu_post.kernels)
    ncu_agg = {
        label: aggregate_ncu_metrics(out.kernels, name=label)
        for label, out in ncu_outcomes.items()
        if out.ok and out.kernels
    }

    delta_rows: list[dict[str, Any]] = []
    for label, s in summaries.items():
        bytes_est = (
            pre_analytical_bytes if label == "pre_change_2pass" else theory_post.analytical_bytes
        )
        ai = float(theory_post.analytical_flops) / max(1.0, float(bytes_est))
        gflops = float(theory_post.analytical_flops) / max(1e-9, s.p50_ms * 1e6)
        bw_gb_s = float(bytes_est) / max(1e-9, s.p50_ms * 1e6)
        agg = ncu_agg.get(label)
        row_entry: dict[str, Any] = {
            "variant": label,
            "p50_ms": round(s.p50_ms, 5),
            "cv": round(s.cv, 4),
            "analytical_bytes": bytes_est,
            "analytical_flops": theory_post.analytical_flops,
            "arithmetic_intensity": round(ai, 4),
            "effective_bw_gb_s": round(bw_gb_s, 2),
            "achieved_gflops": round(gflops, 2),
            "bottleneck": classify_bottleneck(
                ai, ridge_ai, 100.0 * bw_gb_s / peak_bw, 100.0 * gflops / (peak_tf * 1000.0)
            ),
        }
        if agg is not None:
            row_entry["ncu_dram_read_bytes"] = int(agg.dram_bytes_read)
            row_entry["ncu_dram_write_bytes"] = int(agg.dram_bytes_write)
            row_entry["ncu_dram_bytes"] = int(agg.total_dram_bytes)
            row_entry["ncu_l2_hit_pct"] = round(agg.l2_hit_rate_pct, 2)
            row_entry["ncu_occupancy_pct"] = round(agg.achieved_occupancy_pct, 2)
            row_entry["ncu_duration_us"] = round(agg.duration_ns / 1000.0, 2)
        delta_rows.append(row_entry)

    out_dir = repo_root / "results" / "roofline" / f"{today}-{sha}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Write ncu_delta.csv with hardware counters across all 5 GPU variants (or honest block)
    csv_lines = [
        "variant,shape,dtype,p50_ms,analytical_bytes,analytical_flops,effective_bw_gb_s,achieved_gflops,ncu_status,ncu_dram_read_bytes,ncu_dram_write_bytes,ncu_dram_bytes,ncu_l2_hit_pct,ncu_occupancy_pct,ncu_duration_us"
    ]
    for r in delta_rows:
        variant = r["variant"]
        agg = ncu_agg.get(variant)
        if agg is not None:
            work_ref = theory_pre if variant == "pre_change_2pass" else theory_post
            ok, ratio, _ = cross_check_analytical(agg, work_ref)
            status_str = (
                f"ncu_captured_ratio_{ratio:.2f}_ok_{ok}"
                if variant in {"pre_change_2pass", "post_change_1pass"}
                else "ncu_captured"
            )
            csv_lines.append(
                f"{variant},{rows}x{cols},{dname},{r['p50_ms']},{r['analytical_bytes']},"
                f"{r['analytical_flops']},{r['effective_bw_gb_s']},{r['achieved_gflops']},"
                f"{status_str},{int(agg.dram_bytes_read)},{int(agg.dram_bytes_write)},"
                f"{int(agg.total_dram_bytes)},{agg.l2_hit_rate_pct:.2f},"
                f"{agg.achieved_occupancy_pct:.2f},{agg.duration_ns / 1000.0:.2f}"
            )
        else:
            status_str = ncu_pre.status if variant in ncu_outcomes else "empirical_do_bench"
            csv_lines.append(
                f"{variant},{rows}x{cols},{dname},{r['p50_ms']},{r['analytical_bytes']},"
                f"{r['analytical_flops']},{r['effective_bw_gb_s']},{r['achieved_gflops']},"
                f"{status_str},,,,,,"
            )
    (out_dir / "ncu_delta.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")

    post_row = next(r for r in delta_rows if r["variant"] == "post_change_1pass")
    pre_row = next(r for r in delta_rows if r["variant"] == "pre_change_2pass")
    if ncu_captured:
        pre_agg = ncu_agg["pre_change_2pass"]
        post_agg = ncu_agg["post_change_1pass"]
        headline_summary = (
            f"2-pass to 1-pass reg-cached: {pre_ms:.4f} to {post_ms:.4f} ms ({speedup:.2f}x), "
            f"ncu DRAM read {pre_agg.dram_bytes_read / 1e6:.1f} to {post_agg.dram_bytes_read / 1e6:.1f} MB, "
            f"total {pre_agg.total_dram_bytes / 1e6:.1f} to {post_agg.total_dram_bytes / 1e6:.1f} MB "
            f"(ncu {pre_agg.duration_ns / 1e3:.1f} to {post_agg.duration_ns / 1e3:.1f} us)"
        )
    else:
        headline_summary = (
            f"2-pass to 1-pass reg-cached: {pre_ms:.4f} to {post_ms:.4f} ms ({speedup:.2f}x), "
            f"BW {pre_row['effective_bw_gb_s']:.1f} to {post_row['effective_bw_gb_s']:.1f} GB/s; "
            f"ncu={ncu_pre.status}"
        )

    summary = {
        "schema_version": "1.0.0",
        "date": today,
        "commit_sha": sha,
        "hardware": gpu_name,
        "shape": f"{rows}x{cols}",
        "dtype": dname,
        "ncu_captured": ncu_captured,
        "ncu_status": "ok" if ncu_captured else ncu_pre.status,
        "ncu_error": "" if ncu_captured else ncu_pre.error_message,
        "ncu_pre_kernels": [asdict(k) for k in ncu_pre.kernels],
        "ncu_post_kernels": [asdict(k) for k in ncu_post.kernels],
        "ncu_variants": {k: asdict(v) for k, v in ncu_agg.items()},
        "kernel_count": len(delta_rows),
        "pre_post_speedup": round(speedup, 3),
        "rows": delta_rows,
        "headline_summary": headline_summary,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "roofline_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def generate_roofline_figures(repo_root: Path = Path(".")) -> dict[str, Any]:
    """Generate <200 KB log-log roofline figures from latest roofline summary."""
    ceilings = load_ceilings(repo_root)
    peak_bw = ceilings.empirical.dram_bw_gb_s or ceilings.datasheet.dram_bw_gb_s
    peak_tf = ceilings.empirical.bf16_tflops or ceilings.datasheet.bf16_tensor_tflops

    roof_files = sorted(
        (repo_root / "results" / "roofline").rglob("roofline_summary.json"), reverse=True
    )
    if not roof_files:
        raise FileNotFoundError("No roofline_summary.json found; run `make profile` first.")

    summary = json.loads(roof_files[0].read_text(encoding="utf-8"))
    rows = summary["rows"]
    pre_row = next(r for r in rows if r["variant"] == "pre_change_2pass")
    post_row = next(r for r in rows if r["variant"] == "post_change_1pass")

    series_map = {
        "pre_change_2pass": "pre_change",
        "post_change_1pass": "post_change",
        "torch.compile": "torch.compile",
        "library": "cuda_cal",
        "helion": "helion",
        "eager": "eager",
    }
    points: list[RooflinePoint] = []
    for r in rows:
        arrow = (
            (post_row["arithmetic_intensity"], post_row["achieved_gflops"])
            if r["variant"] == "pre_change_2pass"
            else None
        )
        points.append(
            RooflinePoint(
                label=r["variant"],
                arithmetic_intensity=float(r["arithmetic_intensity"]),
                achieved_gflops=float(r["achieved_gflops"]),
                series=series_map.get(r["variant"], "eager"),
                arrow_to=arrow,
            )
        )

    out_fig = repo_root / "docs" / "figures" / "roofline_hotspot_delta.png"
    plot_roofline(
        out_path=out_fig,
        title=f"RMSNorm Pre/Post Optimization on RTX 3500 Ada ({summary['shape']} {summary['dtype']})",
        peak_bw_gb_s=peak_bw,
        peak_tflops=peak_tf,
        points=points,
    )
    return {
        "figure": out_fig.as_posix(),
        "size_bytes": out_fig.stat().st_size,
        "pre_ms": pre_row["p50_ms"],
        "post_ms": post_row["p50_ms"],
    }
