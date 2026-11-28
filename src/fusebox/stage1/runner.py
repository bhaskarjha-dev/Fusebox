"""Stage 1 runner: standalone Triton microbenchmarks (matmul, softmax, layernorm) + ScratchLM hotspot."""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from fusebox.bench.runner import benchmark_interleaved_cuda, build_shape_comparisons
from fusebox.check.cases import build_layernorm_cases, build_matmul_cases, build_softmax_cases
from fusebox.check.oracle import DTYPE_MAP, verify_dual_oracle
from fusebox.config import load_ceilings, load_grid, load_tolerances
from fusebox.evidence.compiler import current_git_sha
from fusebox.kernels.calibration_cuda_loader import softmax_cuda_cal
from fusebox.kernels.stage1_microbenchmarks import layernorm_triton, matmul_triton, softmax_triton
from fusebox.profile.hotspot import run_hotspot_profile
from fusebox.roofline.analytical import (
    analytical_layernorm,
    analytical_matmul,
    analytical_softmax,
)
from fusebox.roofline.ceilings import measure_empirical_ceilings, update_ceilings_toml
from fusebox.roofline.ncu import run_ncu_csv
from fusebox.roofline.plotter import RooflinePoint, plot_roofline


def _compile_fn(fn: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
    try:
        torch._dynamo.config.cache_size_limit = max(128, torch._dynamo.config.cache_size_limit)
        return torch.compile(fn)
    except Exception:
        return fn


def run_stage1_microbenchmarks(
    *,
    repo_root: Path = Path("."),
    reps_per_session: int = 100,
    sessions: int = 3,
    dtypes: tuple[str, ...] = ("fp32", "fp16", "bf16"),
) -> dict[str, Any]:
    """Run dual-oracle checks, 100x3 L2-flushed benchmarks, and ncu probes on Stage 1 kernels."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Stage 1 GPU microbenchmarks.")

    t0 = time.perf_counter()
    tols = load_tolerances(repo_root)
    grid = load_grid(repo_root)

    # 1. Empirical ceilings (Spike S3)
    ceilings_measured = measure_empirical_ceilings()
    update_ceilings_toml(ceilings_measured, repo_root)
    ceilings_cfg = load_ceilings(repo_root)

    matmul_cases = build_matmul_cases(grid)
    softmax_cases = build_softmax_cases(grid)
    layernorm_cases = build_layernorm_cases(grid)

    compiled_mm = _compile_fn(lambda a, b: torch.mm(a, b))
    compiled_sm = _compile_fn(lambda x: F.softmax(x.float(), dim=-1).to(x.dtype))
    compiled_ln = _compile_fn(lambda x, w, b, eps: F.layer_norm(x, (x.shape[-1],), w, b, eps=eps))

    correctness_rows: list[dict[str, Any]] = []
    bench_rows: list[dict[str, Any]] = []
    failures: list[str] = []

    # 2. Pre-timing dual-oracle correctness gate across all dtypes & shapes
    for dname in dtypes:
        dt = DTYPE_MAP[dname]

        for mc in matmul_cases:
            a, b = mc.make_inputs(dt, "cuda")
            for impl_name, fn in (
                ("torch.compile", lambda ta=a, tb=b: compiled_mm(ta, tb)),
                ("triton", lambda ta=a, tb=b: matmul_triton(ta, tb)),
            ):
                res = verify_dual_oracle(
                    case_id=mc.case_id,
                    op_name="matmul",
                    impl_name=impl_name,
                    dtype_name=dname,
                    candidate_fn=fn,
                    same_dtype_oracle_fn=lambda ta=a, tb=b: torch.mm(ta, tb),
                    fp64_oracle_fn=lambda ta=a, tb=b: torch.mm(ta.double(), tb.double()),
                    tolerances=tols,
                )
                correctness_rows.append(asdict(res))
                if not res.passed:
                    failures.append(f"{impl_name}:{mc.case_id}:{dname}:{res.error_message}")

        for sc in softmax_cases:
            x = sc.make_input(dt, "cuda")
            for impl_name, fn in (
                ("torch.compile", lambda tx=x: compiled_sm(tx)),
                ("triton", lambda tx=x: softmax_triton(tx)),
                ("cuda_cal", lambda tx=x: softmax_cuda_cal(tx)),
            ):
                res = verify_dual_oracle(
                    case_id=sc.case_id,
                    op_name="softmax",
                    impl_name=impl_name,
                    dtype_name=dname,
                    candidate_fn=fn,
                    same_dtype_oracle_fn=lambda tx=x: F.softmax(tx.float(), dim=-1).to(tx.dtype),
                    fp64_oracle_fn=lambda tx=x: F.softmax(tx.double(), dim=-1),
                    tolerances=tols,
                )
                correctness_rows.append(asdict(res))
                if not res.passed:
                    failures.append(f"{impl_name}:{sc.case_id}:{dname}:{res.error_message}")

        for lc in layernorm_cases:
            x, w, b = lc.make_inputs(dt, "cuda", with_bias=True)
            for impl_name, fn in (
                (
                    "torch.compile",
                    lambda tx=x, tw=w, tb=b, eps=lc.eps: compiled_ln(tx, tw, tb, eps),
                ),
                (
                    "triton",
                    lambda tx=x, tw=w, tb=b, eps=lc.eps: layernorm_triton(tx, tw, tb, eps=eps),
                ),
            ):
                res = verify_dual_oracle(
                    case_id=lc.case_id,
                    op_name="layernorm",
                    impl_name=impl_name,
                    dtype_name=dname,
                    candidate_fn=fn,
                    same_dtype_oracle_fn=lambda tx=x, tw=w, tb=b, c=lc.cols, eps=lc.eps: (
                        F.layer_norm(tx, (c,), tw, tb, eps=eps)
                    ),
                    fp64_oracle_fn=lambda tx=x, tw=w, tb=b, c=lc.cols, eps=lc.eps: F.layer_norm(
                        tx.double(),
                        (c,),
                        tw.double(),
                        tb.double() if tb is not None else None,
                        eps=eps,
                    ),
                    tolerances=tols,
                )
                correctness_rows.append(asdict(res))
                if not res.passed:
                    failures.append(f"{impl_name}:{lc.case_id}:{dname}:{res.error_message}")

    if failures:
        raise RuntimeError(
            f"Stage 1 correctness gate failed ({len(failures)} failures). First: {failures[0]}"
        )

    # 3. Interleaved 100x3 benchmarks on bf16 (native Ada dtype) + fp32 IEEE
    roofline_points: list[RooflinePoint] = []
    for dname in ("bf16", "fp32"):
        dt = DTYPE_MAP[dname]

        for mc in matmul_cases:
            a, b = mc.make_inputs(dt, "cuda")
            samples, cgs = benchmark_interleaved_cuda(
                {
                    "eager": lambda ta=a, tb=b: torch.mm(ta, tb),
                    "torch.compile": lambda ta=a, tb=b: compiled_mm(ta, tb),
                    "triton": lambda ta=a, tb=b: matmul_triton(ta, tb),
                },
                reps_per_session=reps_per_session,
                sessions=sessions,
                include_cudagraph=(mc.m <= 16),
            )
            rows = build_shape_comparisons(
                shape_id=mc.case_id,
                op_name="matmul",
                dtype_name=dname,
                samples_by_impl=samples,
                cudagraph_by_impl=cgs,
                reps_per_session=reps_per_session,
                sessions=sessions,
            )
            work = analytical_matmul(mc.case_id, mc.m, mc.n, mc.k, dname)
            for r in rows:
                gflops = work.analytical_flops / max(1e-9, r.summary.p50_ms * 1e6)
                bench_rows.append(
                    {
                        "shape_id": r.shape_id,
                        "op_name": r.op_name,
                        "impl_name": r.impl_name,
                        "dtype": r.dtype_name,
                        "p20_ms": round(r.summary.p20_ms, 5),
                        "p50_ms": round(r.summary.p50_ms, 5),
                        "p80_ms": round(r.summary.p80_ms, 5),
                        "cv": round(r.summary.cv, 4),
                        "unstable": r.summary.unstable,
                        "cudagraph_p50_ms": round(r.cudagraph_p50_ms, 5)
                        if r.cudagraph_p50_ms
                        else None,
                        "analytical_ai": round(work.arithmetic_intensity, 3),
                        "achieved_gflops": round(gflops, 2),
                        "vs_compile": asdict(r.vs_compile) if r.vs_compile else None,
                        "vs_library": asdict(r.vs_library) if r.vs_library else None,
                    }
                )
                if dname == "bf16" and mc.case_id == "M02":
                    roofline_points.append(
                        RooflinePoint(
                            f"mm {r.impl_name}",
                            work.arithmetic_intensity,
                            gflops,
                            "torch.compile"
                            if r.impl_name == "torch.compile"
                            else ("triton" if r.impl_name == "triton" else "eager"),
                        )
                    )

        for sc in softmax_cases:
            if sc.kind in {"extreme_scale", "causal_all_neg_inf"}:
                continue
            x = sc.make_input(dt, "cuda")
            samples, cgs = benchmark_interleaved_cuda(
                {
                    "eager": lambda tx=x: F.softmax(tx, dim=-1),
                    "torch.compile": lambda tx=x: compiled_sm(tx),
                    "triton": lambda tx=x: softmax_triton(tx),
                    "cuda_cal": lambda tx=x: softmax_cuda_cal(tx),
                },
                reps_per_session=reps_per_session,
                sessions=sessions,
                include_cudagraph=(sc.rows <= 16),
            )
            rows = build_shape_comparisons(
                shape_id=sc.case_id,
                op_name="softmax",
                dtype_name=dname,
                samples_by_impl=samples,
                cudagraph_by_impl=cgs,
                reps_per_session=reps_per_session,
                sessions=sessions,
            )
            work = analytical_softmax(sc.case_id, sc.rows, sc.cols, dname)
            for r in rows:
                gflops = work.analytical_flops / max(1e-9, r.summary.p50_ms * 1e6)
                bench_rows.append(
                    {
                        "shape_id": r.shape_id,
                        "op_name": r.op_name,
                        "impl_name": r.impl_name,
                        "dtype": r.dtype_name,
                        "p20_ms": round(r.summary.p20_ms, 5),
                        "p50_ms": round(r.summary.p50_ms, 5),
                        "p80_ms": round(r.summary.p80_ms, 5),
                        "cv": round(r.summary.cv, 4),
                        "unstable": r.summary.unstable,
                        "cudagraph_p50_ms": round(r.cudagraph_p50_ms, 5)
                        if r.cudagraph_p50_ms
                        else None,
                        "analytical_ai": round(work.arithmetic_intensity, 3),
                        "achieved_gflops": round(gflops, 2),
                        "vs_compile": asdict(r.vs_compile) if r.vs_compile else None,
                        "vs_library": asdict(r.vs_library) if r.vs_library else None,
                    }
                )
                if dname == "bf16" and sc.case_id == "S05":
                    roofline_points.append(
                        RooflinePoint(
                            f"sm {r.impl_name}",
                            work.arithmetic_intensity,
                            gflops,
                            "cuda_cal"
                            if r.impl_name == "cuda_cal"
                            else (
                                "torch.compile"
                                if r.impl_name == "torch.compile"
                                else ("triton" if r.impl_name == "triton" else "eager")
                            ),
                        )
                    )

        for lc in layernorm_cases:
            x, w, b = lc.make_inputs(dt, "cuda", with_bias=True)
            samples, cgs = benchmark_interleaved_cuda(
                {
                    "eager": lambda tx=x, tw=w, tb=b, c=lc.cols, eps=lc.eps: F.layer_norm(
                        tx, (c,), tw, tb, eps=eps
                    ),
                    "torch.compile": lambda tx=x, tw=w, tb=b, eps=lc.eps: compiled_ln(
                        tx, tw, tb, eps
                    ),
                    "triton": lambda tx=x, tw=w, tb=b, eps=lc.eps: layernorm_triton(
                        tx, tw, tb, eps=eps
                    ),
                },
                reps_per_session=reps_per_session,
                sessions=sessions,
                include_cudagraph=(lc.rows <= 16),
            )
            rows = build_shape_comparisons(
                shape_id=lc.case_id,
                op_name="layernorm",
                dtype_name=dname,
                samples_by_impl=samples,
                cudagraph_by_impl=cgs,
                reps_per_session=reps_per_session,
                sessions=sessions,
            )
            work = analytical_layernorm(lc.case_id, lc.rows, lc.cols, dname)
            for r in rows:
                gflops = work.analytical_flops / max(1e-9, r.summary.p50_ms * 1e6)
                bench_rows.append(
                    {
                        "shape_id": r.shape_id,
                        "op_name": r.op_name,
                        "impl_name": r.impl_name,
                        "dtype": r.dtype_name,
                        "p20_ms": round(r.summary.p20_ms, 5),
                        "p50_ms": round(r.summary.p50_ms, 5),
                        "p80_ms": round(r.summary.p80_ms, 5),
                        "cv": round(r.summary.cv, 4),
                        "unstable": r.summary.unstable,
                        "cudagraph_p50_ms": round(r.cudagraph_p50_ms, 5)
                        if r.cudagraph_p50_ms
                        else None,
                        "analytical_ai": round(work.arithmetic_intensity, 3),
                        "achieved_gflops": round(gflops, 2),
                        "vs_compile": asdict(r.vs_compile) if r.vs_compile else None,
                        "vs_library": asdict(r.vs_library) if r.vs_library else None,
                    }
                )
                if dname == "bf16" and lc.case_id == "L03":
                    roofline_points.append(
                        RooflinePoint(
                            f"ln {r.impl_name}",
                            work.arithmetic_intensity,
                            gflops,
                            "torch.compile"
                            if r.impl_name == "torch.compile"
                            else ("triton" if r.impl_name == "triton" else "eager"),
                        )
                    )

    # 4. Attempt isolated local ncu capture (warm + L2 flush outside profiler) for Stage 1 kernels
    def _stage1_snippet(import_stmt: str, setup_stmt: str, call_expr: str) -> str:
        return (
            f"import torch; {import_stmt}; {setup_stmt}; "
            f"l2=torch.empty(128*1024*1024//4,dtype=torch.int32,device='cuda'); "
            f"[{call_expr} for _ in range(2)]; l2.zero_(); torch.cuda.synchronize(); "
            f"torch.cuda.cudart().cudaProfilerStart(); {call_expr}; torch.cuda.synchronize(); "
            f"torch.cuda.cudart().cudaProfilerStop()"
        )

    ncu_probes: dict[str, Any] = {}
    probe_snippets = {
        "matmul": _stage1_snippet(
            "from fusebox.kernels.stage1_microbenchmarks import matmul_triton",
            "a=torch.randn(1024,768,device='cuda',dtype=torch.bfloat16); b=torch.randn(768,2048,device='cuda',dtype=torch.bfloat16)",
            "matmul_triton(a,b)",
        ),
        "softmax": _stage1_snippet(
            "from fusebox.kernels.stage1_microbenchmarks import softmax_triton",
            "x=torch.randn(2048,512,device='cuda',dtype=torch.bfloat16)",
            "softmax_triton(x)",
        ),
        "softmax_cuda_cal": _stage1_snippet(
            "from fusebox.kernels.calibration_cuda_loader import softmax_cuda_cal",
            "x=torch.randn(2048,512,device='cuda',dtype=torch.bfloat16)",
            "softmax_cuda_cal(x)",
        ),
        "layernorm": _stage1_snippet(
            "from fusebox.kernels.stage1_microbenchmarks import layernorm_triton",
            "x=torch.randn(2048,768,device='cuda',dtype=torch.bfloat16); w=torch.ones(768,device='cuda',dtype=torch.bfloat16); b=torch.zeros(768,device='cuda',dtype=torch.bfloat16)",
            "layernorm_triton(x,w,b)",
        ),
    }
    for op, snippet in probe_snippets.items():
        outcome = run_ncu_csv(
            [sys.executable, "-c", snippet],
            kernel_regex=None,
            launch_count=None,
            profile_from_start=False,
        )
        ncu_probes[op] = {
            "ok": outcome.ok,
            "status": outcome.status,
            "error_message": outcome.error_message,
            "kernels": [asdict(k) for k in outcome.kernels],
        }
        if not outcome.ok and outcome.status == "blocked_ERR_NVGPUCTRPERM":
            # Stop repeating identical blocked probe if host driver denies counters
            for rem in set(probe_snippets) - set(ncu_probes):
                ncu_probes[rem] = {
                    "ok": False,
                    "status": outcome.status,
                    "error_message": outcome.error_message,
                    "kernels": [],
                }
            break

    # 5. Profile ScratchLM hotspot
    hotspot = run_hotspot_profile(repo_root=repo_root)

    sha = current_git_sha(repo_root)
    today = datetime.now(UTC).strftime("%Y-%m-%d")
    out_dir = repo_root / "results" / "stage1" / f"{today}-{sha}"
    out_dir.mkdir(parents=True, exist_ok=True)

    fig_path = repo_root / "docs" / "figures" / "roofline_stage1_microbenchmarks.png"
    plot_roofline(
        out_path=fig_path,
        title="Stage 1 Microbenchmarks on RTX 3500 Ada 12 GB (BF16)",
        peak_bw_gb_s=ceilings_cfg.empirical.dram_bw_gb_s,
        peak_tflops=ceilings_cfg.empirical.bf16_tflops,
        points=roofline_points,
    )

    payload = {
        "schema_version": "1.0.0",
        "date": today,
        "commit_sha": sha,
        "ceilings": asdict(ceilings_measured),
        "correctness_total": len(correctness_rows),
        "correctness_passed": sum(1 for r in correctness_rows if r["passed"]),
        "bench_rows": bench_rows,
        "ncu_probes": ncu_probes,
        "hotspot_summary": hotspot["selected_hotspot"],
        "figure_path": fig_path.as_posix(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "microbenchmarks.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    return payload
