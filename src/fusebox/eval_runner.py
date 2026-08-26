"""Stage 3/4 evaluation runner: dual-oracle gate, 4-way benchmarks, agent arm, and ScratchLM e2e."""

from __future__ import annotations

import importlib
import json
import time
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import jsonschema
import torch
import torch.nn.functional as F

from fusebox.bench.runner import benchmark_interleaved_cuda, build_shape_comparisons
from fusebox.bench.stats import geometric_mean, percentile_bootstrap_ci
from fusebox.check.cases import (
    NormCase,
    SoftmaxCase,
    build_scratchlm_norm_cases,
    build_softmax_cases,
)
from fusebox.check.oracle import DTYPE_MAP, OracleCheckResult, verify_dual_oracle
from fusebox.config import (
    ToleranceConfig,
    config_fingerprint,
    load_grid,
    load_prices,
    load_tolerances,
)
from fusebox.e2e.throughput import measure_lm_throughput
from fusebox.evidence.compiler import current_git_sha
from fusebox.kernels.calibration_cuda_loader import softmax_cuda_cal
from fusebox.kernels.calibration_triton import softmax_triton
from fusebox.kernels.hotspot_compile import rmsnorm_compile
from fusebox.kernels.hotspot_eager import rmsnorm_eager, rmsnorm_library
from fusebox.kernels.hotspot_helion import rmsnorm_helion
from fusebox.kernels.hotspot_triton import rmsnorm_triton, rmsnorm_triton_pre
from fusebox.models.scratchlm_fixture import rmsnorm_ref


def _compute_ledger(repo_root: Path, gpu_name: str, elapsed_s: float) -> dict[str, Any]:
    prices = load_prices(repo_root)
    hw = prices["hardware"]["rtx_3500_ada_local"]
    gpu_hours = elapsed_s / 3600.0
    equiv_inr = round(gpu_hours * float(hw["list_price_equivalent_inr_per_hr"]), 4)
    return {
        "gpu_model": gpu_name,
        "gpu_hours": round(gpu_hours, 6),
        "list_price_equivalent_inr": equiv_inr,
        "cash_spent_inr": 0.0,
        "out_of_pocket_inr": 0.0,
        "rate_table_date": str(prices["as_of_date"]),
    }


def _validate_c2(repo_root: Path, payload: dict[str, Any]) -> None:
    schema = json.loads(
        (repo_root / "contracts" / "c2" / "run-results.schema.json").read_text(encoding="utf-8")
    )
    jsonschema.validate(instance=payload, schema=schema)


def _check_norm_suite(
    cases: list[NormCase],
    impls: dict[str, Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor]],
    tolerances: ToleranceConfig,
    dtypes: tuple[str, ...] = ("fp32", "fp16", "bf16"),
) -> list[OracleCheckResult]:
    results: list[OracleCheckResult] = []
    for dname in dtypes:
        dt = DTYPE_MAP[dname]
        for case in cases:
            x, w, _ = case.make_inputs(dt, "cuda", with_bias=False)
            for impl_name, fn in impls.items():
                res = verify_dual_oracle(
                    case_id=case.case_id,
                    op_name="rmsnorm",
                    impl_name=impl_name,
                    dtype_name=dname,
                    candidate_fn=lambda f=fn, tx=x, tw=w, eps=case.eps: f(tx, tw, eps),
                    same_dtype_oracle_fn=lambda tx=x, tw=w, eps=case.eps: rmsnorm_ref(tx, tw, eps),
                    fp64_oracle_fn=lambda tx=x, tw=w, eps=case.eps: rmsnorm_ref(
                        tx.double(), tw.double(), eps
                    ),
                    tolerances=tolerances,
                )
                results.append(res)
    return results


def _check_softmax_suite(
    cases: list[SoftmaxCase],
    impls: dict[str, Callable[[torch.Tensor], torch.Tensor]],
    tolerances: ToleranceConfig,
    dtypes: tuple[str, ...] = ("fp32", "fp16", "bf16"),
) -> list[OracleCheckResult]:
    results: list[OracleCheckResult] = []
    for dname in dtypes:
        dt = DTYPE_MAP[dname]
        for case in cases:
            x = case.make_input(dt, "cuda")
            for impl_name, fn in impls.items():
                res = verify_dual_oracle(
                    case_id=case.case_id,
                    op_name="softmax",
                    impl_name=impl_name,
                    dtype_name=dname,
                    candidate_fn=lambda f=fn, tx=x: f(tx),
                    same_dtype_oracle_fn=lambda tx=x: F.softmax(tx.float(), dim=-1).to(tx.dtype),
                    fp64_oracle_fn=lambda tx=x: F.softmax(tx.double(), dim=-1),
                    tolerances=tolerances,
                )
                results.append(res)
    return results


def _load_agent_callable(
    module_path: str,
) -> tuple[Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor] | None, str]:
    try:
        mod = importlib.import_module(module_path)
        fn = getattr(mod, "kernel_entry", None)
        if callable(fn):
            return fn, ""
        return None, "Missing callable `kernel_entry`"
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def run_full_eval(
    *,
    repo_root: Path = Path("."),
    reps_per_session: int = 100,
    sessions: int = 3,
) -> dict[str, Any]:
    """Run mandatory correctness gates, 4-way benchmarks, agent arm, and e2e ScratchLM throughput."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU (RTX 3500 Ada 12 GB) required for `make eval`.")

    t0 = time.perf_counter()
    tols = load_tolerances(repo_root)
    grid = load_grid(repo_root)
    fp = config_fingerprint(repo_root)
    sha = current_git_sha(repo_root)
    today = datetime.now(UTC).strftime("%Y-%m-%d")
    gpu_name = torch.cuda.get_device_name(0)

    norm_cases = build_scratchlm_norm_cases(grid)
    softmax_cases = build_softmax_cases(grid)

    # 1. Pre-timing correctness gate across all 4 hotspot ways + pre-opt + calibration CUDA C++
    compiled_sm = torch.compile(lambda x: F.softmax(x.float(), dim=-1).to(x.dtype))
    norm_impls: dict[str, Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor]] = {
        "eager": rmsnorm_eager,
        "library": rmsnorm_library,
        "torch.compile": rmsnorm_compile,
        "triton_pre": rmsnorm_triton_pre,
        "triton": rmsnorm_triton,
        "helion": rmsnorm_helion,
    }
    sm_impls: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
        "softmax_eager": lambda x: F.softmax(x.float(), dim=-1).to(x.dtype),
        "softmax_compile": compiled_sm,
        "softmax_triton": softmax_triton,
        "softmax_cuda_cal": softmax_cuda_cal,
    }

    norm_corr = _check_norm_suite(norm_cases, norm_impls, tols)
    sm_corr = _check_softmax_suite(softmax_cases, sm_impls, tols)
    all_core_corr = norm_corr + sm_corr

    # Evaluate agent arm variants without aborting core timing if agent_v0 has defects
    agent_v0_fn, agent_v0_err = _load_agent_callable("fusebox.kernels.agent_arm.generated_v0")
    agent_post_fn, _ = _load_agent_callable("fusebox.kernels.agent_arm.post_analysis")
    if agent_v0_fn is not None:
        agent_corr_v0 = _check_norm_suite(norm_cases, {"agent_v0": agent_v0_fn}, tols)
    else:
        agent_corr_v0 = [
            OracleCheckResult(
                case_id=c.case_id,
                op_name="rmsnorm",
                impl_name="agent_v0",
                dtype_name=dname,
                passed=False,
                same_dtype_ok=False,
                fp64_bound_ok=False,
                nan_parity_ok=False,
                max_abs_err_vs_fp64=float("inf"),
                torch_abs_err_vs_fp64=0.0,
                allowed_fp64_bound=0.0,
                max_abs_diff_same_dtype=float("inf"),
                error_message=agent_v0_err,
            )
            for dname in ("fp32", "fp16", "bf16")
            for c in norm_cases
        ]
    agent_corr_post = (
        _check_norm_suite(norm_cases, {"agent_post_analysis": agent_post_fn}, tols)
        if agent_post_fn
        else []
    )

    core_failures = [r for r in all_core_corr if not r.passed]
    if core_failures:
        first = core_failures[0]
        raise RuntimeError(
            f"Pre-timing correctness gate failed ({len(core_failures)}/{len(all_core_corr)}). "
            f"First failure: {first.impl_name} {first.case_id} ({first.dtype_name}): {first.error_message}"
        )

    # Save C2 correctness results (summary in results.json, per-case details split under 200 KB)
    corr_all = all_core_corr + agent_corr_post
    corr_passed = sum(1 for r in corr_all if r.passed)
    core_passed = sum(1 for r in all_core_corr if r.passed)
    corr_dir = repo_root / "results" / "correctness" / f"{today}-{sha}"
    corr_dir.mkdir(parents=True, exist_ok=True)
    for op_tag in ("rmsnorm", "softmax"):
        op_rows = [r for r in corr_all if r.op_name == op_tag]
        lines = []
        for r in op_rows:
            rec = asdict(r)
            if not rec["error_message"]:
                rec.pop("error_message", None)
            lines.append(json.dumps(rec))
        (corr_dir / f"samples_{op_tag}.jsonl").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )
    grouped_corr: dict[tuple[str, str, str], list[OracleCheckResult]] = {}
    for r in corr_all:
        grouped_corr.setdefault((r.op_name, r.impl_name, r.dtype_name), []).append(r)
    corr_summary_rows = [
        {
            "op_name": op,
            "impl_name": impl,
            "dtype": dt,
            "passed": sum(1 for x in items if x.passed),
            "total": len(items),
            "worst_fp64_err": max(x.max_abs_err_vs_fp64 for x in items),
            "worst_torch_fp64_err": max(x.torch_abs_err_vs_fp64 for x in items),
            "max_allowed_bound": max(x.allowed_fp64_bound for x in items),
        }
        for (op, impl, dt), items in sorted(grouped_corr.items())
    ]
    corr_payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "suite": "correctness_dual_oracle",
        "suite_kind": "offline",
        "dataset_version": grid.schema_version,
        "dataset_sha256": fp["bundle_sha256"],
        "commit_sha": sha,
        "timestamp": datetime.now(UTC).isoformat(),
        "inspect_version": "n/a-kernel-suite",
        "holdout_version": "standalone-1.0.0",
        "environment": {"gpu_name": gpu_name, "torch_version": torch.__version__},
        "compute": _compute_ledger(repo_root, gpu_name, time.perf_counter() - t0),
        "metrics": [
            {
                "name": "core_dual_oracle_pass_rate",
                "role": "gated",
                "value": float(core_passed) / max(1, len(all_core_corr)),
                "ci_low": 1.0,
                "ci_high": 1.0,
                "ci_method": "exact",
                "resamples": 0,
                "n": len(all_core_corr),
            }
        ],
        "run_config": {
            "mode": "cuda",
            "config_fingerprint": fp,
            "samples_files": ["samples_rmsnorm.jsonl", "samples_softmax.jsonl"],
            "summary": {
                "core_passed": core_passed,
                "core_total": len(all_core_corr),
                "passed": corr_passed,
                "total": len(corr_all),
            },
            "grouped_summary": corr_summary_rows,
        },
    }
    _validate_c2(repo_root, corr_payload)
    (corr_dir / "results.json").write_text(
        json.dumps(corr_payload, indent=2) + "\n", encoding="utf-8"
    )

    # 2. 4-Way RMSNorm + Calibration Softmax Benchmarks (100 reps x 3 sessions + L2 flush)
    bench_shape_ids = {
        "N01",
        "N02",
        "N04",
        "N06",
        "N08",
        "N09",
        "N10",
        "N11",
        "N12",
        "N14",
        "N15",
        "N16",
        "N17",
        "N21",
        "N23",
    }
    bench_norm_cases = [c for c in norm_cases if c.case_id in bench_shape_ids]
    bench_rows: list[dict[str, Any]] = []
    triton_vs_compile_ratios: list[float] = []
    helion_vs_compile_ratios: list[float] = []
    all_vs_compile_ratios: list[float] = []

    for dname in ("bf16", "fp32"):
        dt = DTYPE_MAP[dname]
        for case in bench_norm_cases:
            x, w, _ = case.make_inputs(dt, "cuda", with_bias=False)
            callables: dict[str, Callable[[], object]] = {
                "eager": lambda tx=x, tw=w, eps=case.eps: rmsnorm_eager(tx, tw, eps),
                "library": lambda tx=x, tw=w, eps=case.eps: rmsnorm_library(tx, tw, eps),
                "torch.compile": lambda tx=x, tw=w, eps=case.eps: rmsnorm_compile(tx, tw, eps),
                "triton_pre": lambda tx=x, tw=w, eps=case.eps: rmsnorm_triton_pre(tx, tw, eps),
                "triton": lambda tx=x, tw=w, eps=case.eps: rmsnorm_triton(tx, tw, eps),
                "helion": lambda tx=x, tw=w, eps=case.eps: rmsnorm_helion(tx, tw, eps),
            }
            samples, cgs = benchmark_interleaved_cuda(
                callables,
                reps_per_session=reps_per_session,
                sessions=sessions,
                include_cudagraph=(case.rows <= 16),
            )
            rows = build_shape_comparisons(
                shape_id=case.case_id,
                op_name="rmsnorm",
                dtype_name=dname,
                samples_by_impl=samples,
                cudagraph_by_impl=cgs,
                compile_baseline="torch.compile",
                library_baseline="library",
                reps_per_session=reps_per_session,
                sessions=sessions,
            )
            for r in rows:
                vc = asdict(r.vs_compile) if r.vs_compile else None
                vl = asdict(r.vs_library) if r.vs_library else None
                bench_rows.append(
                    {
                        "shape_id": r.shape_id,
                        "rows": case.rows,
                        "cols": case.cols,
                        "tag": case.tag,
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
                        "vs_compile": vc,
                        "vs_library": vl,
                    }
                )
                if dname == "bf16" and r.vs_compile is not None:
                    if r.impl_name == "triton":
                        triton_vs_compile_ratios.append(r.vs_compile.ratio_p50)
                        all_vs_compile_ratios.append(r.vs_compile.ratio_p50)
                    elif r.impl_name == "helion":
                        helion_vs_compile_ratios.append(r.vs_compile.ratio_p50)
                        all_vs_compile_ratios.append(r.vs_compile.ratio_p50)

        # Calibration softmax comparison (Triton vs CUDA C++ vs torch.compile vs ATen)
        for sc in [c for c in softmax_cases if c.case_id in {"S05", "S06", "S07"}]:
            sx = sc.make_input(dt, "cuda")
            samples, cgs = benchmark_interleaved_cuda(
                {
                    "library": lambda tx=sx: F.softmax(tx, dim=-1),
                    "torch.compile": lambda tx=sx: compiled_sm(tx),
                    "triton": lambda tx=sx: softmax_triton(tx),
                    "cuda_cal": lambda tx=sx: softmax_cuda_cal(tx),
                },
                reps_per_session=reps_per_session,
                sessions=sessions,
            )
            rows = build_shape_comparisons(
                shape_id=sc.case_id,
                op_name="softmax_cal",
                dtype_name=dname,
                samples_by_impl=samples,
                cudagraph_by_impl=cgs,
                compile_baseline="torch.compile",
                library_baseline="library",
                reps_per_session=reps_per_session,
                sessions=sessions,
            )
            for r in rows:
                bench_rows.append(
                    {
                        "shape_id": r.shape_id,
                        "rows": sc.rows,
                        "cols": sc.cols,
                        "tag": sc.kind,
                        "op_name": r.op_name,
                        "impl_name": r.impl_name,
                        "dtype": r.dtype_name,
                        "p20_ms": round(r.summary.p20_ms, 5),
                        "p50_ms": round(r.summary.p50_ms, 5),
                        "p80_ms": round(r.summary.p80_ms, 5),
                        "cv": round(r.summary.cv, 4),
                        "unstable": r.summary.unstable,
                        "cudagraph_p50_ms": None,
                        "vs_compile": asdict(r.vs_compile) if r.vs_compile else None,
                        "vs_library": asdict(r.vs_library) if r.vs_library else None,
                    }
                )

    triton_geo = geometric_mean(triton_vs_compile_ratios)
    helion_geo = geometric_mean(helion_vs_compile_ratios)
    ci_lo, ci_hi = percentile_bootstrap_ci(triton_vs_compile_ratios)
    bench_dir = repo_root / "results" / "bench" / f"{today}-{sha}"
    bench_dir.mkdir(parents=True, exist_ok=True)
    (bench_dir / "bench_rows.jsonl").write_text(
        "\n".join(json.dumps(r) for r in bench_rows) + "\n", encoding="utf-8"
    )
    compact_rows = [
        {
            "shape_id": r["shape_id"],
            "rows": r["rows"],
            "cols": r["cols"],
            "op_name": r["op_name"],
            "impl_name": r["impl_name"],
            "dtype": r["dtype"],
            "p50_ms": r["p50_ms"],
            "cv": r["cv"],
            "unstable": r["unstable"],
            "cg_ms": r["cudagraph_p50_ms"],
            "vs_compile_ratio": (
                round(r["vs_compile"]["ratio_p50"], 3) if r["vs_compile"] else None
            ),
            "vs_compile_verdict": r["vs_compile"]["verdict"] if r["vs_compile"] else None,
            "vs_lib_ratio": round(r["vs_library"]["ratio_p50"], 3) if r["vs_library"] else None,
            "vs_lib_verdict": r["vs_library"]["verdict"] if r["vs_library"] else None,
        }
        for r in bench_rows
    ]
    bench_payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "suite": "rmsnorm_4way_and_softmax_cal",
        "suite_kind": "offline",
        "dataset_version": grid.schema_version,
        "dataset_sha256": fp["bundle_sha256"],
        "commit_sha": sha,
        "timestamp": datetime.now(UTC).isoformat(),
        "inspect_version": "n/a-kernel-suite",
        "holdout_version": "standalone-1.0.0",
        "environment": {"gpu_name": gpu_name, "torch_version": torch.__version__},
        "compute": _compute_ledger(repo_root, gpu_name, time.perf_counter() - t0),
        "metrics": [
            {
                "name": "triton_vs_compile_geomean_bf16",
                "role": "gated",
                "value": round(triton_geo, 4),
                "ci_low": round(ci_lo, 4),
                "ci_high": round(ci_hi, 4),
                "ci_method": "percentile_bootstrap",
                "resamples": 10000,
                "n": len(triton_vs_compile_ratios),
            },
            {
                "name": "helion_vs_compile_geomean_bf16",
                "role": "warn",
                "value": round(helion_geo, 4),
                "ci_low": round(percentile_bootstrap_ci(helion_vs_compile_ratios)[0], 4),
                "ci_high": round(percentile_bootstrap_ci(helion_vs_compile_ratios)[1], 4),
                "ci_method": "percentile_bootstrap",
                "resamples": 10000,
                "n": len(helion_vs_compile_ratios),
            },
        ],
        "run_config": {
            "mode": "cuda",
            "reps_per_session": reps_per_session,
            "sessions": sessions,
            "shape_count": len(bench_norm_cases) + 3,
            "rows_file": "bench_rows.jsonl",
            "headline": {
                "triton_vs_compile_geomean": round(triton_geo, 3),
                "helion_vs_compile_geomean": round(helion_geo, 3),
                "min_ratio": round(min(all_vs_compile_ratios or [0.0]), 3),
                "max_ratio": round(max(all_vs_compile_ratios or [0.0]), 3),
                "ci_low": round(ci_lo, 3),
                "ci_high": round(ci_hi, 3),
            },
            "rows": compact_rows,
        },
    }
    _validate_c2(repo_root, bench_payload)
    (bench_dir / "results.json").write_text(
        json.dumps(bench_payload, indent=2) + "\n", encoding="utf-8"
    )

    # 3. Coding-Agent Arm Evaluation
    agent_bench_rows: list[dict[str, Any]] = []
    agent_v0_pass = sum(1 for r in agent_corr_v0 if r.passed)
    agent_post_pass = sum(1 for r in agent_corr_post if r.passed)
    v0_ratios_vs_compile: list[float] = []
    post_ratios_vs_compile: list[float] = []

    for case in [c for c in norm_cases if c.case_id in {"N06", "N09", "N11", "N12", "N15"}]:
        x, w, _ = case.make_inputs(torch.bfloat16, "cuda", with_bias=False)
        arm_callables: dict[str, Callable[[], object]] = {
            "library": lambda tx=x, tw=w, eps=case.eps: rmsnorm_library(tx, tw, eps),
            "torch.compile": lambda tx=x, tw=w, eps=case.eps: rmsnorm_compile(tx, tw, eps),
        }
        v0_ok_on_shape = any(
            r.case_id == case.case_id and r.dtype_name == "bf16" and r.passed for r in agent_corr_v0
        )
        post_ok_on_shape = any(
            r.case_id == case.case_id and r.dtype_name == "bf16" and r.passed
            for r in agent_corr_post
        )
        if agent_v0_fn and v0_ok_on_shape:
            arm_callables["agent_v0"] = lambda tx=x, tw=w, eps=case.eps, f=agent_v0_fn: f(
                tx, tw, eps
            )
        if agent_post_fn and post_ok_on_shape:
            arm_callables["agent_post_analysis"] = (
                lambda tx=x, tw=w, eps=case.eps, f=agent_post_fn: f(tx, tw, eps)
            )
        samples, cgs = benchmark_interleaved_cuda(
            arm_callables, reps_per_session=reps_per_session, sessions=sessions
        )
        rows = build_shape_comparisons(
            shape_id=case.case_id,
            op_name="rmsnorm_agent_arm",
            dtype_name="bf16",
            samples_by_impl=samples,
            cudagraph_by_impl=cgs,
            compile_baseline="torch.compile",
            library_baseline="library",
            reps_per_session=reps_per_session,
            sessions=sessions,
        )
        for r in rows:
            if r.impl_name == "agent_v0" and r.vs_compile:
                v0_ratios_vs_compile.append(r.vs_compile.ratio_p50)
            if r.impl_name == "agent_post_analysis" and r.vs_compile:
                post_ratios_vs_compile.append(r.vs_compile.ratio_p50)
            agent_bench_rows.append(
                {
                    "shape_id": r.shape_id,
                    "impl_name": r.impl_name,
                    "p50_ms": round(r.summary.p50_ms, 5),
                    "cv": round(r.summary.cv, 4),
                    "vs_compile": asdict(r.vs_compile) if r.vs_compile else None,
                    "vs_library": asdict(r.vs_library) if r.vs_library else None,
                }
            )

    agent_meta_path = repo_root / "results" / "agent" / "agent_prompt_response.json"
    agent_model_id = "gemma4:e4b"
    if agent_meta_path.exists():
        agent_meta = json.loads(agent_meta_path.read_text(encoding="utf-8"))
        agent_model_id = str(agent_meta.get("model_id", agent_model_id))

    v0_geo = geometric_mean(v0_ratios_vs_compile)
    post_geo = geometric_mean(post_ratios_vs_compile)
    agent_dir = repo_root / "results" / "agent" / f"{today}-{sha}"
    agent_dir.mkdir(parents=True, exist_ok=True)
    agent_headline = (
        f"v0 {agent_v0_pass}/{len(agent_corr_v0)} pass ({v0_geo:.2f}x compile); "
        f"post {agent_post_pass}/{len(agent_corr_post)} pass ({post_geo:.2f}x compile)"
    )
    agent_payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "suite": "agent_arm_rmsnorm",
        "suite_kind": "agent",
        "dataset_version": grid.schema_version,
        "dataset_sha256": fp["bundle_sha256"],
        "commit_sha": sha,
        "timestamp": datetime.now(UTC).isoformat(),
        "inspect_version": "n/a-kernel-suite",
        "holdout_version": "standalone-1.0.0",
        "environment": {"gpu_name": gpu_name, "agent_model": agent_model_id},
        "compute": _compute_ledger(repo_root, gpu_name, time.perf_counter() - t0),
        "metrics": [
            {
                "name": "agent_v0_pass_rate",
                "role": "warn",
                "value": float(agent_v0_pass) / max(1, len(agent_corr_v0)),
                "ci_low": 0.0,
                "ci_high": 1.0,
                "ci_method": "exact",
                "resamples": 0,
                "n": max(1, len(agent_corr_v0)),
            },
            {
                "name": "agent_post_analysis_pass_rate",
                "role": "gated",
                "value": float(agent_post_pass) / max(1, len(agent_corr_post)),
                "ci_low": 0.0,
                "ci_high": 1.0,
                "ci_method": "exact",
                "resamples": 0,
                "n": max(1, len(agent_corr_post)),
            },
        ],
        "run_config": {
            "mode": "cuda",
            "model_id": agent_model_id,
            "total_cases": len(agent_corr_v0),
            "v0_passed": agent_v0_pass,
            "v0_failures": [asdict(r) for r in agent_corr_v0 if not r.passed][:10],
            "post_passed": agent_post_pass,
            "v0_vs_compile_geomean": round(v0_geo, 3),
            "post_vs_compile_geomean": round(post_geo, 3),
            "headline_summary": agent_headline,
            "bench_rows": agent_bench_rows,
        },
    }
    _validate_c2(repo_root, agent_payload)
    (agent_dir / "results.json").write_text(
        json.dumps(agent_payload, indent=2) + "\n", encoding="utf-8"
    )

    # 4. End-to-End ScratchLM tok/s with vs without fused Triton RMSNorm
    hotspot_files = sorted((repo_root / "results" / "hotspot").rglob("profile.json"), reverse=True)
    hotspot_frac = 0.3393
    if hotspot_files:
        hdata = json.loads(hotspot_files[0].read_text(encoding="utf-8"))
        hotspot_frac = float(hdata["selected_hotspot"]["share_pct"]) / 100.0

    # Compute microbenchmark speedup of Triton vs eager RMSNorm on decode shape N02 (4x768)
    n02_eager = [
        r["p50_ms"]
        for r in bench_rows
        if r["shape_id"] == "N02" and r["dtype"] == "bf16" and r["impl_name"] == "eager"
    ]
    n02_triton = [
        r["p50_ms"]
        for r in bench_rows
        if r["shape_id"] == "N02" and r["dtype"] == "bf16" and r["impl_name"] == "triton"
    ]
    micro_speedup = (n02_eager[0] / n02_triton[0]) if n02_eager and n02_triton else 1.0

    def _tuned_norm_adapter(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
        orig_shape = x.shape
        out = rmsnorm_triton(x.reshape(-1, orig_shape[-1]), w, eps)
        return out.reshape(orig_shape)

    e2e_payload = measure_lm_throughput(
        repo_root=repo_root,
        tuned_norm_fn=_tuned_norm_adapter,
        hotspot_fraction=hotspot_frac,
        micro_speedup=micro_speedup,
    )

    return {
        "correctness": corr_payload["run_config"]["summary"],
        "bench_headline": bench_payload["run_config"]["headline"],
        "agent_headline": agent_headline,
        "e2e_headline": e2e_payload["run_config"]["headline_summary"],
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
