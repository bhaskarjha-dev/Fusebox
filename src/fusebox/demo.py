"""Offline CPU demo runner for CI and reviewer verification."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from fusebox.check.cases import build_layernorm_cases, build_softmax_cases
from fusebox.check.oracle import verify_dual_oracle
from fusebox.config import load_ceilings, load_grid, load_tolerances
from fusebox.roofline.analytical import analytical_layernorm, analytical_matmul, analytical_softmax
from fusebox.roofline.ncu import cross_check_analytical, parse_ncu_csv
from fusebox.roofline.plotter import RooflinePoint, plot_roofline

DEMO_NCU_CSV = """"ID","Process ID","Process Name","Host Name","Kernel Name","Context","Stream","Metric Name","Metric Unit","Metric Value"
"0","100","python","ci","softmax_triton_pre","1","7","dram__bytes_read.sum","byte","2097152"
"0","100","python","ci","softmax_triton_pre","1","7","dram__bytes_write.sum","byte","2097152"
"0","100","python","ci","softmax_triton_pre","1","7","lts__t_sector_hit_rate.pct","%","42.0"
"0","100","python","ci","softmax_triton_pre","1","7","sm__warps_active.avg.pct_of_peak_sustained_active","%","58.0"
"0","100","python","ci","softmax_triton_pre","1","7","smsp__sass_thread_inst_executed_op_fadd_pred_on.sum","inst","2097152"
"0","100","python","ci","softmax_triton_pre","1","7","smsp__sass_thread_inst_executed_op_fmul_pred_on.sum","inst","2097152"
"0","100","python","ci","softmax_triton_pre","1","7","smsp__sass_thread_inst_executed_op_ffma_pred_on.sum","inst","1048576"
"0","100","python","ci","softmax_triton_pre","1","7","gpu__time_duration.sum","us","22.0"
"1","100","python","ci","softmax_triton_post","1","7","dram__bytes_read.sum","byte","2097152"
"1","100","python","ci","softmax_triton_post","1","7","dram__bytes_write.sum","byte","2097152"
"1","100","python","ci","softmax_triton_post","1","7","lts__t_sector_hit_rate.pct","%","68.0"
"1","100","python","ci","softmax_triton_post","1","7","sm__warps_active.avg.pct_of_peak_sustained_active","%","81.0"
"1","100","python","ci","softmax_triton_post","1","7","smsp__sass_thread_inst_executed_op_fadd_pred_on.sum","inst","2097152"
"1","100","python","ci","softmax_triton_post","1","7","smsp__sass_thread_inst_executed_op_fmul_pred_on.sum","inst","2097152"
"1","100","python","ci","softmax_triton_post","1","7","smsp__sass_thread_inst_executed_op_ffma_pred_on.sum","inst","1048576"
"1","100","python","ci","softmax_triton_post","1","7","gpu__time_duration.sum","us","14.8"
"""


def run_offline_demo(repo_root: Path = Path(".")) -> dict[str, Any]:
    """Execute offline correctness checks, analytical roofline checks, and demo figure output."""
    tols = load_tolerances(repo_root)
    grid = load_grid(repo_root)
    ceilings = load_ceilings(repo_root)

    sm_cases = build_softmax_cases(grid)[:4]
    ln_cases = build_layernorm_cases(grid)[:3]
    checks_passed = 0
    checks_total = 0

    use_triton_interp = sys.platform.startswith("linux") and os.getenv("TRITON_INTERPRET") == "1"
    if use_triton_interp:
        from fusebox.kernels.stage1_microbenchmarks import layernorm_triton, softmax_triton
    else:
        softmax_triton = None
        layernorm_triton = None

    for c in sm_cases:
        x = c.make_input(torch.float32, "cpu")
        cand = (
            (lambda t=x: softmax_triton(t))
            if softmax_triton is not None
            else (lambda t=x: F.softmax(t, dim=-1))
        )
        res = verify_dual_oracle(
            case_id=c.case_id,
            op_name="softmax",
            impl_name="triton_interpret" if use_triton_interp else "torch_ref",
            dtype_name="fp32",
            candidate_fn=cand,
            same_dtype_oracle_fn=lambda t=x: F.softmax(t, dim=-1),
            fp64_oracle_fn=lambda t=x: F.softmax(t.double(), dim=-1),
            tolerances=tols,
        )
        checks_total += 1
        if res.passed:
            checks_passed += 1

    for c in ln_cases:
        x, w, b = c.make_inputs(torch.float32, "cpu", with_bias=True)
        cand = (
            (lambda tx=x, tw=w, tb=b, eps=c.eps: layernorm_triton(tx, tw, tb, eps=eps))
            if layernorm_triton is not None
            else (
                lambda tx=x, tw=w, tb=b, cols=c.cols, eps=c.eps: F.layer_norm(
                    tx, (cols,), tw, tb, eps=eps
                )
            )
        )
        res = verify_dual_oracle(
            case_id=c.case_id,
            op_name="layernorm",
            impl_name="triton_interpret" if use_triton_interp else "torch_ref",
            dtype_name="fp32",
            candidate_fn=cand,
            same_dtype_oracle_fn=lambda tx=x, tw=w, tb=b, cols=c.cols, eps=c.eps: F.layer_norm(
                tx, (cols,), tw, tb, eps=eps
            ),
            fp64_oracle_fn=lambda tx=x, tw=w, tb=b, cols=c.cols, eps=c.eps: F.layer_norm(
                tx.double(), (cols,), tw.double(), tb.double() if tb is not None else None, eps=eps
            ),
            tolerances=tols,
        )
        checks_total += 1
        if res.passed:
            checks_passed += 1

    # Demo roofline figure from parsed ncu fixture + analytical bounds
    kernels = parse_ncu_csv(DEMO_NCU_CSV)
    sm_theory = analytical_softmax("S05", 2048, 512, "bf16")
    ln_theory = analytical_layernorm("L02", 512, 768, "bf16")
    mm_theory = analytical_matmul("M02", 1024, 2048, 768, "bf16")
    ok_pre, ratio_pre, _ = cross_check_analytical(kernels[0], sm_theory)
    ok_post, ratio_post, _ = cross_check_analytical(kernels[1], sm_theory)

    peak_bw = ceilings.empirical.dram_bw_gb_s or ceilings.datasheet.dram_bw_gb_s
    peak_tf = ceilings.empirical.bf16_tflops or ceilings.datasheet.bf16_tensor_tflops

    demo_dir = repo_root / "results" / "demo"
    demo_dir.mkdir(parents=True, exist_ok=True)
    fig_path = demo_dir / "roofline_demo.png"
    points = [
        RooflinePoint(
            "softmax pre",
            sm_theory.arithmetic_intensity,
            kernels[0].achieved_gflops,
            "pre_change",
            arrow_to=(sm_theory.arithmetic_intensity, kernels[1].achieved_gflops),
        ),
        RooflinePoint(
            "softmax post",
            sm_theory.arithmetic_intensity,
            kernels[1].achieved_gflops,
            "post_change",
        ),
        RooflinePoint(
            "layernorm (model)",
            ln_theory.arithmetic_intensity,
            ln_theory.arithmetic_intensity * peak_bw * 0.72,
            "triton",
        ),
        RooflinePoint(
            "matmul (model)",
            mm_theory.arithmetic_intensity,
            peak_tf * 1000.0 * 0.76,
            "torch.compile",
        ),
    ]
    plot_roofline(
        out_path=fig_path,
        title="Fusebox Offline Demo Roofline (RTX 3500 Ada Fixture)",
        peak_bw_gb_s=peak_bw,
        peak_tflops=peak_tf,
        points=points,
    )

    summary = {
        "mode": "offline_demo",
        "triton_interpret_active": use_triton_interp,
        "checks_passed": checks_passed,
        "checks_total": checks_total,
        "ncu_fixture_pre_ok": ok_pre,
        "ncu_fixture_pre_ratio": round(ratio_pre, 3),
        "ncu_fixture_post_ok": ok_post,
        "ncu_fixture_post_ratio": round(ratio_post, 3),
        "demo_figure": fig_path.as_posix(),
    }
    (demo_dir / "demo_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary
