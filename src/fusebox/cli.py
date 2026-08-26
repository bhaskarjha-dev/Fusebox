"""Fusebox CLI entry point."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console

from fusebox.config import config_fingerprint, load_ceilings, load_grid
from fusebox.demo import run_offline_demo
from fusebox.eval_runner import run_full_eval
from fusebox.evidence.compiler import write_or_verify_evidence
from fusebox.profile.hotspot import run_hotspot_profile
from fusebox.roofline.profiler import generate_roofline_figures, run_profile_delta
from fusebox.stage1.runner import run_stage1_microbenchmarks

app = typer.Typer(
    name="fusebox",
    help="Local GPU kernel analysis, dual-oracle verification, and Nsight Compute rooflines.",
    no_args_is_help=True,
)
console = Console()


@app.command("info")
def info_cmd() -> None:
    """Show active Fusebox configuration and fingerprint."""
    root = Path(".")
    grid = load_grid(root)
    ceilings = load_ceilings(root)
    fp = config_fingerprint(root)
    console.print(f"[bold]GPU:[/bold] {ceilings.gpu.name} (SM {ceilings.gpu.compute_capability})")
    console.print(f"[bold]Hotspot:[/bold] {grid.hotspot_operator} (locked={grid.hotspot_locked})")
    console.print(f"[bold]Config Bundle SHA256:[/bold] {fp['bundle_sha256'][:16]}")


@app.command("demo")
def demo_cmd() -> None:
    """Run offline verification demo, analytical checks, and demo roofline PNG."""
    summary = run_offline_demo(Path("."))
    console.print_json(json.dumps(summary))


@app.command("stage1")
def stage1_cmd(
    reps: int = typer.Option(100, "--reps", help="Benchmark reps per interleaved session"),
    sessions: int = typer.Option(3, "--sessions", help="Number of interleaved sessions"),
) -> None:
    """Run Stage 1 standalone Triton microbenchmarks (matmul, softmax, layernorm) + hotspot profile."""
    res = run_stage1_microbenchmarks(repo_root=Path("."), reps_per_session=reps, sessions=sessions)
    console.print_json(
        json.dumps(
            {
                "ceilings": res["ceilings"],
                "correctness": f"{res['correctness_passed']}/{res['correctness_total']}",
                "hotspot": res["hotspot_summary"],
                "ncu_status": {k: v["status"] for k, v in res["ncu_probes"].items()},
                "figure_path": res["figure_path"],
                "elapsed_s": res["elapsed_s"],
            }
        )
    )


@app.command("hot-spot")
def hotspot_cmd() -> None:
    """Profile ScratchLM fixture on local GPU to rank operators and record hotspot telemetry."""
    res = run_hotspot_profile(repo_root=Path("."))
    console.print_json(
        json.dumps(
            {
                "hardware": res["hardware"],
                "selected_hotspot": res["selected_hotspot"],
                "calibration_kernel": res["calibration_kernel"],
                "operator_breakdown": res["operator_breakdown"],
            }
        )
    )


@app.command("eval")
def eval_cmd(
    reps: int = typer.Option(100, "--reps", help="Benchmark reps per interleaved session"),
    sessions: int = typer.Option(3, "--sessions", help="Number of interleaved sessions"),
) -> None:
    """Run dual-oracle correctness checks, 4-way benchmarks, agent arm, and LM throughput."""
    res = run_full_eval(repo_root=Path("."), reps_per_session=reps, sessions=sessions)
    console.print_json(json.dumps(res))


@app.command("profile")
def profile_cmd() -> None:
    """Capture Nsight Compute counters before and after the targeted optimization change."""
    res = run_profile_delta(repo_root=Path("."))
    console.print_json(
        json.dumps(
            {
                "shape": res["shape"],
                "dtype": res["dtype"],
                "ncu_captured": res["ncu_captured"],
                "ncu_status": res["ncu_status"],
                "pre_post_speedup": res["pre_post_speedup"],
                "headline_summary": res["headline_summary"],
            }
        )
    )


@app.command("roofline")
def roofline_cmd() -> None:
    """Generate analytical byte/FLOP checks and log-log roofline plots (<200 KB)."""
    res = generate_roofline_figures(repo_root=Path("."))
    console.print_json(json.dumps(res))


@app.command("evidence")
def evidence_cmd(
    verify: bool = typer.Option(False, "--verify", help="Verify zero-diff evidence"),
) -> None:
    """Generate or verify Contract C8 evidence.json and README table."""
    report = write_or_verify_evidence(Path("."), verify=verify)
    console.print(
        f"[bold]Evidence {'verified' if verify else 'generated'}:[/bold] {len(report['rows'])} rows"
    )


if __name__ == "__main__":
    app()
