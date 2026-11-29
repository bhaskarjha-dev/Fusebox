"""Deterministic Contract C8 evidence compiler and README table updater."""

from __future__ import annotations

import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import jsonschema

BEGIN_MARKER = "<!-- BEGIN_EVIDENCE -->"
END_MARKER = "<!-- END_EVIDENCE -->"


def current_git_sha(repo_root: Path = Path(".")) -> str:
    """Return short git commit SHA or fallback when repository has no commits."""
    proc = subprocess.run(
        ["git", "rev-parse", "--short=12", "HEAD"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        return proc.stdout.strip()
    return "uncommitted"


def _latest_matching(root: Path, filename: str) -> Path | None:
    if not root.exists():
        return None
    matches = sorted(root.rglob(filename), key=lambda p: p.as_posix(), reverse=True)
    return matches[0] if matches else None


def _rel_posix(path: Path, repo_root: Path) -> str:
    return path.resolve().relative_to(repo_root.resolve()).as_posix()


def build_evidence_report(repo_root: Path = Path(".")) -> dict[str, Any]:
    """Compile C8 evidence.json from executed results under results/."""
    results_dir = repo_root / "results"
    commit_sha = current_git_sha(repo_root)
    today = datetime.now(UTC).strftime("%Y-%m-%d")
    rows: list[dict[str, Any]] = []

    # 1. Hotspot selection profile
    hotspot_file = _latest_matching(results_dir / "hotspot", "profile.json")
    if hotspot_file is not None:
        hdata = json.loads(hotspot_file.read_text(encoding="utf-8"))
        top_op = hdata["selected_hotspot"]
        rows.append(
            {
                "id": "fusebox-hotspot",
                "claim": "Profile-first hotspot operator selected from LM trace with calibration kernel separate",
                "kind": "other",
                "metric": "Top non-cuBLAS operator share (%) and selected kernel",
                "value": f"{top_op['operator']} ({top_op['share_pct']:.1f}% time; cal={hdata['calibration_kernel']})",
                "ci_low": None,
                "ci_high": None,
                "n": int(hdata.get("profile_steps", 1)),
                "method": "PyTorch CUDA Profiler on ScratchLM fixture",
                "level": "V1" if hdata.get("device_type") == "cuda" else "v0",
                "command": "make hot-spot",
                "repro_minutes": round(float(hdata.get("elapsed_s", 10.0)) / 60.0, 2),
                "repro_cost_inr": 0.0,
                "date": str(hdata.get("date", today)),
                "commit": str(hdata.get("commit_sha", commit_sha)),
                "model_or_hardware": str(hdata.get("hardware", "RTX 3500 Ada 12 GB")),
                "results_path": _rel_posix(hotspot_file, repo_root),
            }
        )

    # 2. Dual-oracle correctness
    corr_file = _latest_matching(results_dir / "correctness", "results.json")
    if corr_file is not None:
        cdata = json.loads(corr_file.read_text(encoding="utf-8"))
        summary = cdata.get("run_config", {}).get("summary", {})
        passed = int(summary.get("passed", 0))
        total = int(summary.get("total", 0))
        rows.append(
            {
                "id": "fusebox-correctness",
                "claim": "Dual-oracle numerics (<=2x fp64 rounding error + same dtype) across fp32/fp16/bf16",
                "kind": "count",
                "metric": "Passing cases across eager, compile, Triton, Helion, CUDA cal, agent",
                "value": f"{passed}/{total} passed ({100.0 * passed / max(1, total):.1f}%)",
                "ci_low": None,
                "ci_high": None,
                "n": total,
                "method": "Dual-oracle (fp64 <= 2x error + assert_close)",
                "level": "V1" if cdata.get("run_config", {}).get("mode") == "cuda" else "v0",
                "command": "make eval",
                "repro_minutes": 1.5,
                "repro_cost_inr": 0.0,
                "date": str(cdata.get("timestamp", today))[:10],
                "commit": str(cdata.get("commit_sha", commit_sha)),
                "model_or_hardware": str(
                    cdata.get("environment", {}).get("gpu_name", "RTX 3500 Ada 12 GB")
                ),
                "results_path": _rel_posix(corr_file, repo_root),
            }
        )

    # 3. Benchmark speed vs torch.compile and library call
    bench_file = _latest_matching(results_dir / "bench", "results.json")
    if bench_file is not None:
        bdata = json.loads(bench_file.read_text(encoding="utf-8"))
        bcfg = bdata.get("run_config", {})
        headline = bcfg.get("headline", {})
        rows.append(
            {
                "id": "fusebox-speed-vs-compile",
                "claim": "4-way and calibration speedups/slowdowns vs torch.compile and ATen/cuBLAS",
                "kind": "comparison",
                "metric": "Geometric mean speedup vs torch.compile [min, max ratio]",
                "value": (
                    f"Triton={headline.get('triton_vs_compile_geomean', 0.0):.2f}x; "
                    f"Helion={headline.get('helion_vs_compile_geomean', 0.0):.2f}x "
                    f"(range {headline.get('min_ratio', 0.0):.2f}x..{headline.get('max_ratio', 0.0):.2f}x)"
                ),
                "ci_low": headline.get("ci_low"),
                "ci_high": headline.get("ci_high"),
                "n": int(bcfg.get("shape_count", 1)),
                "method": "do_bench (100 reps x 3 sessions p20/p50/p80) + >=2x L2 flush",
                "level": "V1" if bcfg.get("mode") == "cuda" else "v0",
                "command": "make eval",
                "repro_minutes": 2.5,
                "repro_cost_inr": 0.0,
                "date": str(bdata.get("timestamp", today))[:10],
                "commit": str(bdata.get("commit_sha", commit_sha)),
                "model_or_hardware": str(
                    bdata.get("environment", {}).get("gpu_name", "RTX 3500 Ada 12 GB")
                ),
                "results_path": _rel_posix(bench_file, repo_root),
            }
        )

    # 4. Nsight Compute / roofline delta
    roof_file = _latest_matching(results_dir / "roofline", "roofline_summary.json")
    if roof_file is not None:
        rdata = json.loads(roof_file.read_text(encoding="utf-8"))
        ncu_ok = bool(rdata.get("ncu_captured", False))
        rows.append(
            {
                "id": "fusebox-ncu-delta",
                "claim": "Roofline placement and pre/post optimization counter delta on RTX 3500 Ada",
                "kind": "latency",
                "metric": "Peak achieved BW / GFLOP/s and ncu capture status",
                "value": str(rdata.get("headline_summary", "pending")),
                "ci_low": None,
                "ci_high": None,
                "n": int(rdata.get("kernel_count", 1)),
                "method": (
                    "Local ncu CSV counters vs analytical byte/FLOP model"
                    if ncu_ok
                    else f"Empirical do_bench + analytical bytes (ncu={rdata.get('ncu_status', 'pending')})"
                ),
                "level": "V1" if ncu_ok else "v0",
                "command": "make profile && make roofline",
                "repro_minutes": 2.0,
                "repro_cost_inr": 0.0,
                "date": str(rdata.get("date", today)),
                "commit": str(rdata.get("commit_sha", commit_sha)),
                "model_or_hardware": str(rdata.get("hardware", "RTX 3500 Ada 12 GB")),
                "results_path": _rel_posix(roof_file, repo_root),
            }
        )

    # 5. Coding-agent arm
    agent_file = _latest_matching(results_dir / "agent", "results.json")
    if agent_file is not None:
        adata = json.loads(agent_file.read_text(encoding="utf-8"))
        acfg = adata.get("run_config", {})
        rows.append(
            {
                "id": "fusebox-agent-arm",
                "claim": "Coding-agent arm correctness, speed vs torch.compile, and roofline analysis delta",
                "kind": "comparison",
                "metric": "Agent v0 vs post-analysis pass rate and speed ratio",
                "value": str(acfg.get("headline_summary", "pending")),
                "ci_low": None,
                "ci_high": None,
                "n": int(acfg.get("total_cases", 0)),
                "method": f"Controlled coding-agent run ({acfg.get('model_id', 'local')}) + diagnosis",
                "level": "V1" if acfg.get("mode") == "cuda" else "v0",
                "command": "make eval",
                "repro_minutes": 1.5,
                "repro_cost_inr": 0.0,
                "date": str(adata.get("timestamp", today))[:10],
                "commit": str(adata.get("commit_sha", commit_sha)),
                "model_or_hardware": f"{acfg.get('model_id', 'local')} / RTX 3500 Ada 12 GB",
                "results_path": _rel_posix(agent_file, repo_root),
            }
        )

    # 6. End-to-end ScratchLM tok/s
    e2e_file = _latest_matching(results_dir / "e2e", "results.json")
    if e2e_file is not None:
        edata = json.loads(e2e_file.read_text(encoding="utf-8"))
        ecfg = edata.get("run_config", {})
        rows.append(
            {
                "id": "fusebox-scratchlm-tps",
                "claim": "End-to-end ScratchLM throughput (tok/s) without vs with tuned kernel",
                "kind": "latency",
                "metric": "Decode and prefill tok/s delta [95% CI]",
                "value": str(ecfg.get("headline_summary", "pending")),
                "ci_low": ecfg.get("delta_ci_low"),
                "ci_high": ecfg.get("delta_ci_high"),
                "n": int(ecfg.get("repeats", 1)),
                "method": "End-to-end ScratchLM generation + Amdahl reconciliation",
                "level": "V1" if ecfg.get("mode") == "cuda" else "v0",
                "command": "make eval",
                "repro_minutes": 1.5,
                "repro_cost_inr": 0.0,
                "date": str(edata.get("timestamp", today))[:10],
                "commit": str(edata.get("commit_sha", commit_sha)),
                "model_or_hardware": str(
                    edata.get("environment", {}).get("gpu_name", "RTX 3500 Ada 12 GB")
                ),
                "results_path": _rel_posix(e2e_file, repo_root),
            }
        )

    resolved_commit = next(
        (str(r["commit"]) for r in rows if r.get("commit")),
        commit_sha,
    )

    return {
        "schema_version": "1.0.0",
        "project": "fusebox",
        "repository": "https://github.com/bhaskarjha-dev/Fusebox",
        "generated_at": datetime.now(UTC).isoformat(),
        "commit_sha": resolved_commit,
        "ci_run_url": os.getenv("CI_RUN_URL") or None,
        "rows": rows,
    }


def _render_readme_table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        lines = [
            "| ID | Claim | Metric | Value | n | Method | Level | Command | Hardware / Model | Results |",
            "|---|---|---|---|---:|---|---|---|---|---|",
            "| `pending` | Evidence table populated by `make evidence` | pending | pending | 0 | pending | `v0` | `make evidence` | RTX 3500 Ada 12 GB | [evidence.json](evidence.json) |",
        ]
    else:
        lines = [
            "| ID | Claim | Metric | Value | n | Method | Level | Command | Hardware / Model | Results |",
            "|---|---|---|---|---:|---|---|---|---|---|",
        ]
        for r in rows:
            lines.append(
                f"| `{r['id']}` | {r['claim']} | {r['metric']} | {r['value']} | "
                f"{r['n']} | {r['method']} | `{r['level']}` | `{r['command']}` | "
                f"{r['model_or_hardware']} | [{r['results_path']}]({r['results_path']}) |"
            )
    return f"{BEGIN_MARKER}\n" + "\n".join(lines) + f"\n{END_MARKER}"


def write_or_verify_evidence(
    repo_root: Path = Path("."), *, verify: bool = False
) -> dict[str, Any]:
    """Generate evidence.json + README.md table, or verify zero diff against disk."""
    report = build_evidence_report(repo_root)
    schema = json.loads(
        (repo_root / "contracts" / "c8" / "evidence.schema.json").read_text(encoding="utf-8")
    )
    jsonschema.validate(instance=report, schema=schema)

    evidence_path = repo_root / "evidence.json"
    readme_path = repo_root / "README.md"

    if verify:
        if not evidence_path.exists():
            raise SystemExit("evidence.json is missing; run `make evidence` first.")
        existing = json.loads(evidence_path.read_text(encoding="utf-8"))
        # Ignore volatile generated_at timestamp during zero-diff check
        existing_cmp = {k: v for k, v in existing.items() if k != "generated_at"}
        report_cmp = {k: v for k, v in report.items() if k != "generated_at"}
        if existing_cmp != report_cmp:
            raise SystemExit("evidence.json is stale relative to results/; run `make evidence`.")
        if readme_path.exists():
            readme_text = readme_path.read_text(encoding="utf-8")
            expected_block = _render_readme_table(report["rows"])
            if BEGIN_MARKER in readme_text and END_MARKER in readme_text:
                current_block = (
                    BEGIN_MARKER
                    + readme_text.split(BEGIN_MARKER, 1)[1].split(END_MARKER, 1)[0]
                    + END_MARKER
                )
                if current_block != expected_block:
                    raise SystemExit("README.md evidence table is stale; run `make evidence`.")
        return report

    evidence_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if readme_path.exists():
        text = readme_path.read_text(encoding="utf-8")
        if BEGIN_MARKER in text and END_MARKER in text:
            pre = text.split(BEGIN_MARKER, 1)[0]
            post = text.split(END_MARKER, 1)[1]
            readme_path.write_text(
                pre + _render_readme_table(report["rows"]) + post, encoding="utf-8"
            )
    return report
