"""Unit tests for benchmark statistics, config schemas, C2/C8 validation, and hygiene."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
from scripts.check_hygiene import check_repo_hygiene

from fusebox.bench.stats import compare_against_baseline, summarize_timings
from fusebox.config import (
    config_fingerprint,
    load_ceilings,
    load_grid,
    load_prices,
    load_tolerances,
)
from fusebox.e2e.throughput import amdahls_law_speedup
from fusebox.schemas import ComputeLedger, MetricResult, RunResults


def test_config_loaders_and_grid_count() -> None:
    """Grid exposes >= 30 deterministic cases across calibration and ScratchLM shapes."""
    root = Path(".")
    tols = load_tolerances(root)
    ceilings = load_ceilings(root)
    grid = load_grid(root)
    prices = load_prices(root)
    fp = config_fingerprint(root)

    assert tols.fp32.fp64_multiplier == 2.0
    assert ceilings.gpu.compute_capability == "8.9"
    assert len(grid.softmax_shapes) >= 10
    assert len(grid.matmul_shapes) >= 5
    assert len(grid.layernorm_shapes) >= 6
    assert prices["hardware"]["rtx_3500_ada_local"]["out_of_pocket_inr_per_hr"] == 0.0
    assert len(fp["bundle_sha256"]) == 64


def test_benchmark_stats_and_cv_guard() -> None:
    """Verify p20/p50/p80 bands, non-overlapping wins, and >5% CV instability guard."""
    fast = [0.100 + (i % 5) * 0.0005 for i in range(300)]
    slow = [0.150 + (i % 5) * 0.0005 for i in range(300)]
    noisy = [0.100 if i % 2 == 0 else 0.200 for i in range(300)]

    fast_s = summarize_timings(fast)
    noisy_s = summarize_timings(noisy)
    assert not fast_s.unstable
    assert noisy_s.unstable

    win = compare_against_baseline(
        fast, slow, candidate_name="triton", baseline_name="torch.compile"
    )
    assert win.verdict == "win"
    assert win.bands_non_overlapping
    assert win.ratio_p50 > 1.4

    loss = compare_against_baseline(
        slow, fast, candidate_name="triton", baseline_name="torch.compile"
    )
    assert loss.verdict == "loss"
    assert loss.ratio_p50 < 0.8

    unst = compare_against_baseline(
        noisy, slow, candidate_name="triton", baseline_name="torch.compile"
    )
    assert unst.verdict == "unstable"


def test_amdahl_law_math() -> None:
    """Verify Amdahl bound sanity."""
    assert abs(amdahls_law_speedup(0.20, 2.0) - (1.0 / 0.9)) < 1e-9
    assert abs(amdahls_law_speedup(0.0, 10.0) - 1.0) < 1e-9


def test_c2_schema_roundtrip() -> None:
    """Validate synthetic RunResults payload against embedded C2 JSON schema."""
    schema = json.loads(Path("contracts/c2/run-results.schema.json").read_text(encoding="utf-8"))
    payload = RunResults(
        suite="correctness",
        dataset_version="1.0.0",
        dataset_sha256="a" * 64,
        commit_sha="test1234",
        timestamp="2026-11-28T00:00:00Z",
        metrics=[
            MetricResult(
                name="dual_oracle_pass_rate",
                role="gated",
                value=1.0,
                ci_low=1.0,
                ci_high=1.0,
                ci_method="wilson",
                resamples=0,
                n=30,
            )
        ],
        compute=ComputeLedger(
            gpu_model="RTX 3500 Ada 12 GB",
            gpu_hours=0.05,
            list_price_equivalent_inr=2.96,
            cash_spent_inr=0.0,
            out_of_pocket_inr=0.0,
            rate_table_date="2026-11-28",
        ),
    ).model_dump()
    jsonschema.validate(instance=payload, schema=schema)


def test_repo_hygiene_clean() -> None:
    """Repository obeys exclusion, size, binary, and prose rules."""
    assert check_repo_hygiene(Path(".")) == []
