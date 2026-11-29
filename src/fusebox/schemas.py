"""Pydantic models matching embedded C2 results.json and C8 evidence.json contracts."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class MetricResult(BaseModel):
    """Single summary metric inside C2 results.json."""

    name: str
    role: Literal["gated", "warn", "invariant", "budget"]
    value: float
    ci_low: float
    ci_high: float
    ci_method: str
    resamples: int
    n: int
    epochs: int = 1
    is_judged: bool = False
    seeds: list[int] = Field(default_factory=list)


class ComparisonResult(BaseModel):
    """Paired statistical comparison record inside C2 results.json."""

    base_commit: str
    metric: str
    base_value: float
    head_value: float
    delta: float
    paired_ci_low: float
    paired_ci_high: float
    effect_size_points: float
    test_name: str
    p_value: float
    holm_alpha: float
    mde_80: float
    decision: Literal["pass", "block", "warn", "incomparable"]
    reason: str
    cohens_dz: float | None = None


class ComputeLedger(BaseModel):
    """Local GPU compute accounting verifying zero out-of-pocket spend."""

    gpu_model: str
    gpu_hours: float
    list_price_equivalent_inr: float
    cash_spent_inr: float = 0.0
    out_of_pocket_inr: float = 0.0
    rate_table_date: str


class RunResults(BaseModel):
    """Canonical C2 results.json envelope."""

    schema_version: str = "1.0.0"
    suite: str
    suite_kind: Literal["offline", "online", "agent"] = "offline"
    dataset_version: str
    dataset_sha256: str
    commit_sha: str
    timestamp: str
    inspect_version: str = "n/a-kernel-suite"
    holdout_version: str = "standalone-1.0.0"
    metrics: list[MetricResult]
    comparisons: list[ComparisonResult] = Field(default_factory=list)
    compute: ComputeLedger | None = None
    environment: dict[str, Any] | None = None
    run_config: dict[str, Any] | None = None
    derived_from: list[dict[str, str]] | None = None
    model_aliases: dict[str, str] = Field(default_factory=dict)
    price_table_date: str | None = None


class EvidenceRow(BaseModel):
    """Single claim row inside C8 evidence.json."""

    id: str
    claim: str
    kind: Literal["comparison", "calibration", "power", "count", "latency", "cost", "other"]
    metric: str
    value: str
    ci_low: float | None = None
    ci_high: float | None = None
    n: int
    method: str
    level: Literal["V1", "V2", "V3", "v0"]
    command: str
    repro_minutes: float
    repro_cost_inr: float
    date: str
    commit: str
    model_or_hardware: str
    results_path: str


class EvidenceReport(BaseModel):
    """Root C8 evidence.json payload."""

    schema_version: str = "1.0.0"
    project: str = "fusebox"
    repository: str = "https://github.com/bhaskarjha-dev/Fusebox"
    generated_at: str
    commit_sha: str
    ci_run_url: str | None = None
    rows: list[EvidenceRow]
